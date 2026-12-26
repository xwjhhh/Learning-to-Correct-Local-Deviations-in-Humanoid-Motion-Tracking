"""Thin physics call: MuJoCo Warp called directly, one Warp call per control step (``--phys_call thin``).

The reference path (``Sim.physics``) leaves the XLA program four times per control step, once per ``mjx.step``, and hands
the whole MJX data tree to Warp each time. Here the Warp model and data live in Warp memory for the whole run. One
``wp.jax_callable`` per control step takes the state (qpos, qvel, qacc_warmstart, ctrl), runs the 4 substeps inside ONE
captured CUDA graph and returns the new state. The physics kernels, their order and the solver settings are the ones the
MJX bridge runs: the same ``mujoco_warp.step`` of the copy inside MJX on a model from the same ``put_model``.

Graph modes (``--phys_graph``):
  staged     Warp captures the graph once against its own staging buffers (copies inside the graph). The graph does not
             depend on the buffer addresses XLA hands over, so it is never captured again in the loop.
  staged_ex  the same with the copies outside the graph.
  warp       the reference's mode: one graph per set of buffer addresses (captured again when they move).
In the staged modes the per-world model fields (friction, CoM offset) are read at the FIRST call only. They are constant
after ``Sim.init``.

Options that keep the result within the reference's own repeat spread (the stock solve is not bitwise repeatable):
  ``--phys_fuse 1``   the three backward tree passes (composite inertia, subtree CoM, RNE forces) as one kernel each that
                      walks a world's bodies in level order, instead of one launch per tree level.
  ``--phys_dense 1``  dense constraint Jacobian (fewer launches for this 35-dof model).
  ``--phys_cull 1``   the same set of contacts with a short narrow phase: plane pairs are kept only when the geom's own box
                      reaches the plane, and the walk over a mesh hull starts at a table entry next to its answer
                      (xmimic/cull.py). The stock walk starts at vertex 0 and the kernel waits for its slowest thread.
"""

from __future__ import annotations

import copy
import os

import mujoco
import numpy as np
import warp as wp
from mujoco.mjx.third_party import mujoco_warp as mjw
from mujoco.mjx.third_party.mujoco_warp._src import smooth
from mujoco.mjx.third_party.mujoco_warp._src import solver
from mujoco.mjx.third_party.mujoco_warp._src import types as mjt

GRAPH_MODES = {"staged": "WARP_STAGED", "staged_ex": "WARP_STAGED_EX", "warp": "WARP"}
STAGE_IN = ("qpos", "qvel", "warm", "ctrl")


# ---------------------------------------------------------------------------------------------- fused backward tree passes
@wp.kernel(enable_backward=False)
def _crb_acc_fused(body_parentid: wp.array(dtype=int), order: wp.array(dtype=int), nord: int, crb: wp.array2d(dtype=mjt.vec10)):
    worldid = wp.tid()
    for i in range(nord):
        bodyid = order[i]
        pid = body_parentid[bodyid]
        if pid != 0:
            crb[worldid, pid] = crb[worldid, pid] + crb[worldid, bodyid]


@wp.kernel(enable_backward=False)
def _cfrc_acc_fused(body_parentid: wp.array(dtype=int), order: wp.array(dtype=int), nord: int, cfrc: wp.array2d(dtype=wp.spatial_vector)):
    worldid = wp.tid()
    for i in range(nord):
        bodyid = order[i]
        if bodyid != 0:
            pid = body_parentid[bodyid]
            cfrc[worldid, pid] = cfrc[worldid, pid] + cfrc[worldid, bodyid]


@wp.kernel(enable_backward=False)
def _com_acc_fused(body_parentid: wp.array(dtype=int), order: wp.array(dtype=int), nord: int, subtree_com: wp.array2d(dtype=wp.vec3)):
    worldid = wp.tid()
    for i in range(nord):
        bodyid = order[i]
        if bodyid != 0:
            pid = body_parentid[bodyid]
            subtree_com[worldid, pid] = subtree_com[worldid, pid] + subtree_com[worldid, bodyid]


_ORDER: dict = {}  # id(model) -> (bodies in level order from the leaves, count, block size)
_STOCK: dict = {}


def _crb(m, d):
    o = _ORDER.get(id(m))
    if o is None:
        return _STOCK["crb"](m, d)
    wp.copy(d.crb, d.cinert)
    wp.launch(_crb_acc_fused, dim=d.nworld, inputs=[m.body_parentid, o[0], o[1]], outputs=[d.crb], block_dim=o[2])
    d.M.zero_()
    wp.launch(smooth._M, dim=(d.nworld, m.nv), inputs=[m.dof_bodyid, m.dof_parentid, m.dof_armature, m.M_rownnz, m.M_rowadr, d.cdof, d.crb], outputs=[d.M])  # fmt: skip


def _com_pos(m, d):
    o = _ORDER.get(id(m))
    if o is None:
        return _STOCK["com_pos"](m, d)
    wp.launch(smooth._subtree_com_init, dim=(d.nworld, m.nbody), inputs=[m.body_mass, d.xipos], outputs=[d.subtree_com])
    wp.launch(_com_acc_fused, dim=d.nworld, inputs=[m.body_parentid, o[0], o[1]], outputs=[d.subtree_com], block_dim=o[2])
    wp.launch(smooth._subtree_div, dim=(d.nworld, m.nbody), inputs=[m.body_subtreemass, d.subtree_com], outputs=[d.subtree_com])
    wp.launch(smooth._cinert, dim=(d.nworld, m.nbody), inputs=[m.body_rootid, m.body_mass, m.body_inertia, d.xipos, d.ximat, d.subtree_com], outputs=[d.cinert])  # fmt: skip
    wp.launch(smooth._cdof, dim=(d.nworld, m.njnt), inputs=[m.body_rootid, m.jnt_type, m.jnt_dofadr, m.jnt_bodyid, d.xmat, d.xanchor, d.xaxis, d.subtree_com], outputs=[d.cdof])  # fmt: skip


def _cfrc_backward(m, d):
    o = _ORDER.get(id(m))
    if o is None:
        return _STOCK["bwd"](m, d)
    wp.launch(_cfrc_acc_fused, dim=d.nworld, inputs=[m.body_parentid, o[0], o[1]], outputs=[d.cfrc_int], block_dim=o[2])


def install_fused(m, block_dim: int = 8):
    """Register a Warp model for the fused tree passes. Models that are not registered keep the stock passes."""
    order = np.concatenate([lvl.numpy() for lvl in m.body_tree][::-1]).astype(np.int32)
    _ORDER[id(m)] = (wp.array(order, dtype=int, device=m.body_parentid.device), int(order.size), int(block_dim))
    if not _STOCK:
        _STOCK.update(crb=smooth.crb, com_pos=smooth.com_pos, bwd=smooth._rne_cfrc_backward)
        smooth.crb, smooth.com_pos, smooth._rne_cfrc_backward = _crb, _com_pos, _cfrc_backward


# ------------------------------------------------------------------------------------------- fused solver trips (fuse 2)
@wp.kernel(module="unique", enable_backward=False, grid_stride=True)
def _qfrc_fused(nefc: wp.array(dtype=int), J_rownnz: wp.array2d(dtype=int), J_rowadr: wp.array2d(dtype=int), J_colind: wp.array3d(dtype=int),
                J: wp.array3d(dtype=float), efc_force: wp.array2d(dtype=float), changed: wp.array(dtype=int), alpha: wp.array(dtype=float),
                done: wp.array(dtype=bool), qfrc_constraint: wp.array2d(dtype=float), grad_dot: wp.array(dtype=float),
                newton_decrement: wp.array(dtype=float), grad_scale: wp.array(dtype=float), search_unchanged: wp.array(dtype=bool)):  # fmt: skip
    # solver._update_constraint_init_qfrc_constraint_sparse(False): qfrc_constraint += J^T force, one thread per row. The thread
    # of row 0 also does the per-world work of solver._update_gradient_zero_grad_dot(True) (stock: an own launch).
    worldid, efcid = wp.tid()
    dn = done[worldid]
    ch = changed[worldid]
    if efcid == 0:
        search_unchanged[worldid] = dn or ch == 0
        if not dn:
            if ch == 0:
                sigma = grad_scale[worldid]
                new_sigma = sigma - alpha[worldid]
                ratio = float(0.0)
                if sigma != 0.0:
                    ratio = new_sigma / sigma
                ratio_sq = ratio * ratio
                grad_dot[worldid] *= ratio_sq
                newton_decrement[worldid] *= ratio_sq
                grad_scale[worldid] = new_sigma
            else:
                grad_dot[worldid] = 0.0
                newton_decrement[worldid] = 0.0
                grad_scale[worldid] = 1.0
    if dn:
        return
    if ch == 0:
        return
    if efcid >= nefc[worldid]:
        return
    force = efc_force[worldid, efcid]
    if force == 0.0:
        return
    rownnz = J_rownnz[worldid, efcid]
    rowadr = J_rowadr[worldid, efcid]
    for i in range(rownnz):
        sparseid = rowadr + i
        colind = J_colind[worldid, 0, sparseid]
        wp.atomic_add(qfrc_constraint[worldid], colind, J[worldid, 0, sparseid] * force)


@wp.kernel(module="unique", enable_backward=False)
def _grad_fused(qfrc_smooth: wp.array2d(dtype=float), efc_Ma: wp.array2d(dtype=float), changed: wp.array(dtype=int), done: wp.array(dtype=bool),
                qfrc_constraint: wp.array2d(dtype=float), grad_o: wp.array2d(dtype=float), grad_dot: wp.array(dtype=float)):  # fmt: skip
    # solver._update_gradient_grad(True), one thread per dof. The constraint force is cleared after its use: the next rebuild
    # starts from zero (stock: an own clearing launch per trip).
    worldid, dofid = wp.tid()
    if done[worldid]:
        return
    if changed[worldid] == 0:
        return
    grad = efc_Ma[worldid, dofid] - qfrc_smooth[worldid, dofid] - qfrc_constraint[worldid, dofid]
    grad_o[worldid, dofid] = grad
    qfrc_constraint[worldid, dofid] = 0.0
    wp.atomic_add(grad_dot, worldid, grad * grad)


# -------------------------------------------------------------------------- row kernels on a strided grid (fuse 3)
# The three kernels of a trip that run one thread per (world, constraint row) are launched over (worlds, njmax) threads in
# stock: 1.3 M threads for 4096 worlds and 320 rows, while a world holds 55 rows in the mean. Each thread decodes its index
# before it can leave. Here the grid is (worlds, R) and the thread of column j serves the rows j, j + R, j + 2 R, ... of its
# world. Same arithmetic per row, same atomic sums.
@wp.kernel(module="unique", enable_backward=False)
def _jv_rows(nefc: wp.array(dtype=int), J_rownnz: wp.array2d(dtype=int), J_rowadr: wp.array2d(dtype=int), J_colind: wp.array3d(dtype=int),
             J: wp.array3d(dtype=float), search: wp.array2d(dtype=float), skip: wp.array(dtype=bool), stride: int,
             jv_out: wp.array2d(dtype=float)):  # fmt: skip
    # solver._linesearch_jv_fused_kernel(sparse, one thread per row): jv = J @ search
    worldid, j = wp.tid()
    if skip[worldid]:
        return
    n = nefc[worldid]
    efcid = int(j)
    while efcid < n:
        acc = float(0.0)
        rownnz = J_rownnz[worldid, efcid]
        rowadr = J_rowadr[worldid, efcid]
        for k in range(rownnz):
            sparseid = rowadr + k
            acc += J[worldid, 0, sparseid] * search[worldid, J_colind[worldid, 0, sparseid]]
        jv_out[worldid, efcid] = acc
        efcid += stride


_EFC_K: dict = {}


def _efc_rows(track: bool):
    """solver._update_constraint_efc(track) for the pyramidal cone (no elliptic rows) on the strided grid: force and state of
    each row, with the change tracking of the fast path when ``track``."""
    if track in _EFC_K:
        return _EFC_K[track]
    QUAD = int(mjt.ConstraintState.QUADRATIC.value)

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(ne: wp.array(dtype=int), nf: wp.array(dtype=int), nefc: wp.array(dtype=int), efc_D: wp.array2d(dtype=float),
               efc_frictionloss: wp.array2d(dtype=float), Jaref: wp.array2d(dtype=float), ls_exhausted: wp.array(dtype=bool),
               done: wp.array(dtype=bool), stride: int, efc_force_out: wp.array2d(dtype=float), efc_state_out: wp.array2d(dtype=int),
               quad_changed_ids_out: wp.array2d(dtype=int), quad_changed_count_out: wp.array(dtype=int),
               state_changed_count_out: wp.array(dtype=int)):  # fmt: skip
        worldid, j = wp.tid()
        if done[worldid]:
            return
        if wp.static(track):
            if j == 0 and ls_exhausted[worldid]:
                wp.atomic_add(state_changed_count_out, worldid, 1)
        n = nefc[worldid]
        n_eq = ne[worldid]
        n_fr = n_eq + nf[worldid]
        efcid = int(j)
        while efcid < n:
            old_state = efc_state_out[worldid, efcid]
            is_equality = efcid < n_eq
            is_friction = (not is_equality) and (efcid < n_fr)
            frictionloss = float(0.0)
            if is_friction:
                frictionloss = efc_frictionloss[worldid, efcid]
            res = solver._eval_constraint(is_equality, is_friction, False, Jaref[worldid, efcid], efc_D[worldid, efcid], frictionloss,
                                          efcid, -1, 0.0, 0.0, 0.0, 0.0, 0.0)  # fmt: skip
            new_state = int(res[1])
            efc_force_out[worldid, efcid] = res[0]
            efc_state_out[worldid, efcid] = new_state
            if wp.static(track):
                old_quad = old_state == wp.static(QUAD)
                new_quad = new_state == wp.static(QUAD)
                if old_quad != new_quad:
                    idx = wp.atomic_add(quad_changed_count_out, worldid, 1)
                    quad_changed_ids_out[worldid, idx] = efcid
                if old_state != new_state:
                    wp.atomic_add(state_changed_count_out, worldid, 1)
            efcid += stride

    _EFC_K[track] = kernel
    return kernel


@wp.kernel(module="unique", enable_backward=False)
def _jaref_rows(nefc: wp.array(dtype=int), qacc: wp.array2d(dtype=float), J_rownnz: wp.array2d(dtype=int), J_rowadr: wp.array2d(dtype=int),
                J_colind: wp.array3d(dtype=int), J: wp.array3d(dtype=float), aref: wp.array2d(dtype=float), stride: int,
                Jaref_out: wp.array2d(dtype=float)):  # fmt: skip
    # solver._solve_init_jaref_kernel(sparse): Jaref = J @ qacc - aref
    worldid, j = wp.tid()
    n = nefc[worldid]
    efcid = int(j)
    while efcid < n:
        acc = float(0.0)
        rownnz = J_rownnz[worldid, efcid]
        rowadr = J_rowadr[worldid, efcid]
        for i in range(rownnz):
            sparseid = rowadr + i
            acc += J[worldid, 0, sparseid] * qacc[worldid, J_colind[worldid, 0, sparseid]]
        Jaref_out[worldid, efcid] = acc - aref[worldid, efcid]
        efcid += stride


@wp.kernel(module="unique", enable_backward=False)
def _qfrc_rows_start(nefc: wp.array(dtype=int), J_rownnz: wp.array2d(dtype=int), J_rowadr: wp.array2d(dtype=int), J_colind: wp.array3d(dtype=int),
                     J: wp.array3d(dtype=float), efc_force: wp.array2d(dtype=float), done: wp.array(dtype=bool), stride: int,
                     qfrc_constraint: wp.array2d(dtype=float)):  # fmt: skip
    # solver._update_constraint_init_qfrc_constraint_sparse(False) with changed = nefc: qfrc_constraint += J^T force
    worldid, j = wp.tid()
    if done[worldid]:
        return
    n = nefc[worldid]
    efcid = int(j)
    while efcid < n:
        force = efc_force[worldid, efcid]
        if force != 0.0:
            rownnz = J_rownnz[worldid, efcid]
            rowadr = J_rowadr[worldid, efcid]
            for i in range(rownnz):
                sparseid = rowadr + i
                wp.atomic_add(qfrc_constraint[worldid], J_colind[worldid, 0, sparseid], J[worldid, 0, sparseid] * force)
        efcid += stride


@wp.kernel(module="unique", enable_backward=False)
def _qfrc_rows(nefc: wp.array(dtype=int), J_rownnz: wp.array2d(dtype=int), J_rowadr: wp.array2d(dtype=int), J_colind: wp.array3d(dtype=int),
               J: wp.array3d(dtype=float), efc_force: wp.array2d(dtype=float), changed: wp.array(dtype=int), alpha: wp.array(dtype=float),
               done: wp.array(dtype=bool), stride: int, qfrc_constraint: wp.array2d(dtype=float), grad_dot: wp.array(dtype=float),
               newton_decrement: wp.array(dtype=float), grad_scale: wp.array(dtype=float), search_unchanged: wp.array(dtype=bool)):  # fmt: skip
    # _qfrc_fused on the strided grid
    worldid, j = wp.tid()
    dn = done[worldid]
    ch = changed[worldid]
    if j == 0:
        search_unchanged[worldid] = dn or ch == 0
        if not dn:
            if ch == 0:
                sigma = grad_scale[worldid]
                new_sigma = sigma - alpha[worldid]
                ratio = float(0.0)
                if sigma != 0.0:
                    ratio = new_sigma / sigma
                ratio_sq = ratio * ratio
                grad_dot[worldid] *= ratio_sq
                newton_decrement[worldid] *= ratio_sq
                grad_scale[worldid] = new_sigma
            else:
                grad_dot[worldid] = 0.0
                newton_decrement[worldid] = 0.0
                grad_scale[worldid] = 1.0
    if dn:
        return
    if ch == 0:
        return
    n = nefc[worldid]
    efcid = int(j)
    while efcid < n:
        force = efc_force[worldid, efcid]
        if force != 0.0:
            rownnz = J_rownnz[worldid, efcid]
            rowadr = J_rowadr[worldid, efcid]
            for i in range(rownnz):
                sparseid = rowadr + i
                wp.atomic_add(qfrc_constraint[worldid], J_colind[worldid, 0, sparseid], J[worldid, 0, sparseid] * force)
        efcid += stride


_DONE_K: dict = {}


def _done_fused(warn_overflow: int):
    """solver._solve_done plus the reset of the two change counters for the next trip (stock: an own launch per trip)."""
    if warn_overflow in _DONE_K:
        return _DONE_K[warn_overflow]
    ITER = int(mjt.OverflowType.ITERATIONS)
    WARN = bool(warn_overflow & ITER)

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(opt_tolerance: wp.array(dtype=float), opt_iterations: int, inertia_scale: wp.array(dtype=float),
               grad_dot: wp.array(dtype=float), newton_decrement: wp.array(dtype=float), improvement_in: wp.array(dtype=float),
               alpha_in: wp.array(dtype=float), done_in: wp.array(dtype=bool), solver_niter_out: wp.array(dtype=int),
               overflow_out: wp.array(dtype=int), nsolving_out: wp.array(dtype=int), done_out: wp.array(dtype=bool),
               quad_changed_count_out: wp.array(dtype=int), state_changed_count_out: wp.array(dtype=int)):  # fmt: skip
        worldid = wp.tid()
        quad_changed_count_out[worldid] = 0
        state_changed_count_out[worldid] = 0
        if done_in[worldid]:
            return
        solver_niter_out[worldid] += 1
        tolerance = opt_tolerance[worldid % opt_tolerance.shape[0]]
        scale = inertia_scale[worldid]
        alpha = alpha_in[worldid]
        improvement = scale * improvement_in[worldid]
        gradient = scale * wp.sqrt(grad_dot[worldid])
        model_improvement = scale * 0.5 * newton_decrement[worldid]
        done = (alpha == 0.0) or (improvement > 0.0 and improvement < tolerance) or (gradient < tolerance) or (model_improvement < tolerance)
        if done or solver_niter_out[worldid] == opt_iterations:
            if not done and solver_niter_out[worldid] == opt_iterations:
                if wp.static(WARN):
                    wp.printf("solver iterations limit reached - please increase iterations beyond %u\n", opt_iterations)
                overflow_out[worldid] = overflow_out[worldid] | wp.static(ITER)
            done_out[worldid] = True
            wp.atomic_add(nsolving_out, 0, -1)

    _DONE_K[warn_overflow] = kernel
    return kernel


_SOLVER: set = set()  # id(model) of the models with the fused trips
_STOCK_S: dict = {}
_ROWS: dict = {}  # id(model) -> row stride R of the strided row kernels (0 = stock grid)
_START_ROWS = os.environ.get("XS_START_ROWS", "1") != "0"  # test knob: 0 keeps the stock start of the solve


def _fusable(m, ctx) -> bool:
    return (id(m) in _SOLVER and solver._use_incremental(m) and m.is_sparse and not solver._sparse_compact(ctx)
            and m.opt.integrator != mjt.IntegratorType.DISCRETE and not (m.opt.enableflags & mjt.EnableBit.SLEEP))  # fmt: skip


def _start_fused(m, d, ctx):
    """The start of solver._solve, then the two things the fused trips rely on: zero change counters and a zero constraint force."""
    warmstart = not (m.opt.disableflags & mjt.DisableBit.WARMSTART)
    wp.launch(solver._solve_init_dof(warmstart, m.is_sparse), dim=(d.nworld, m.nv), inputs=[d.nefc, d.qacc_warmstart, d.qacc_smooth], outputs=[d.qacc, d.qfrc_constraint])  # fmt: skip
    R = _ROWS.get(id(m), 0)
    if R and _START_ROWS:
        # solver.init_context(grad=False) for a continuous-time integrator, with its three row kernels on the strided grid
        wp.launch(solver._inertia_scale, dim=d.nworld, inputs=[m.nv, m.M_rownnz, m.M_rowadr, d.M], outputs=[ctx.inertia_scale])
        wp.launch(solver._solve_init_efc, dim=d.nworld, outputs=[d.solver_niter, ctx.search_dot, ctx.done])
        wp.launch(_jaref_rows, dim=(d.nworld, R), inputs=[d.nefc, d.qacc, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind, d.efc.J, d.efc.aref, R],
                  outputs=[ctx.Jaref])  # fmt: skip
        solver._mul_m_compact_aware(m, d, ctx, d.efc.Ma, d.qacc, ctx.done)
        wp.launch(_efc_rows(False), dim=(d.nworld, R), inputs=[d.ne, d.nf, d.nefc, d.efc.D, d.efc.frictionloss, ctx.Jaref, ctx.ls_exhausted, ctx.done, R],
                  outputs=[d.efc.force, d.efc.state, ctx.quad_changed_ids, ctx.quad_changed_count, ctx.state_changed_count])  # fmt: skip
        wp.launch(solver._zero_qfrc_constraint_sparse, dim=(d.nworld, m.nv), inputs=[d.nefc, ctx.done], outputs=[d.qfrc_constraint])
        wp.launch(_qfrc_rows_start, dim=(d.nworld, R), inputs=[d.nefc, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind, d.efc.J, d.efc.force, ctx.done, R],
                  outputs=[d.qfrc_constraint])  # fmt: skip
    else:
        solver.init_context(m, d, ctx, grad=False, compact=False)
    solver._update_gradient(m, d, ctx, compact=False)
    ctx.search_unchanged.zero_()
    d.qfrc_constraint.zero_()
    wp.launch(solver._zero_change_counters, dim=d.nworld, outputs=[ctx.quad_changed_count, ctx.state_changed_count])


def _trip_fused(m, d, ctx, nsolving, compact: bool = False):
    """solver._solver_iteration for Newton + pyramidal + sparse with 9 launches. The kernels and their inputs are the stock ones
    except _qfrc_fused, _grad_fused and _done_fused. With a row stride R the three row kernels run on (worlds, R) threads."""
    R = _ROWS.get(id(m), 0)
    if R:
        # solver._linesearch with the row kernel (jv = J @ search) on the strided grid
        skip = ctx.search_unchanged
        solver._mul_m_compact_aware(m, d, ctx, ctx.mv, ctx.search, skip)
        wp.launch(_jv_rows, dim=(d.nworld, R), inputs=[d.nefc, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind, d.efc.J, ctx.search, skip, R],
                  outputs=[ctx.jv])  # fmt: skip
        solver._linesearch_iterative(m, d, ctx, False)
        wp.launch(_efc_rows(True), dim=(d.nworld, R), inputs=[d.ne, d.nf, d.nefc, d.efc.D, d.efc.frictionloss, ctx.Jaref, ctx.ls_exhausted, ctx.done, R],
                  outputs=[d.efc.force, d.efc.state, ctx.quad_changed_ids, ctx.quad_changed_count, ctx.state_changed_count])  # fmt: skip
        wp.launch(_qfrc_rows, dim=(d.nworld, R),
                  inputs=[d.nefc, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind, d.efc.J, d.efc.force, ctx.state_changed_count, ctx.alpha, ctx.done, R],
                  outputs=[d.qfrc_constraint, ctx.grad_dot, ctx.newton_decrement, ctx.grad_scale, ctx.search_unchanged])  # fmt: skip
    else:
        solver._linesearch(m, d, ctx)
        wp.launch(solver._update_constraint_efc(True), dim=(d.nworld, d.njmax),
                  inputs=[m.opt.impratio_invsqrt, d.ne, d.nf, d.nefc, d.contact.friction, d.contact.dim, d.contact.efc_address, d.efc.type, d.efc.id,
                          d.efc.D, d.efc.frictionloss, d.nacon, ctx.Jaref, ctx.ls_exhausted, ctx.done],
                  outputs=[d.efc.force, d.efc.state, ctx.quad_changed_ids, ctx.quad_changed_count, ctx.state_changed_count])  # fmt: skip
        wp.launch(_qfrc_fused, dim=(d.nworld, d.njmax),
                  inputs=[d.nefc, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind, d.efc.J, d.efc.force, ctx.state_changed_count, ctx.alpha, ctx.done],
                  outputs=[d.qfrc_constraint, ctx.grad_dot, ctx.newton_decrement, ctx.grad_scale, ctx.search_unchanged])  # fmt: skip
    wp.launch(_grad_fused, dim=(d.nworld, m.nv), inputs=[d.qfrc_smooth, d.efc.Ma, ctx.state_changed_count, ctx.done],
              outputs=[d.qfrc_constraint, ctx.grad, ctx.grad_dot])  # fmt: skip
    inc = solver._update_gradient_h_incremental_sparse(False)
    slots = solver._jtdaj_groups_per_world(d.nworld, ctx.quad_changed_ids.shape[1], inc)
    wp.launch(inc, dim=(d.nworld, slots, solver._JTDAJ_THREADS_PER_GROUP),
              inputs=[d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind, d.efc.J, d.efc.D, d.efc.state, d.dof_cdof, ctx.quad_changed_ids,
                      ctx.quad_changed_count, slots], outputs=[ctx.h])  # fmt: skip
    solver._cholesky_factorize_solve(m, d, ctx, skip_unchanged=True, skip_noflip=True)
    wp.launch(_done_fused(int(m.opt.warn_overflow)), dim=d.nworld,
              inputs=[m.opt.tolerance, m.opt.iterations, ctx.inertia_scale, ctx.grad_dot, ctx.newton_decrement, ctx.improvement, ctx.alpha, ctx.done],
              outputs=[d.solver_niter, d.overflow, nsolving, ctx.done, ctx.quad_changed_count, ctx.state_changed_count])  # fmt: skip


def _solve_fused(m, d, ctx, compact: bool = False):
    if compact or not _fusable(m, ctx):
        return _STOCK_S["solve"](m, d, ctx, compact)
    _start_fused(m, d, ctx)
    nsolving = wp.full(shape=(1,), value=d.nworld, dtype=int)
    if m.opt.iterations != 0 and m.opt.graph_conditional:
        wp.capture_while(nsolving, while_body=_trip_fused, m=m, d=d, ctx=ctx, nsolving=nsolving)
    else:
        for _ in range(m.opt.iterations):
            _trip_fused(m, d, ctx, nsolving)
    wp.launch(solver._qfrc_constraint_from_grad, dim=(d.nworld, m.nv), inputs=[d.qfrc_smooth, d.efc.Ma, ctx.grad, ctx.grad_scale], outputs=[d.qfrc_constraint])  # fmt: skip


def install_solver_fused(m, row_stride: int = 0):
    """Register a Warp model for the fused solver trips. Other models (the evaluator's MJX model) keep the stock solver.
    ``row_stride`` R > 0 also puts the row kernels of the solver on a (worlds, R) grid (pyramidal cone only)."""
    _SOLVER.add(id(m))
    _ROWS[id(m)] = int(row_stride)
    assert not row_stride or m.opt.cone == mjt.ConeType.PYRAMIDAL, "the strided row kernels hold the pyramidal cone only"
    if not _STOCK_S:
        _STOCK_S["solve"] = solver._solve
        solver._solve = _solve_fused


# ---------------------------------------------------------------------------------------------------------- the thin call
class ThinPhysics:
    """``call(qpos, qvel, qacc_warmstart, ctrl, geom_friction, body_ipos) -> (qpos, qvel, qacc_warmstart)`` after
    ``substeps`` physics steps of all worlds, as one Warp call inside an XLA program."""

    def __init__(self, mj_model, meta: dict, num_envs: int, device, substeps: int, graph: str = "staged", fuse: int = 0,
                 dense: int = 0, block_dim: int = 8, cull: int = 0):  # fmt: skip
        assert graph in GRAPH_MODES, f"--phys_graph must be one of {tuple(GRAPH_MODES)}"
        N = num_envs
        mjm = mj_model
        if dense:
            mjm = copy.copy(mj_model)
            mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
        self.device = wp.get_device(f"cuda:{device.id}")
        with wp.ScopedDevice(self.device):
            m = mjw.put_model(mjm, batch_sizes={"geom_friction": N, "body_ipos": N})
            d = mjw.make_data(mjm, nworld=N, naconmax=N * meta["sim"]["nconmax"], njmax=meta["sim"]["njmax"])
            if fuse:
                install_fused(m, block_dim)
            if fuse >= 2:
                # fuse 2: 9 instead of 12 launches per solver trip. fuse 3: also the solver's row kernels on a (worlds, 64)
                # grid (the thread of column j serves rows j, j + 64, ...). Sparse Jacobian only (not with --phys_dense 1).
                assert not dense, "--phys_fuse 2 and 3 hold the sparse Jacobian (use --phys_dense 0)"
                R = min(int(os.environ.get("XM_ROW_STRIDE", "64")), int(meta["sim"]["njmax"])) if fuse >= 3 else 0
                install_solver_fused(m, row_stride=R)
            if cull:  # same contacts: the plane filter on the geom's box, hull walks from a start table (xmimic/cull.py)
                from . import cull as _cull

                _cull.install()
                _cull.install_hull(m)
            mjw.step(m, d)  # loads every kernel module before the first graph capture (the state is overwritten per call)
            wp.synchronize_device(self.device)
        self.m, self.d = m, d
        staged = graph != "warp"

        def control_step(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), warm: wp.array2d(dtype=float),
                         ctrl: wp.array2d(dtype=float), fric: wp.array2d(dtype=wp.vec3), ipos: wp.array2d(dtype=wp.vec3),
                         qpos_o: wp.array2d(dtype=float), qvel_o: wp.array2d(dtype=float), warm_o: wp.array2d(dtype=float)):  # fmt: skip
            wp.copy(d.qpos, qpos)
            wp.copy(d.qvel, qvel)
            wp.copy(d.qacc_warmstart, warm)
            wp.copy(d.ctrl, ctrl)
            if staged:  # the staging buffers keep their address and their first values: the model reads them in place
                m.geom_friction, m.body_ipos = fric, ipos
            else:
                wp.copy(m.geom_friction, fric)
                wp.copy(m.body_ipos, ipos)
            for _ in range(substeps):
                mjw.step(m, d)
            wp.copy(qpos_o, d.qpos)
            wp.copy(qvel_o, d.qvel)
            wp.copy(warm_o, d.qacc_warmstart)

        kw = {"stage_in_argnames": STAGE_IN} if staged else {}
        self.call = wp.jax_callable(control_step, num_outputs=3, graph_mode=getattr(wp.JaxCallableGraphMode, GRAPH_MODES[graph]),
                                    vmap_method=None, output_dims={"qpos_o": (N, mjm.nq), "qvel_o": (N, mjm.nv), "warm_o": (N, mjm.nv)},
                                    **kw)  # fmt: skip
