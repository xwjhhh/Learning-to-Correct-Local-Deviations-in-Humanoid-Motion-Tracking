"""Batched G1 tracking simulator: MJX with the MuJoCo Warp backend, a port of blinkmimic/env.py (its --reset_masked
--bin_fix --fail_reset form). Resets are masked and fixed-size, nothing synchronizes with the host, and all state is a pytree.

Domain randomization is BlinkMimic's G1 default (dr.py): the contact friction of the robot geoms and a torso center-of-mass
offset once per world, joint encoder offsets once per episode. Together they form the sim context
xi = (friction, joint offsets, CoM offset), which the world model and the critic see.

A detail reproduced on purpose: BlinkMimic selects the ground as the geoms of body 0, but mjlab puts the plane on its own
body, so the selection is empty and the floor keeps friction 1.0. MuJoCo takes the larger friction of a contact pair, so the
robot's friction randomization U(0.3, 1.2) only acts within [1.0, 1.2]. XMimic changes only the robot geoms, as BlinkMimic.
"""

from __future__ import annotations

import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from mujoco import mjx

from .mdp import MAX_STEP_REWARD, flatten_state
from .motion import BIN_FRAMES
from .rot import mat_to_quat, mv3, quat_to_mat, so3_exp, tr3

DECIMATION = 4


class LeanData(NamedTuple):
    """TRACK PHYSICS generation 13 (XMIMIC_LEAN_SIM=1): the five arrays of the simulator state that the NablaEngine path
    reads and writes. It stands in for the MJX data (185 leaves) in the carry, so a call of the collection program
    flattens 180 leaves less."""

    qpos: jax.Array
    qvel: jax.Array
    qacc_warmstart: jax.Array
    ctrl: jax.Array
    time: jax.Array

    def replace(self, **kw):
        return self._replace(**kw)


def _search_rows(tab, row, q):
    """jnp.searchsorted(tab[row[i]], q[i], side="right", method="scan_unrolled") for every i as ONE unrolled binary search
    (the same midpoints and comparisons as JAX's scan form, so the same index)."""
    n = tab.shape[1]
    lo, hi = jnp.zeros(q.shape, jnp.int32), jnp.full(q.shape, n, jnp.int32)
    for _ in range(int(np.ceil(np.log2(n + 1)))):
        mid = (lo + hi) // 2
        left = q < tab[row, mid]
        lo, hi = jnp.where(left, lo, mid), jnp.where(left, mid, hi)
    return hi


def _set_cols(base, writes):
    """`base.at[:, idx].set(val)` for a chain of (idx, val) pairs as ONE concatenate of column slices: no scatter kernel
    (TRACK PHYSICS generation 19, under XMIMIC_TAIL_LEAN=1, bitwise). idx is a slice or an integer array of distinct columns. Later writes
    win, as in the chain. The switch off gives the chain itself."""
    if os.environ.get("XMIMIC_TAIL_LEAN", "0") != "1":
        for idx, val in writes:
            base = base.at[:, idx].set(val)
        return base
    n = base.shape[1]
    src = [(None, j) for j in range(n)]  # per column: (the array it comes from, None = base, and the column there)
    for idx, val in writes:
        for k, j in enumerate(np.arange(n)[idx] if isinstance(idx, slice) else np.asarray(idx)):
            src[int(j)] = (val, k)
    out, j = [], 0
    while j < n:  # a run of consecutive columns of one source is one slice
        a, k = src[j]
        e = j + 1
        while e < n and src[e][0] is a and src[e][1] == src[e - 1][1] + 1:
            e += 1
        out.append((base if a is None else a.astype(base.dtype))[:, k : k + e - j])
        j = e
    return out[0] if len(out) == 1 else jnp.concatenate(out, 1)


class XiLayout:
    """Layout of the sim context xi = (friction 1, joint offsets J, CoM offset 3) and its normalization (center and
    half-range, as blinkmimic.dr.XiLayout)."""

    def __init__(self, meta: dict):
        J = len(meta["joint_names"])
        lo, hi = meta["dr"]["friction_range"]
        self.J = J
        self.dim = 1 + J + 3
        self.friction, self.joint_offset, self.com = slice(0, 1), slice(1, 1 + J), slice(1 + J, 4 + J)
        self.center = np.asarray([(lo + hi) / 2] + [0.0] * J + [0.0] * 3, np.float32)
        half = meta["dr"]["joint_offset"].get(".*", 0.01)
        self.offset_half = np.full((J,), max(half, 1e-6), np.float32)
        self.scale = np.asarray([(hi - lo) / 2] + [max(half, 1e-6)] * J + [0.05] * 3, np.float32)

    def normalize(self, xi):
        return (xi - self.center) / self.scale


FAIL_LEAD_MAX = 10  # PROBE generation 10: the largest --fail_lead (static loop length)

def delay_blend(delay_sub, a, a_prev, a_prev2):
    """Exact substep-averaged effective action for delay_sub in 0..2*DECIMATION (differentiable in BPTT)."""
    d = delay_sub.astype(jnp.float32)[..., None] / float(DECIMATION)
    w0 = jnp.clip(1.0 - d, 0.0, 1.0)
    w2 = jnp.clip(d - 1.0, 0.0, 1.0)
    w1 = 1.0 - w0 - w2
    return w0 * a + w1 * a_prev + w2 * a_prev2


def _motor_vmax(effort: np.ndarray) -> np.ndarray:
    """Default no-load angular speeds (rad/s) by motor torque class (Unitree G1 PMSM actuators)."""
    e = np.asarray(effort, dtype=np.float32)
    return np.where(e >= 120.0, 20.0, np.where(e >= 70.0, 32.0, np.where(e >= 20.0, 37.0, 22.0))).astype(np.float32)


class Sim:
    """``num_envs`` G1 worlds stepped together at 50 Hz (4 physics substeps of 5 ms per control step).

    Training mode samples reset frames from the reset bins (weighted by low return, recent failures and the probes' focus)
    and randomizes; ``eval_mode`` resets exactly onto the reference, without randomization and without timeouts."""

    def __init__(self, mj_model, meta: dict, num_envs: int, mdp, eval_mode: bool = False, gamma: float = 0.99,
                 max_episode_steps: int = 500, fail_reset: float = 0.0, device=None, physics: str = "mjwarp",
                 nabla_iters: int = 100, settled_starts: int = 0, delay_max_substeps: int = 0, speed_limit: int = 0,
                 dr_pd: float = 0.0, track_prev2: bool = False):  # fmt: skip
        from warp import JaxCallableGraphMode

        self.m, self.meta, self.N, self.mdp = mj_model, meta, num_envs, mdp
        self.eval_mode = eval_mode
        self.gamma, self.fail_reset = gamma, fail_reset
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.owner = None  # the trainer (PROBE generation 9): its cfg is read at trace time by _c
        self.settled_starts = bool(settled_starts)
        self.delay_max_substeps = 0 if eval_mode else int(delay_max_substeps)
        self.speed_limit = bool(speed_limit)
        self.dr_pd = 0.0 if eval_mode else float(dr_pd)
        self.track_prev2 = bool(track_prev2) or self.delay_max_substeps > 0
        self.substep_act = (self.delay_max_substeps > 0) or self.speed_limit or (self.dr_pd > 0.0)
        self.J = len(meta["joint_names"])
        self.layout = XiLayout(meta)
        self.qadr = np.asarray(meta["qpos_adr"])
        self.dadr = np.asarray(meta["dof_adr"])
        self.act = np.asarray(meta["actuator_of_joint"])
        self.fq, self.fd = meta["free_qpos_adr"], meta["free_dof_adr"]
        self.default_q = np.asarray(meta["default_joint_pos"], np.float32)
        self.alpha = np.asarray(meta["action_scale"], np.float32)
        self.kp = np.asarray(mj_model.actuator_gainprm[self.act, 0], np.float32)
        self.kd = np.asarray(-mj_model.actuator_biasprm[self.act, 2], np.float32)
        self.effort = np.asarray(mj_model.actuator_forcerange[self.act, 1], np.float32)
        self.vmax = np.asarray(meta["motor_vmax"], np.float32) if "motor_vmax" in meta else _motor_vmax(self.effort)
        self.robot_geoms = np.asarray(meta["robot_geom_ids"])
        self.ground_geoms = np.asarray(meta.get("ground_geom_ids", []))
        self.com_body = meta["com_body_id"]
        self.com_range = np.asarray(meta["com_range"], np.float32)
        dr = meta["dr"]
        self.reset_pos, self.reset_rot = np.asarray(dr["reset_pos"], np.float32), np.asarray(dr["reset_rot"], np.float32)
        self.reset_lin_vel, self.reset_ang_vel = np.asarray(dr["reset_lin_vel"], np.float32), np.asarray(dr["reset_ang_vel"], np.float32)
        self.reset_joint_pos, self.reset_joint_vel = dr["reset_joint_pos"], dr["reset_joint_vel"]
        device = device if device is not None else jax.devices()[0]
        # Warp's own CUDA-graph capture of each physics call (graph mode "jax", XLA capturing the Warp call, is not supported)
        # TRACK LAYOUT knobs (tests): XMIMIC_GRAPH_CACHE=N keeps N captured graphs per Warp callable instead of 32,
        # XMIMIC_GRAPH_MODE=WARP_STAGED_EX (or WARP_STAGED) for the training worlds only.
        import warp as wp

        if (os.environ.get("XMIMIC_GRAPH_CACHE") or os.environ.get("XMIMIC_RECAPTURE_EVERY")) and not hasattr(wp, "_xm_jax_callable"):
            wp._xm_jax_callable, wp._xm_callables = wp.jax_callable, []

            def _jc(*a, **k):
                if os.environ.get("XMIMIC_GRAPH_CACHE"):
                    k.setdefault("graph_cache_max", int(os.environ["XMIMIC_GRAPH_CACHE"]))
                c = wp._xm_jax_callable(*a, **k)
                wp._xm_callables.append(c)  # XMIMIC_RECAPTURE_EVERY clears their graph caches
                return c

            wp.jax_callable = _jc
        gm = JaxCallableGraphMode.WARP if eval_mode else getattr(JaxCallableGraphMode, os.environ.get("XMIMIC_GRAPH_MODE", "WARP"))
        self.mx = mjx.put_model(mj_model, impl="warp", device=device, graph_mode=gm)
        self.dx0 = mjx.make_data(mj_model, impl="warp", device=device, naconmax=num_envs * meta["sim"]["nconmax"], njmax=meta["sim"]["njmax"])
        self.model_axes = jax.tree.map(lambda _: None, self.mx).replace(geom_friction=0, body_ipos=0)
        self.physics_kind = physics
        if physics == "nabla":
            self._init_nabla(mj_model, meta, nabla_iters)

    def _init_nabla(self, mj_model, meta, iters):
        """TRACK-NABLA: NablaEngine's forest engine as the training physics (generated CUDA, one FFI call per control step).
        The engine needs xmimic's scene converted: static bodies fused into their parents and the type-mask contacts as
        explicit pairs (nablaengine.envs.convert.to_engine). Measured on 1024 states: equal to MuJoCo C at float32 level
        without the CoM offset. With it the dynamics differ slightly: the head (1.036 kg) is fused into the torso, so the
        offset moves torso + head. The offset is scaled by m_torso / m_fused, which keeps the robot's first mass moment."""
        import glob
        import os

        import mujoco
        from nablaengine import jax_ffi
        from nablaengine.envs import convert

        from .model import ASSETS

        xml = (ASSETS / "scene.xml").read_text()
        assets = {os.path.relpath(f, ASSETS): open(f, "rb").read() for f in glob.glob(str(ASSETS / "assets" / "**" / "*"), recursive=True) if os.path.isfile(f)}
        m = convert.to_engine(xml, assets=assets).model
        for k in ("timestep", "integrator", "cone", "solver", "iterations", "tolerance", "ls_iterations", "ls_tolerance", "ccd_iterations", "impratio"):
            setattr(m.opt, k, getattr(mj_model.opt, k))
        for field, value in meta["exact"].items():  # the exact values where the converted model kept the array's size
            v = np.asarray(value, dtype=np.float64)
            if getattr(m, field).size == v.size:
                getattr(m, field)[:] = v.reshape(getattr(m, field).shape)
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, self.com_body)
        fused = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        self.nb_com_scale = float(mj_model.body_mass[self.com_body] / m.body_mass[fused])
        self.nb_iters = int(iters)
        from . import nabla_fast

        nabla_fast.install()  # --nabla_hull / --nabla_defer: edits the generated CUDA text before the library is built
        self.nb_info = jax_ffi.init(model=m, foot_pairs=list(range(m.npair)), com_body=name, max_contacts=64, max_rows=320)
        self.nb_step = jax_ffi.step

    def _substep_ctrl(self, q, qd, target, kp_s, kd_s):
        """Convert desired joint target + optional PD DR & asymmetric DC motor torque-speed roll-off into an equivalent
        ctrl input for MuJoCo/Nabla's fixed (kp, kd) affine position actuator."""
        tau = (kp_s * self.kp) * (target - q) - (kd_s * self.kd) * qd
        if self.speed_limit:
            vspan = 0.5 * self.vmax
            lim_hi = self.effort * jnp.clip((self.vmax - qd) / vspan, 0.0, 1.0)
            lim_lo = -self.effort * jnp.clip((self.vmax + qd) / vspan, 0.0, 1.0)
            tau = jnp.clip(tau, lim_lo, lim_hi)
        else:
            tau = jnp.clip(tau, -self.effort, self.effort)
        return q + (tau + self.kd * qd) / jnp.maximum(self.kp, 1e-6)

    def physics_nabla(self, data, target, xi, a_seq=None, delay_sub=None, kp_s=None, kd_s=None):
        """One control step of every world in NablaEngine. When substep_act is False (default), runs ONE FFI call with
        substeps=DECIMATION (zero overhead). When substep delay, speed_limit or dr_pd is active, steps substep-by-substep."""
        L = self.layout
        fric = xi[:, L.friction.start] if self.dr_pd > 0.0 else jnp.maximum(xi[:, L.friction.start], 1.0)
        com = xi[:, L.com] * self.nb_com_scale
        if not self.substep_act:
            ctrl = _set_cols(data.ctrl, [(self.act, target)])
            q, v, w = self.nb_step(data.qpos, data.qvel, data.qacc_warmstart, ctrl, fric, com, iterations=self.nb_iters, substeps=DECIMATION)
            return data.replace(qpos=q, qvel=v, qacc_warmstart=w, ctrl=ctrl, time=data.time + DECIMATION * self.m.opt.timestep)
        a_cur, a_p1, a_p2 = a_seq
        dq0 = xi[:, L.joint_offset]
        q, v, w, ctrl = data.qpos, data.qvel, data.qacc_warmstart, data.ctrl
        for sub in range(DECIMATION):
            if self.delay_max_substeps > 0:
                a_sub = jnp.where(delay_sub[:, None] <= sub, a_cur, jnp.where(delay_sub[:, None] <= sub + DECIMATION, a_p1, a_p2))
                tgt_sub = self.default_q + dq0 + self.alpha * a_sub
            else:
                tgt_sub = target
            c_sub = self._substep_ctrl(q[:, self.qadr], v[:, self.dadr], tgt_sub, kp_s, kd_s)
            ctrl = _set_cols(ctrl, [(self.act, c_sub)])
            q, v, w = self.nb_step(q, v, w, ctrl, fric, com, iterations=self.nb_iters, substeps=1)
        return data.replace(qpos=q, qvel=v, qacc_warmstart=w, ctrl=ctrl, time=data.time + DECIMATION * self.m.opt.timestep)

    def _c(self, name, default):
        """A recipe value read through the trainer's cfg at trace time (PROBE generation 9). The sweep engine swaps that cfg
        for a view that returns traced scalars, so these values become runtime inputs. Without a trainer: the default."""
        o = self.owner
        return default if o is None else getattr(o.cfg, name)

    def _cap(self):
        """The episode cap in control steps (a scalar, or one value per world when a share of the worlds plays long)."""
        if self.eval_mode:
            return self.max_episode_steps
        cap, ls = self._c("max_episode_steps", self.max_episode_steps), self._c("ep_long_share", 0.0)
        ss = self._c("src_share", 0.0)
        ls_off, ss_off = isinstance(ls, float) and ls == 0.0, isinstance(ss, float) and ss == 0.0
        if ls_off and ss_off:
            return cap
        idx = jnp.arange(self.N)
        if not ls_off:
            cap = jnp.where(idx < self.N * ls, jnp.maximum(cap, self._c("ep_long_cap", 500)), cap)
        if not ss_off:  # PROBE generation 10: the source worlds are the last ones, so both shares can be used together
            cap = jnp.where(idx >= self.N * (1.0 - ss), self._c("src_cap", 500), cap)
        return cap

    # ------------------------------------------------------------------ setup
    def init(self, key, motion):
        """Batched model (per-env friction and CoM), initial env state, every world reset onto the reference."""
        N, L = self.N, self.layout
        kf, kc, kr = jax.random.split(key, 3)
        xi = jnp.zeros((N, L.dim))
        if self.eval_mode:
            fric = jnp.ones((N, 1))
            com = jnp.zeros((N, 3))
        else:
            lo, hi = (0.4, 1.25) if self.dr_pd > 0.0 else self.meta["dr"]["friction_range"]
            fric = jax.random.uniform(kf, (N, 1), minval=lo, maxval=hi)
            com = jax.random.uniform(kc, (N, 3), minval=self.com_range[:, 0], maxval=self.com_range[:, 1])
        xi = xi.at[:, L.friction].set(fric).at[:, L.com].set(com)
        fr = jnp.broadcast_to(self.mx.geom_friction, (N,) + self.mx.geom_friction.shape)
        fr = fr.at[:, self.robot_geoms, 0].set(fric)
        if self.dr_pd > 0.0 and len(self.ground_geoms) > 0:
            fr = fr.at[:, self.ground_geoms, 0].set(fric)
        ip = jnp.broadcast_to(self.mx.body_ipos, (N,) + self.mx.body_ipos.shape)
        ip = ip.at[:, self.com_body].add(com)
        model_b = self.mx.replace(geom_friction=fr, body_ipos=ip)
        nb = motion.num_bins
        data = jax.vmap(lambda q: self.dx0.replace(qpos=q))(jnp.tile(self.dx0.qpos[None], (N, 1)))
        if self.physics_kind == "nabla" and os.environ.get("XMIMIC_LEAN_SIM", "0") == "1":
            # TRACK PHYSICS generation 13: NablaEngine reads five arrays of the data and nothing of the batched MJX model.
            # The same arrays (same values, shapes and types) in a small container, and no model in the consts.
            data = LeanData(*(getattr(data, k) for k in LeanData._fields))
            model_b = ()
        st = {
            "data": data, "xi": xi,
            "f": jnp.zeros(N, jnp.int32), "ep_step": jnp.zeros(N, jnp.int32), "a_prev": jnp.zeros((N, self.J)),
            "start_bin": jnp.zeros(N, jnp.int32), "ep_disc_ret": jnp.zeros(N), "ep_ret": jnp.zeros(N),
            "bin_G": jnp.zeros(nb), "bin_w_avg": jnp.full(nb, 1.0 / nb, jnp.float32), "bin_fail": jnp.zeros(nb),
            "bin_r": jnp.ones(nb),
            "focus_q": jnp.full(nb, 1.0 / nb, jnp.float32), "focus_share": jnp.zeros((), jnp.float32),
            "done_eval": jnp.zeros(N, bool), "failed_eval": jnp.zeros(N, bool),
        }  # fmt: skip
        if self.track_prev2:
            st["a_prev2"] = jnp.zeros((N, self.J), jnp.float32)
        if self.delay_max_substeps > 0:
            st["delay_sub"] = jnp.zeros(N, jnp.int32)
        if self.dr_pd > 0.0:
            st["kp_s"] = jnp.ones((N, self.J), jnp.float32)
            st["kd_s"] = jnp.ones((N, self.J), jnp.float32)
        prev = np.arange(nb) - 1
        bin_clip = np.asarray(motion.bin_clip)
        self.bin_prev = np.asarray(np.where((prev >= 0) & (bin_clip[np.maximum(prev, 0)] == bin_clip), prev, prev + 1))
        # PROBE generation 10 (--prior_share): the lowest R22 of the reference root per reset bin, from the motion data
        r22min = np.full(nb, 1.0, np.float32)
        np.minimum.at(r22min, np.asarray(motion.frame_bin), np.asarray(motion.root_R[:, 2, 2]))
        self.bin_r22 = r22min
        # PROBE generation 11 (--def_share): 1 / (bins of the bin's clip), mean 1 over the bins
        ic = 1.0 / np.bincount(bin_clip)[bin_clip].astype(np.float32)
        self.bin_iclip = ic / ic.mean()
        st = self.reset_masked(motion, st, jnp.ones(N, bool), kr)
        return model_b, st

    # ------------------------------------------------------------------ state
    def state(self, data):
        qpos, qvel = data.qpos, data.qvel
        R = quat_to_mat(qpos[:, self.fq + 3 : self.fq + 7])
        return (qpos[:, self.fq : self.fq + 3], R, qvel[:, self.fd : self.fd + 3], mv3(R, qvel[:, self.fd + 3 : self.fd + 6]),
                qpos[:, self.qadr], qvel[:, self.dadr])  # fmt: skip

    # ------------------------------------------------------------------ reset
    def soft_part(self, st, temp, G_max, k):
        """The low-return part of the reset mixture over the start bins (TRACK-SCALE, patch SCALE_02, in the option form of
        PROBE_12). k = 0: softmax(-temp G / G_max). k > 0: softmax(k z) of the standard score z = (mean G - G) / std G over
        the bins, cut at soft_zmax, so that one bin with a very low return cannot take the whole part."""
        base = jax.nn.softmax(-temp * st["bin_G"] / G_max)
        if isinstance(k, float) and k == 0.0:
            return base
        g = st["bin_G"] / G_max
        mu = g.mean()
        z = jnp.minimum((mu - g) / (jnp.sqrt(((g - mu) ** 2).mean()) + 1e-6), self._c("soft_zmax", 3.0))
        return jnp.where(k > 0, jax.nn.softmax(k * z), base)

    def _lead_sum(self, w, lead, acc=None):
        """acc + B w + B^2 w + ... + B^lead w, where B moves the weight of a bin to the bin before it in its clip and keeps it
        at a clip's first bin: the loop `w = zeros.at[bin_prev].add(w); acc = acc + w * (k < lead)` without a scatter.
        (B^k w)[t] = w[t + k] when bin t + k lies in the clip of bin t, plus, at a clip's first bin, (B^(k-1) w)[t]. The masks
        are constants, every element sees the additions of the loop in the same order: bitwise equal, one fused kernel."""
        nb = w.shape[0]
        ar = np.arange(nb)
        assert np.all((self.bin_prev == ar) | (self.bin_prev == ar - 1)), "bin_prev is not 'the bin before inside a clip'"
        own = (self.bin_prev == ar).astype(np.float32)  # 1 at a clip's first bin
        first = np.maximum.accumulate(np.where(own > 0, ar, 0))  # the first bin of every bin's clip
        static = isinstance(lead, int)
        u = w * own
        for k in range(1, (min(lead, FAIL_LEAD_MAX) if static else FAIL_LEAD_MAX) + 1):  # the loop's bound: FAIL_LEAD_MAX steps
            if k < nb:
                same = np.zeros(nb, np.float32)
                same[: nb - k] = first[k:] == first[: nb - k]  # bin t + k is in the clip of bin t
                u = jnp.concatenate((w[k:], w[:k])) * same + u * own
            else:  # fewer bins than steps: only the weight at the clips' first bins is left
                u = u * own
            term = u if static else u * (k - 1 < lead)
            acc = term if acc is None else acc + term
        return jnp.zeros_like(w) if acc is None else acc

    def sample_frames(self, motion, st, key, gate):
        """Reset frames: a bin from BlinkMimic's mixture (uniform, low-return softmax, its running average, recent
        failures, and the probes' focus distribution), then a uniform frame inside the bin."""
        nb = motion.num_bins
        G_max = MAX_STEP_REWARD / (1 - self.gamma)
        uni, sw, temp = self._c("reset_uni", 0.5), self._c("reset_soft", 0.4), self._c("reset_temp", 25.0)
        sk = self._c("soft_k", 0.0)  # TRACK-SCALE (SCALE_02): k > 0 = the low-return part by the standard score
        ksq = self._c("reset_keep_sq", 0)
        if all(isinstance(x, float) for x in (uni, sw, temp, sk)) and (uni, sw, temp, sk) == (0.5, 0.4, 25.0, 0.0) and not ksq:  # the published mixture
            soft = jax.nn.softmax(-25.0 * st["bin_G"] / G_max)
            w_avg = jnp.where(gate, st["bin_w_avg"] * 0.999 + 0.001 * soft, st["bin_w_avg"])
            probs = 0.5 / nb + 0.4 * soft + 0.1 * w_avg / w_avg.sum()
        else:  # PROBE generation 9: the same mixture with other shares or another sharpness
            soft = self.soft_part(st, temp, G_max, sk)
            keep_upd = (soft * soft) if ksq else soft
            w_avg = jnp.where(gate, st["bin_w_avg"] * 0.999 + 0.001 * keep_upd, st["bin_w_avg"])
            probs = uni / nb + sw * soft + (1.0 - uni - sw) * w_avg / jnp.maximum(w_avg.sum(), 1e-12)
        ds = self._c("def_share", 0.0)
        if not (isinstance(ds, float) and ds == 0.0) and getattr(self, "bin_iclip", None) is not None:
            # PROBE generation 11: bins where the policy tracks worse than the mean, in the evaluator's measure
            dq = jnp.maximum(st["bin_r"].mean() - st["bin_r"], 0.0) ** self._c("def_pow", 1.0)
            dq = dq * jnp.asarray(self.bin_iclip) ** self._c("def_clipw", 1.0)
            probs = jnp.where(dq.sum() > 0, (1 - ds) * probs + ds * dq / jnp.maximum(dq.sum(), 1e-9), probs)
        lean = os.environ.get("XMIMIC_TAIL_LEAN", "0") == "1"
        if self.fail_reset > 0:
            fr = self._c("fail_reset", self.fail_reset)
            lead = self._c("fail_lead", 1)
            if lean:
                fail = self._lead_sum(st["bin_fail"], lead)  # TRACK PHYSICS generations 12 and 20: the same sums without a scatter
            elif isinstance(lead, int) and lead == 1:  # the published rule: one bin before the fall
                fail = jnp.zeros(nb).at[self.bin_prev].add(st["bin_fail"])
            else:  # PROBE generation 10: spread over the bins 1..lead before the fall (lead 1 gives the published values)
                w, fail = st["bin_fail"], jnp.zeros(nb)
                for k in range(FAIL_LEAD_MAX):
                    w = jnp.zeros(nb).at[self.bin_prev].add(w)
                    fail = fail + w * (k < lead)
            fail = fail / jnp.maximum(fail.sum(), 1e-6)
            probs = (1 - fr) * probs + fr * jnp.where(fail.sum() > 0, fail, probs)
        probs = (1 - st["focus_share"]) * probs + st["focus_share"] * st["focus_q"]
        kb, kf = jax.random.split(key)
        ss = self._c("src_share", 0.0)
        src_on = self.fail_reset > 0 and not (isinstance(ss, float) and ss == 0.0)
        if src_on:  # PROBE generation 10: the source worlds draw only from the current falls and the probes' focus
            fs = st["focus_share"]
            a = (1 - fs) * fr * (fail.sum() > 0)
            src = jnp.where(a + fs > 0, (a * fail + fs * st["focus_q"]) / jnp.maximum(a + fs, 1e-6), probs)
            ps = self._c("prior_share", 0.0)
            if not (isinstance(ps, float) and ps == 0.0) and getattr(self, "bin_r22", None) is not None:
                # PRE: bins up to prior_lead before a bin with a tilted reference root (the acrobatic moves)
                w = (jnp.asarray(self.bin_r22) < self._c("prior_r22", -0.3)).astype(jnp.float32)
                pq, pl = w, self._c("prior_lead", 6)
                if lean:
                    pq = self._lead_sum(w, pl, acc=w)
                else:
                    for k in range(FAIL_LEAD_MAX):
                        w = jnp.zeros(nb).at[self.bin_prev].add(w)
                        pq = pq + w * (k < pl)
                src = jnp.where(pq.sum() > 0, (1 - ps) * src + ps * pq / jnp.maximum(pq.sum(), 1e-6), src)
            is_src = jnp.arange(self.N) >= self.N * (1.0 - ss)
        if os.environ.get("XMIMIC_BIN_SAMPLER", "gumbel") == "icdf":
            # TRACK LAYOUT knob: the same categorical distribution by inverse CDF (N uniforms and a binary search) instead
            # of N x num_bins Gumbel draws. Another random stream, so a run with it is not bitwise the reference.
            if src_on:  # TRACK PHYSICS generation 20: both tables in one cumulative sum and one search
                cdf2 = jnp.cumsum(jnp.maximum(jnp.stack((probs, src)), 1e-30), 1)
                u = jax.random.uniform(kb, (self.N,)) * cdf2[0, -1]
                uq = jnp.where(is_src, u / cdf2[0, -1] * cdf2[1, -1], u)
                bins = jnp.clip(_search_rows(cdf2, is_src.astype(jnp.int32), uq), 0, nb - 1).astype(jnp.int32)
            else:
                cdf = jnp.cumsum(jnp.maximum(probs, 1e-30))
                u = jax.random.uniform(kb, (self.N,)) * cdf[-1]
                bins = jnp.clip(jnp.searchsorted(cdf, u, side="right", method="scan_unrolled"), 0, nb - 1).astype(jnp.int32)
        elif src_on:  # per-world logits: the same Gumbel numbers as the published draw
            lg = jnp.where(is_src[:, None], jnp.log(jnp.maximum(src, 1e-30))[None], jnp.log(jnp.maximum(probs, 1e-30))[None])
            bins = jax.random.categorical(kb, lg)
        else:
            bins = jax.random.categorical(kb, jnp.log(jnp.maximum(probs, 1e-30)), shape=(self.N,))
        start = motion.bin_start[bins]
        end = jnp.minimum(start + BIN_FRAMES, motion.clip_end[motion.bin_clip[bins]])
        f = start + (jax.random.uniform(kf, (self.N,)) * (end - start)).astype(jnp.int32)
        return f, bins, w_avg

    def reset_masked(self, motion, st, mask, key, frames=None):
        """Reset the worlds where mask is true onto reference frames (sampled, or ``frames``); others stay bitwise unchanged."""
        N, J = self.N, self.J
        ks = jax.random.split(key, 8)
        if frames is None:
            frames, bins, w_avg = self.sample_frames(motion, st, ks[0], mask.any())
        else:
            bins, w_avg = motion.frame_bin[frames], st["bin_w_avg"]
        p, R, v, w, q, qd = motion.ref_state(frames)
        if not self.eval_mode:
            u = lambda k, half: (2 * jax.random.uniform(k, (N, half.shape[0])) - 1) * half  # noqa: E731
            p = p + u(ks[1], self.reset_pos)
            R = jnp.einsum("nij,njk->nik", so3_exp(u(ks[2], self.reset_rot)), R)
            v = v + u(ks[3], self.reset_lin_vel)
            w = w + u(ks[4], self.reset_ang_vel)
            q = q + (2 * jax.random.uniform(ks[5], (N, J)) - 1) * self.reset_joint_pos
            if self.reset_joint_vel > 0:
                qd = qd + (2 * jax.random.uniform(ks[6], (N, J)) - 1) * self.reset_joint_vel
        q = jnp.clip(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        d, d1 = mask, mask[:, None]
        data = st["data"]
        qpos = _set_cols(data.qpos, [(slice(self.fq, self.fq + 3), p), (slice(self.fq + 3, self.fq + 7), mat_to_quat(R)), (self.qadr, q)])
        qvel = _set_cols(data.qvel, [(slice(self.fd, self.fd + 3), v), (slice(self.fd + 3, self.fd + 6), mv3(tr3(R), w)), (self.dadr, qd)])
        ctrl = _set_cols(data.ctrl, [(self.act, q)])
        data = data.replace(qpos=jnp.where(d1, qpos, data.qpos), qvel=jnp.where(d1, qvel, data.qvel), ctrl=jnp.where(d1, ctrl, data.ctrl),
                            qacc_warmstart=jnp.where(d1, 0.0, data.qacc_warmstart), time=jnp.where(d, 0.0, data.time))  # fmt: skip
        xi = st["xi"]
        if not self.eval_mode:
            L = self.layout
            new = (2 * jax.random.uniform(ks[7], (N, J)) - 1) * L.offset_half
            xi = xi.at[:, L.joint_offset].set(jnp.where(d1, new, xi[:, L.joint_offset]))
        a_init = (q - self.default_q - xi[:, self.layout.joint_offset]) / self.alpha if self.settled_starts else 0.0
        out = {**st, "data": data, "xi": xi, "bin_w_avg": w_avg,
               "f": jnp.where(d, frames, st["f"]), "ep_step": jnp.where(d, 0, st["ep_step"]),
               "a_prev": jnp.where(d1, a_init, st["a_prev"]), "start_bin": jnp.where(d, bins, st["start_bin"]),
               "ep_disc_ret": jnp.where(d, 0.0, st["ep_disc_ret"]), "ep_ret": jnp.where(d, 0.0, st["ep_ret"])}  # fmt: skip
        if self.track_prev2:
            out["a_prev2"] = jnp.where(d1, a_init, st["a_prev2"])
        if self.delay_max_substeps > 0:
            kd_sub = jax.random.fold_in(key, 701)
            dsub = jax.random.randint(kd_sub, (N,), 0, self.delay_max_substeps + 1)
            out["delay_sub"] = jnp.where(d, dsub, st["delay_sub"])
        if self.dr_pd > 0.0:
            kkp, kkd = jax.random.split(jax.random.fold_in(key, 703))
            lo, hi = 1.0 - self.dr_pd, 1.0 + self.dr_pd
            out["kp_s"] = jnp.where(d1, jax.random.uniform(kkp, (N, J), minval=lo, maxval=hi), st["kp_s"])
            out["kd_s"] = jnp.where(d1, jax.random.uniform(kkd, (N, J), minval=lo, maxval=hi), st["kd_s"])
        return out

    # ------------------------------------------------------------------ step
    thin = None  # set_physics("thin"): MuJoCo Warp called directly, one Warp call per control step (xmimic/thin.py)

    def set_physics(self, call: str = "mjx", graph: str = "staged", fuse: int = 0, dense: int = 0, device=None, cull: int = 0):
        """Choose the physics call. "mjx" is the reference (4 MJX steps per control step). "thin" runs the same MuJoCo Warp
        step on a model and data that stay in Warp memory, as one captured graph per control step."""
        assert call in ("mjx", "thin"), "--phys_call must be mjx or thin"
        assert not cull or call == "thin", "--phys_cull 1 needs --phys_call thin (the start tables live in the thin call's Warp model)"
        if call == "thin":
            from .thin import ThinPhysics

            device = device if device is not None else jax.devices()[0]
            self.thin = ThinPhysics(self.m, self.meta, self.N, device, DECIMATION, graph=graph, fuse=fuse, dense=dense, cull=cull)

    def physics(self, model_b, data, target, xi=None, a_seq=None, delay_sub=None, kp_s=None, kd_s=None):
        """PD targets in, 4 physics substeps per world (per-world friction and CoM through the batched model)."""
        if self.thin is not None and not self.substep_act:
            ctrl = data.ctrl.at[:, self.act].set(target)
            q, v, w = self.thin.call(data.qpos, data.qvel, data.qacc_warmstart, ctrl, model_b.geom_friction, model_b.body_ipos)
            t = data.time
            for _ in range(DECIMATION):
                t = t + self.m.opt.timestep
            return data.replace(qpos=q, qvel=v, qacc_warmstart=w, ctrl=ctrl, time=t)

        if not self.substep_act:
            def one(model, d, tgt):
                d = d.replace(ctrl=d.ctrl.at[self.act].set(tgt))
                return jax.lax.fori_loop(0, DECIMATION, lambda _, dd: mjx.step(model, dd), d)

            return jax.vmap(one, in_axes=(self.model_axes, 0, 0))(model_b, data, target)

        a_cur, a_p1, a_p2 = a_seq
        dq0 = xi[:, self.layout.joint_offset]

        def step_one_sub(d_all, sub):
            if self.delay_max_substeps > 0:
                a_sub = jnp.where(delay_sub[:, None] <= sub, a_cur, jnp.where(delay_sub[:, None] <= sub + DECIMATION, a_p1, a_p2))
                tgt_sub = self.default_q + dq0 + self.alpha * a_sub
            else:
                tgt_sub = target
            c_sub = self._substep_ctrl(d_all.qpos[:, self.qadr], d_all.qvel[:, self.dadr], tgt_sub, kp_s, kd_s)
            return jax.vmap(lambda m_, d_, c_: mjx.step(m_, d_.replace(ctrl=d_.ctrl.at[self.act].set(c_))),
                            in_axes=(self.model_axes, 0, 0))(model_b, d_all, c_sub)

        for sub in range(DECIMATION):
            data = step_one_sub(data, sub)
        return data

    def observe(self, motion, st, key=None):
        o = self.mdp.obs(motion, self.state(st["data"]), st["a_prev"], st["xi"], st["f"])
        return o if key is None else self.mdp.add_noise(key, o)

    def step_core(self, model_b, motion, st, a, lean=False):
        """Apply the action, run 4 physics substeps, label the transition (BlinkMimic TrackingSim.step_core)."""
        S = self.state(st["data"])
        f, xi, a_prev, ep_step = st["f"], st["xi"], st["a_prev"], st["ep_step"]
        target = self.default_q + xi[:, self.layout.joint_offset] + self.alpha * a
        if self.substep_act:
            a_p2 = st["a_prev2"] if self.track_prev2 else a_prev
            dsub = st["delay_sub"] if self.delay_max_substeps > 0 else jnp.zeros(a.shape[0], jnp.int32)
            kp_s = st["kp_s"] if self.dr_pd > 0.0 else 1.0
            kd_s = st["kd_s"] if self.dr_pd > 0.0 else 1.0
            if self.physics_kind == "nabla":
                data = self.physics_nabla(st["data"], target, xi, a_seq=(a, a_prev, a_p2), delay_sub=dsub, kp_s=kp_s, kd_s=kd_s)
            else:
                data = self.physics(model_b, st["data"], target, xi=xi, a_seq=(a, a_prev, a_p2), delay_sub=dsub, kp_s=kp_s, kd_s=kd_s)
            a_eff = delay_blend(dsub, a, a_prev, a_p2) if self.delay_max_substeps > 0 else a
        else:
            data = self.physics_nabla(st["data"], target, xi) if self.physics_kind == "nabla" else self.physics(model_b, st["data"], target)
            a_eff = a
        S1 = self.state(data)
        f1 = f + 1
        # lean (PROBE track, --eprobe_lean): no reward, for probe sweeps, which read only the termination
        if lean:
            r = jnp.zeros(a.shape[0], jnp.float32)
        elif self.mdp.obs_mode == "default" and os.environ.get("XMIMIC_KIN_SOA", "0") == "1" and (self.eval_mode or self.N >= 3072):
            # TRACK PHYSICS generation 14: one array per component and world.
            # A training simulator takes it from 3072 worlds on only: below, XLA cuts this graph into other kernels (the joint
            # gathers and the kinematic chain inside several of them) and the step is slower than with reward() (2048 worlds on
            # an L40S: 3.07 against 1.88 ms). A simulator with eval_mode (the probe sweeps) keeps it at every world count, so
            # that the guard changes no program of a form word.
            r = self.mdp.reward_soa(motion, S1, f1, a, a_prev)
        else:
            r = self.mdp.reward(motion, S1, f1, a, a_prev)
        term = self.mdp.termination(motion, S1, f1, rot=0.0 if (self.eval_mode or self.mdp.obs_mode == "tilt") else self._c("term_rot", 0.0))  # TRACK XSLAYOUT: term_rot
        timeout = (f1 >= motion.clip_end[motion.clip_id[f]]) | (ep_step + 1 >= self._cap())
        done = term | timeout
        out = {"s": flatten_state(S), "a": a_eff, "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r, "term": term,
               "done": done, "ep_step": ep_step, "xi": xi, "cut": done}  # fmt: skip
        if self.track_prev2:
            out["a_prev2"] = st["a_prev2"]
        if self.delay_max_substeps > 0:
            out["delay_sub"] = st["delay_sub"]
        st = {**st, "data": data, "f": f1, "ep_step": ep_step + 1, "a_prev": a,
              "ep_disc_ret": st["ep_disc_ret"] + self.gamma ** ep_step.astype(jnp.float32) * r, "ep_ret": st["ep_ret"] + r}  # fmt: skip
        if self.track_prev2:
            st["a_prev2"] = a_prev
        if self.eval_mode:
            st["failed_eval"] = st["failed_eval"] | (term & ~st["done_eval"])
            st["done_eval"] = st["done_eval"] | done
        return st, out

    def step_tail(self, motion, st, out, key):
        """Bin statistics of the ended episodes and masked resets (BlinkMimic step_tail_masked, --bin_fix)."""
        done, term, f = out["done"], out["term"], out["f"]
        dw = done.astype(jnp.float32)
        T = st["ep_step"].astype(jnp.float32)
        boot = jnp.where(term, 0.0, self.gamma**T * (st["ep_ret"] / T) / (1 - self.gamma))
        G = st["ep_disc_ret"] + boot
        st = {**st, "bin_G": _bin_ema_w(st["bin_G"], st["start_bin"], G, dw, self._c("bin_ema", 0.8))}
        if self.fail_reset > 0:
            fb = motion.frame_bin[jnp.minimum(f, motion.num_frames - 1)]
            fd = self._c("fail_decay", 0.999)
            bf = jnp.where(done.any(), st["bin_fail"] * (0.999 if isinstance(fd, float) and fd == 0.999 else fd), st["bin_fail"])
            st["bin_fail"] = _bin_ema_w(bf, fb, term.astype(jnp.float32), dw, 0.9)
        ds = self._c("def_share", 0.0)
        if not (isinstance(ds, float) and ds == 0.0):  # PROBE generation 11: the dense step-reward statistic
            rb = motion.frame_bin[jnp.minimum(f, motion.num_frames - 1)]
            st["bin_r"] = _bin_ema_w(st["bin_r"], rb, out["r"] / MAX_STEP_REWARD, jnp.ones_like(dw), 0.9)
        stats = {"n_done": dw.sum(), "ep_len_sum": (T * dw).sum(), "ep_ret_norm_sum": (st["ep_ret"] / (T * MAX_STEP_REWARD) * dw).sum(),
                 "term_sum": term.astype(jnp.float32).sum()}  # fmt: skip
        new = self.reset_masked(motion, st, done, key)
        if self.owner is not None and self.owner.cfg.census:  # PROBE generation 9: per-bin counts of this control step
            z = jnp.zeros(motion.num_bins, jnp.float32)
            fb = motion.frame_bin[jnp.minimum(f, motion.num_frames - 1)]
            stats["cen_occ"] = z.at[fb].add(1.0)  # where the worlds stepped
            stats["cen_term"] = z.at[fb].add(term.astype(jnp.float32))  # where they fell
            stats["cen_tout"] = z.at[fb].add((done & ~term).astype(jnp.float32))  # where an episode ended without a fall
            stats["cen_rst"] = z.at[new["start_bin"]].add(dw)  # where the ended worlds start again
        return new, stats


def _bin_ema_w(stat, bins, x, wt, old: float):
    """Per-bin exponential average of x over the weighted samples that fall into each bin; bins without samples keep stat."""
    if os.environ.get("XMIMIC_TAIL_LEAN", "0") == "1":  # TRACK PHYSICS generation 12: one scatter for both sums
        both = jnp.zeros(stat.shape + (2,), stat.dtype).at[bins].add(jnp.stack((x * wt, wt), -1))
        sums, cnt = both[:, 0], both[:, 1]
    else:
        sums = jnp.zeros_like(stat).at[bins].add(x * wt)
        cnt = jnp.zeros_like(stat).at[bins].add(wt)
    return jnp.where(cnt > 0, old * stat + (1 - old) * sums / jnp.maximum(cnt, 1), stat)
