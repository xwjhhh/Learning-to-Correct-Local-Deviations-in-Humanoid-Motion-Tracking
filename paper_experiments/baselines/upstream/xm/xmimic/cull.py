"""Exact plane cull in the broad phase (``--phys_cull 1``).

MuJoCo Warp keeps a plane-versus-geom pair when the geom's BOUNDING SPHERE reaches the plane. For this robot that keeps
the mesh pairs of every link whose centre is near the floor, and each kept mesh pair walks the hull graph of its mesh in
the narrow phase. A kernel is not done before its slowest thread is done, so these walks set the time of the narrow phase.

This filter adds one test after the stock filter: the geom's own box (``geom_aabb``, the box around the geom in the geom
frame) must reach the plane. Every point of a geom lies inside its box, so a pair whose box is farther from the plane
than margin + gap cannot produce a contact: the stock narrow phase computes a distance of at least the box distance and
``write_contact`` drops it. The set of contacts is the same, only pairs without a contact leave the list. ``SLACK`` keeps
the test on the safe side of float rounding.

``install()`` replaces the filter factory of the MuJoCo Warp copy inside MJX, so it serves the MJX path and the thin call.
Call it before the first physics step of the process.
"""

from __future__ import annotations

import warp as wp
from mujoco.mjx.third_party.mujoco_warp._src import collision_driver as _cd
from mujoco.mjx.third_party.mujoco_warp._src import warp_util as _wu

SLACK = 1.0e-5
_STOCK: dict = {}


@wp.func
def _box_reaches_plane(xpos_p: wp.vec3, xmat_p: wp.mat33, xpos_g: wp.vec3, xmat_g: wp.mat33, center: wp.vec3, half: wp.vec3,
                       margin: float) -> bool:  # fmt: skip
    n = wp.vec3(xmat_p[0, 2], xmat_p[1, 2], xmat_p[2, 2])
    nl = wp.transpose(xmat_g) @ n
    dist_c = wp.dot(xpos_g + xmat_g @ center - xpos_p, n)
    reach = wp.abs(nl[0]) * half[0] + wp.abs(nl[1]) * half[1] + wp.abs(nl[2]) * half[2]
    return dist_c - reach <= margin + SLACK


def _tight_filter(opt_broadphase_filter: int, ngeom_aabb: int, ngeom_rbound: int, ngeom_margin: int, ngeom_gap: int,
                  npair_margin: int, npair_gap: int):  # fmt: skip
    stock = _STOCK["bf"](opt_broadphase_filter, ngeom_aabb, ngeom_rbound, ngeom_margin, ngeom_gap, npair_margin, npair_gap)

    @wp.func
    def func(geom_aabb: wp.array3d(dtype=wp.vec3), geom_rbound: wp.array2d(dtype=float), geom_margin: wp.array2d(dtype=float),
             geom_gap: wp.array2d(dtype=float), pair_margin: wp.array2d(dtype=float), pair_gap: wp.array2d(dtype=float),
             geom_xpos_in: wp.array2d(dtype=wp.vec3), geom_xmat_in: wp.array2d(dtype=wp.mat33), geom1: int, geom2: int,
             pairid: int, worldid: int) -> bool:  # fmt: skip
        if not wp.static(stock)(geom_aabb, geom_rbound, geom_margin, geom_gap, pair_margin, pair_gap, geom_xpos_in, geom_xmat_in,
                                geom1, geom2, pairid, worldid):  # fmt: skip
            return False
        rbound_id = worldid % ngeom_rbound if wp.static(ngeom_rbound > 1) else 0
        r1 = geom_rbound[rbound_id, geom1]
        r2 = geom_rbound[rbound_id, geom2]
        p1 = r1 == 0.0
        p2 = r2 == 0.0
        if (p1 and p2) or ((not p1) and (not p2)):
            return True  # no plane in the pair, or two planes: the stock answer stands
        margin = float(0.0)
        if pairid >= 0:
            pm_id = worldid % npair_margin if wp.static(npair_margin > 1) else 0
            pg_id = worldid % npair_gap if wp.static(npair_gap > 1) else 0
            margin = pair_margin[pm_id, pairid] + pair_gap[pg_id, pairid]
        else:
            m_id = worldid % ngeom_margin if wp.static(ngeom_margin > 1) else 0
            g_id = worldid % ngeom_gap if wp.static(ngeom_gap > 1) else 0
            margin = geom_margin[m_id, geom1] + geom_gap[g_id, geom1] + geom_margin[m_id, geom2] + geom_gap[g_id, geom2]
        aabb_id = worldid % ngeom_aabb if wp.static(ngeom_aabb > 1) else 0
        plane = int(geom1)
        other = int(geom2)
        if p2:
            plane = geom2
            other = geom1
        return _box_reaches_plane(geom_xpos_in[worldid, plane], geom_xmat_in[worldid, plane], geom_xpos_in[worldid, other],
                                  geom_xmat_in[worldid, other], geom_aabb[aabb_id, other, 0], geom_aabb[aabb_id, other, 1], margin)  # fmt: skip

    return func


def _drop_cached():
    names = (hash("_nxn_broadphase"), hash("_sap_broadphase"))
    for k in [k for k in _wu._KERNEL_CACHE if k[-1] in names]:
        del _wu._KERNEL_CACHE[k]


def install():
    """Tight plane filter for every broad phase kernel that is built from now on."""
    if "bf" not in _STOCK:
        _STOCK["bf"] = _cd._broadphase_filter
        _cd._broadphase_filter = _tight_filter
        _drop_cached()


def uninstall():
    if "bf" in _STOCK:
        _cd._broadphase_filter = _STOCK.pop("bf")
        _drop_cached()


# ------------------------------------------------------------------------------------------- hull walk with a start table
# The stock plane-versus-mesh test finds the deepest hull vertex by a walk over the hull graph that starts at vertex 0
# (about 700 to 5600 hull vertices per mesh of this robot). The walk is a chain of dependent memory reads in ONE thread, and
# the kernel waits for its slowest thread. With ``install_hull(m)`` every mesh gets a table of start vertices: the exact
# deepest vertex for each cell of a cube map of directions. The walk then starts next to its answer and runs the SAME steps
# to the same end: on a convex hull every walk ends at a vertex of largest support. Only an exact float tie between two
# vertices can end at the other one. The rest of the function is the stock text.
from typing import Tuple

import numpy as np
from mujoco.mjx.third_party.mujoco_warp._src import collision_primitive as _cp
from mujoco.mjx.third_party.mujoco_warp._src.collision_core import Geom
from mujoco.mjx.third_party.mujoco_warp._src.types import MJ_MAXVAL, mat43

HULL_R = 16  # cells per edge of a cube face
HULL_MAGIC = 1213419596  # first int of a start table: a model without tables keeps the stock start (vertex 0)
_hull4 = _cp._hull4


@wp.func
def plane_convex_start(plane_normal: wp.vec3, plane_pos: wp.vec3, convex: Geom, margin: float) -> Tuple[wp.vec4, mat43, wp.vec3]:
    contact_dist = wp.vec4(MJ_MAXVAL)
    contact_pos = mat43()
    local_normal = wp.transpose(convex.rot) @ plane_normal
    local_dir = -local_normal
    vertindex = int(-1)
    max_support = wp.float32(-MJ_MAXVAL)
    if convex.graphadr == -1 or convex.vertnum < 10:
        for i in range(convex.vertnum):
            support = wp.dot(local_dir, convex.vert[convex.vertadr + i])
            if support > max_support:
                max_support = support
                vertindex = i
    else:
        numvert = convex.graph[convex.graphadr]
        numface = convex.graph[convex.graphadr + 1]
        vert_edgeadr = convex.graphadr + 2
        vert_globalid = convex.graphadr + 2 + numvert
        edge_localid = convex.graphadr + 2 + 2 * numvert
        table = convex.graphadr + 2 + 3 * numvert + 6 * numface
        ax = wp.abs(local_dir[0])
        ay = wp.abs(local_dir[1])
        az = wp.abs(local_dir[2])
        face = int(0)
        u = float(0.0)
        v = float(0.0)
        if ax >= ay and ax >= az:
            face = wp.where(local_dir[0] > 0.0, 0, 1)
            u = local_dir[1] / ax
            v = local_dir[2] / ax
        elif ay >= az:
            face = wp.where(local_dir[1] > 0.0, 2, 3)
            u = local_dir[0] / ay
            v = local_dir[2] / ay
        else:
            face = wp.where(local_dir[2] > 0.0, 4, 5)
            u = local_dir[0] / az
            v = local_dir[1] / az
        iu = wp.clamp(int((0.5 * u + 0.5) * float(wp.static(HULL_R))), 0, wp.static(HULL_R - 1))
        iv = wp.clamp(int((0.5 * v + 0.5) * float(wp.static(HULL_R))), 0, wp.static(HULL_R - 1))
        prev = int(-1)
        imax = int(0)
        if convex.graph[table] == wp.static(HULL_MAGIC):
            imax = convex.graph[table + 1 + (face * wp.static(HULL_R) + iu) * wp.static(HULL_R) + iv]
        max_support = wp.dot(local_dir, convex.vert[convex.vertadr + convex.graph[vert_globalid + imax]])
        while imax != prev:
            prev = imax
            i = convex.graph[vert_edgeadr + imax]
            while convex.graph[edge_localid + i] >= 0:
                subidx = convex.graph[edge_localid + i]
                idx = convex.graph[vert_globalid + subidx]
                support = wp.dot(local_dir, convex.vert[convex.vertadr + idx])
                if support > max_support:
                    max_support = support
                    imax = int(subidx)
                i += int(1)
        vertindex = convex.graph[vert_globalid + imax]
    if vertindex < 0:
        return contact_dist, contact_pos, plane_normal
    v0 = convex.pos + convex.rot @ convex.vert[convex.vertadr + vertindex]
    dist0 = wp.dot(plane_normal, v0 - plane_pos)
    contact_dist[0] = dist0
    contact_pos[0] = v0 - 0.5 * dist0 * plane_normal
    if convex.mesh_polynum <= 0 or dist0 > margin:
        return contact_dist, contact_pos, plane_normal
    polymapadr = convex.mesh_polymapadr[convex.vertadr + vertindex]
    polymapnum = convex.mesh_polymapnum[convex.vertadr + vertindex]
    best_poly = int(-1)
    best_dot = wp.float32(1.0)
    for i in range(polymapnum):
        idx = convex.mesh_polymap[polymapadr + i]
        pn = convex.mesh_polynormal[convex.mesh_polyadr + idx]
        ndot = wp.dot(pn, local_normal)
        if ndot < best_dot:
            best_dot = ndot
            best_poly = idx
    if best_poly < 0:
        return contact_dist, contact_pos, plane_normal
    face_vertadr = convex.mesh_polyvertadr[convex.mesh_polyadr + best_poly]
    face_vertnum = convex.mesh_polyvertnum[convex.mesh_polyadr + best_poly]
    a = int(0)
    for i in range(face_vertnum):
        if convex.mesh_polyvert[face_vertadr + i] == vertindex:
            a = i
            break
    n, indices = _hull4(convex.vert, convex.vertadr, convex.mesh_polyvert, face_vertadr, face_vertnum, a)
    ncon = int(1)
    for i in range(1, n):
        v_idx = convex.mesh_polyvert[face_vertadr + indices[i]]
        pnt = convex.pos + convex.rot @ convex.vert[convex.vertadr + v_idx]
        if wp.dot(plane_normal, pnt - convex.pos) > 0.0:
            continue
        vdist = wp.dot(plane_normal, pnt - plane_pos)
        contact_dist[ncon] = vdist
        contact_pos[ncon] = pnt - 0.5 * vdist * plane_normal
        ncon += 1
    return contact_dist, contact_pos, plane_normal


def _cube_dirs(R: int) -> np.ndarray:
    """Cell centres of the cube map, in the order of the kernel's index (face, iu, iv)."""
    c = (np.arange(R) + 0.5) / R * 2.0 - 1.0
    u, v = np.meshgrid(c, c, indexing="ij")
    one = np.ones_like(u)
    faces = [np.stack([one, u, v], -1), np.stack([-one, u, v], -1), np.stack([u, one, v], -1), np.stack([u, -one, v], -1),
             np.stack([u, v, one], -1), np.stack([u, v, -one], -1)]  # fmt: skip
    return np.stack(faces, 0).reshape(-1, 3)


def install_hull(m) -> int:
    """Give every mesh of the Warp model ``m`` that has a hull graph a table of start vertices and switch the plane-versus-mesh
    test to the walk that reads it. Returns the count of meshes with a table. Call before the first physics step."""
    graph = m.mesh_graph.numpy()
    gadr = m.mesh_graphadr.numpy()
    vadr = m.mesh_vertadr.numpy()
    vert = m.mesh_vert.numpy()
    dirs = _cube_dirs(HULL_R)
    out, new_adr, n = [], gadr.copy(), 0
    pos = 0
    for i in np.argsort(gadr, kind="stable"):
        if gadr[i] < 0:
            continue
        nv, nf = int(graph[gadr[i]]), int(graph[gadr[i] + 1])
        size = 2 + 3 * nv + 6 * nf
        later = gadr[gadr > gadr[i]]
        end = int(later.min()) if later.size else int(graph.shape[0])
        if end - gadr[i] != size:
            raise ValueError(f"mesh {i}: hull graph block of {end - gadr[i]} ints, expected {size}")
        block = graph[gadr[i]:end]
        hull = vert[vadr[i] + block[2 + nv:2 + 2 * nv]]  # the hull vertices in the order of the graph's local index
        start = np.argmax(dirs @ hull.T, axis=1).astype(graph.dtype)
        new_adr[i] = pos
        out += [block, np.array([HULL_MAGIC], graph.dtype), start]
        pos += size + 1 + start.size
        n += 1
    if n:
        dev = m.mesh_graph.device
        out.append(np.zeros(1, graph.dtype))  # so that the marker read of a mesh without a table stays inside the array
        m.mesh_graph = wp.array(np.concatenate(out), dtype=int, device=dev)
        m.mesh_graphadr = wp.array(new_adr, dtype=int, device=dev)
        if "pc" not in _STOCK:
            _STOCK["pc"] = _cp.plane_convex
            _cp.plane_convex = plane_convex_start
            for k in [k for k in _wu._KERNEL_CACHE if k[-1] == hash("_primitive_narrowphase")]:
                del _wu._KERNEL_CACHE[k]
    return n
