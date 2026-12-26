"""Faster NablaEngine physics for the training simulator (TRACK-PHYSICS generation 10). The physics stays NablaEngine's.

``--nabla_hull 1``: start tables for the plane-versus-mesh hull walk. READ in NablaEngine 1.0.5's generated forward unit
(CV_PLANE = plane_mesh_mj -> msh_plane -> msh_plane_t<RF>, MuJoCo Warp 3.17's plane_convex): a plane pair has no bound test,
so each of the 24 mesh-versus-floor pairs of every world walks its hull graph from local vertex 0 in every substep (the
hulls have hundreds to thousands of vertices, a chain of dependent memory reads in one thread). With the tables every
collision mesh gets a cube map (32 x 32 cells per face) of start vertices: the exact deepest hull vertex for the direction
of each cell centre. The walk starts there and runs the SAME steps to the same end: on a convex hull every walk ends at a
vertex of largest support. Only where two vertices tie (or the hull graph has a second local end) the walk can end at the
other vertex. MEASURED on one L40S, 4096 worlds, 10 control steps from reset-like states: the end state is bitwise the
stock build's in 4094 of 4096 worlds, 1.83 -> 1.44 ms per control step (16 x 16 cells).

``--nabla_defer 0``: build the forward with -DCV_DEFER=0 (NablaEngine's own switch, bitwise the same results): the mesh
pairs are computed inside k_pre, two kernel launches per substep instead of four. It pays only with the start tables
(1.44 -> 1.33 ms, 1.31 ms with 32 x 32 cells, without the tables 1.83 -> 1.79 ms and slower on fallen robots).

``--nabla_defs A=1,B=2``: more -D options for the forward unit (NablaEngine's compile switches, docs/configuration.md).
MEASURED on one H200 with both switches above: SPLIT_POST_MINB=16 (k_post fitted to 16 worlds per SM) 1.82 -> 1.72 ms at 4096
worlds, bitwise the same end states. On L40S it gives nothing (1.345 against 1.334).

The module edits the generated CUDA text through nablaengine.jax_ffi.library_sources before the library is built. The
library's cache key covers the text and the options, so each switch set is its own cached library (one build of about a
minute). An anchor that is not found raises: a newer NablaEngine needs a look at this file.
"""
import os

import numpy as np

_CFG = {"hull": int(os.environ.get("XMIMIC_NABLA_HULL", "0")), "defer": int(os.environ.get("XMIMIC_NABLA_DEFER", "1")),
        "defs": os.environ.get("XMIMIC_NABLA_DEFS", "")}

R = int(os.environ.get("XMIMIC_NABLA_HULL_R", "32"))  # cells per edge of a cube face
ANCHOR_DECL = "DKC int c_mgraph["
# the forward's own plane-versus-mesh function (model_hooks.plane_mesh_hooks: msh_plane_t over RF, MuJoCo Warp 3.17's plane_convex)
WALK2_OLD = "    int prev = -1, imax = 0;\n    msh_vert<T>(va + gr[vert_globalid], v);\n    maxs = msh_dot(ld, v);\n"
WALK2_NEW = ("    int prev = -1, imax = xs_start(mi, xs_val(ld[0]), xs_val(ld[1]), xs_val(ld[2]));  // TRACK-PHYSICS: start table\n"
             "    msh_vert<T>(va + gr[vert_globalid + imax], v);\n    maxs = msh_dot(ld, v);\n")


def cube_dirs(r):
    """Cell centres of the cube map, in the order of the device index (face, iu, iv)."""
    c = (np.arange(r) + 0.5) / r * 2.0 - 1.0
    u, v = np.meshgrid(c, c, indexing="ij")
    one = np.ones_like(u)
    faces = [np.stack([one, u, v], -1), np.stack([-one, u, v], -1), np.stack([u, one, v], -1), np.stack([u, -one, v], -1),
             np.stack([u, v, one], -1), np.stack([u, v, -one], -1)]
    return np.stack(faces, 0).reshape(-1, 3)


def tables(model):
    from nablaengine.forest_engine import step
    from nablaengine.g1_engine.mesh_tables import mesh_tables

    mt = mesh_tables(model, step.collision_geoms(model))
    if mt is None:
        return None
    t = mt["arrays"]
    graph, vert = np.asarray(t["c_mgraph"], np.int64), np.asarray(t["c_mvert"], np.float64).reshape(-1, 3)
    dirs = cube_dirs(R)
    out, stats = [], []
    for i, ga in enumerate(t["c_mgadr"]):
        if ga < 0:
            out.append(np.zeros(len(dirs), np.int64))
            stats.append((i, int(t["c_mvnum"][i]), 0))
            continue
        nv = int(graph[ga])
        gid = graph[ga + 2 + nv: ga + 2 + 2 * nv]  # the hull vertices in the order of the graph's local index
        hull = vert[int(t["c_mvadr"][i]) + gid]
        out.append(np.argmax(dirs @ hull.T, axis=1))
        stats.append((i, int(t["c_mvnum"][i]), nv))
    return np.concatenate(out), len(t["c_mgadr"]), stats


def device_text(tab, nm):
    cells = 6 * R * R
    typ = "short" if tab.max() < 32768 else "int"
    rows = ",\n".join(",".join(str(int(x)) for x in tab[k:k + 64]) for k in range(0, len(tab), 64))
    return f"""
// TRACK-PHYSICS start tables of the plane-versus-mesh hull walk (xmimic/nabla_fast.py): per mesh a cube map of {R} x {R} cells per face,
// each cell the graph-local index of the deepest hull vertex for the direction of its centre
__device__ const {typ} xs_tab[{nm * cells}] = {{
{rows}
}};
__device__ __forceinline__ float xs_val(float x) {{ return x; }}
template <class T> __device__ __forceinline__ float xs_val(const T& x) {{ return x.v; }}
__device__ __forceinline__ int xs_start(int mesh, float dx, float dy, float dz) {{  // (dx, dy, dz): the search direction
  const float ax = fabsf(dx), ay = fabsf(dy), az = fabsf(dz);
  float u, v;
  int face;
  if (ax >= ay && ax >= az) {{ face = dx > 0.f ? 0 : 1; u = dy / ax; v = dz / ax; }}
  else if (ay >= az) {{ face = dy > 0.f ? 2 : 3; u = dx / ay; v = dz / ay; }}
  else {{ face = dz > 0.f ? 4 : 5; u = dx / az; v = dy / az; }}
  int iu = (int)((0.5f * u + 0.5f) * {R}.f), iv = (int)((0.5f * v + 0.5f) * {R}.f);
  iu = iu < 0 ? 0 : (iu > {R - 1} ? {R - 1} : iu);
  iv = iv < 0 ? 0 : (iv > {R - 1} ? {R - 1} : iv);
  return (int)xs_tab[mesh * {cells} + (face * {R} + iu) * {R} + iv];
}}
"""


def patch_hull(units, model):
    """Insert the tables and the start lookup into every generated unit that holds the forward's plane-versus-mesh walk."""
    r = tables(model)
    if r is None:
        return 0
    tab, nm, _ = r
    text = device_text(tab, nm)
    n = 0
    for u in sorted(units):
        s = units[u]
        if ANCHOR_DECL not in s or WALK2_OLD not in s:
            continue
        e = s.index("\n", s.index(ANCHOR_DECL)) + 1
        s = s[:e] + text + s[e:]
        n += s.count(WALK2_OLD)
        units[u] = s.replace(WALK2_OLD, WALK2_NEW)
    if not n:
        raise RuntimeError("nabla_fast: the hull walk of msh_plane_t was not found in the generated units (NablaEngine changed)")
    return n


def configure(cfg):
    """Take --nabla_hull and --nabla_defer from the run's configuration (call before the first Sim is built)."""
    _CFG["hull"], _CFG["defer"], _CFG["defs"] = int(cfg.nabla_hull), int(cfg.nabla_defer), str(cfg.nabla_defs)


def install():
    """Hook nablaengine.jax_ffi.library_sources (once per process, before jax_ffi.init builds or loads the library)."""
    from nablaengine import jax_ffi

    if not _CFG["hull"] and _CFG["defer"] and not _CFG["defs"]:
        return False
    if getattr(jax_ffi, "_xmimic_fast", None) is not None:
        assert jax_ffi._xmimic_fast == dict(_CFG), "nabla_fast: one switch set per process (one NablaEngine library per process)"
        return True
    stock = jax_ffi.library_sources
    cfg = dict(_CFG)

    def library_sources(m, *args, **kw):
        units, consts, defines = stock(m, *args, **kw)
        extra = ([] if cfg["defer"] else ["-DCV_DEFER=0"]) + ["-D" + d for d in cfg["defs"].split(",") if d]
        for u in [u for u in units if "k_post<<<" in units[u]]:
            defines[u] = list(defines.get(u, [])) + extra
        walks = patch_hull(units, m) if cfg["hull"] else 0
        print(f"nabla_fast: start tables in {walks} hull walks, deferred mesh pairs {'on' if cfg['defer'] else 'off'}", flush=True)
        return units, consts, defines

    jax_ffi.library_sources = library_sources
    jax_ffi._xmimic_fast = cfg
    return True
