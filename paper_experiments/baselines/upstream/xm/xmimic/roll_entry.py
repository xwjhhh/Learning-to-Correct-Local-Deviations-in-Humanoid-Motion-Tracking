"""TRACK-XSLAYOUT generation 12: where does a late failure of one clip come from (a diagnostic, no training).

The play is the one of xmimic/evaluate_clips.py (evaluation mode, same policy call, same termination) for ONE clip.
New: the worlds start at several frames of the clip (0 = the evaluator's play, later frames = the reference pose at
that frame, as a probe or a training reset without noise would start), and the state error against the reference is
recorded at given frames (root rotation angle, root xy distance, root height error, tilt error R22, joint rms error).

    python -m xmimic.roll_entry <run_dir> --its 1600,1700 --clip jumps1_subject2 --starts 0,11000,11500 \
        --probes 11440,11880 --reps 16 --out <file.csv>

World n: checkpoint n // (S*R), start (n // R) % S, replica n % R. Replicas of a start > 0 get one tiny action offset at
their first step (--jit, so that they are not bit-equal). Replicas of start 0 get none (the evaluator's play).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import nets
from .evaluate import load_ckpt
from .kin import Kinematics
from .mdp import MDP, TERM_HEIGHT, TERM_TILT
from .model import load_model
from .motion import GOAL_Q_OFFSET, load_motion
from .sim import Sim

NAMES = ("rot", "xy", "z", "tilt", "q")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--its", required=True, help="checkpoint iterations, comma separated")
    ap.add_argument("--clip", default="jumps1_subject2")
    ap.add_argument("--starts", default="0", help="start frames inside the clip, comma separated")
    ap.add_argument("--probes", default="", help="frames inside the clip where the state error is recorded")
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--jit", type=float, default=0.02, help="action offset of the first step for starts > 0")
    ap.add_argument("--motion_dir", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    its = [int(x) for x in args.its.split(",") if x]
    files = [os.path.join(args.run_dir, "ckpt_%06d.npz" % it) for it in its]
    files = [f for f in files if os.path.exists(f)]
    if not files:
        files = [f for f in sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.npz"))) if int(os.path.basename(f)[5:11]) in its]
    assert files, "no checkpoint of the list in " + args.run_dir
    cfg = json.loads(str(np.load(files[0])["meta"]))["args"]
    nets.configure(cfg)
    mj, meta = load_model()
    kin = Kinematics(meta)
    feet = [meta["tracked_bodies"].index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    motion = load_motion(args.motion_dir or cfg["motion_dir"], kin, feet)
    c = list(motion.names).index(args.clip)
    c0, c1 = int(motion.clip_start[c]), int(motion.clip_end[c])
    starts = [int(x) for x in args.starts.split(",") if x != ""]
    probes = [int(x) for x in args.probes.split(",") if x != ""] or [0]
    assert max(starts) < c1 - c0 and max(probes) <= c1 - c0, (c1 - c0, starts, probes)
    K, Hh = cfg["goal_frames"], cfg["hist"]
    ref = (GOAL_Q_OFFSET, jnp.asarray(meta["default_joint_pos"], jnp.float32), jnp.asarray(meta["action_scale"], jnp.float32))
    cks = [load_ckpt(f) for f in files]
    M, S, R, P = len(cks), len(starts), args.reps, len(probes)
    N = M * S * R
    params = jax.tree.map(lambda *x: jnp.stack(x), *[k[0] for k in cks])
    bufs = jax.tree.map(lambda *x: jnp.stack(x), *[k[1] for k in cks])
    sim = Sim(mj, meta, N, None, eval_mode=True)
    mdp = MDP(kin, meta["default_joint_pos"], feet, sim.layout.dim)
    sim.mdp = mdp
    start_of = np.tile(np.repeat(np.asarray(starts, np.int32), R), M)
    frames0 = jnp.asarray(c0 + start_of)
    probe_abs = jnp.asarray(c0 + np.asarray(probes, np.int32))
    model_b, st = sim.init(jax.random.PRNGKey(0), motion)
    st = sim.reset_masked(motion, st, jnp.ones(N, bool), jax.random.PRNGKey(1), frames=frames0)
    o = sim.observe(motion, st)
    J = len(meta["joint_names"])
    jit_a = args.jit * jax.random.normal(jax.random.PRNGKey(7), (N, J)) * jnp.asarray(start_of > 0, jnp.float32)[:, None]
    carry = {"st": st, "hist": jnp.broadcast_to(o[:, None], (N, Hh, o.shape[-1])), "first": jnp.ones((), bool),
             "fail_f": jnp.full(N, -1, jnp.int32), "fail_ez": jnp.zeros(N), "fail_et": jnp.zeros(N),
             "rec": jnp.full((P, N, 5), -1.0), "mm": jnp.zeros(N), "mm_f": jnp.zeros(N, jnp.int32)}  # fmt: skip

    def act(p, b, h, g):
        return nets.pi_apply(p, b, h, g, ref)

    def geo(Ra, Rb):
        return jnp.arccos(jnp.clip((jnp.einsum("nij,nij->n", Ra, Rb) - 1.0) / 2.0, -1.0, 1.0))

    @jax.jit
    def run(carry, model_b, motion):
        def step(cr, _):
            st = cr["st"]
            o = sim.observe(motion, st)
            h = jnp.where(cr["first"], cr["hist"], jnp.concatenate((cr["hist"][:, 1:], o[:, None]), 1))
            g = motion.goal(st["f"], K)
            a = jax.vmap(act)(params, bufs, h.reshape(M, S * R, *h.shape[1:]), g.reshape(M, S * R, -1)).reshape(N, -1)
            a = a + jnp.where(cr["first"], jit_a, 0.0)
            alive = ~st["done_eval"]
            f1 = st["f"] + 1
            st, out = sim.step_core(model_b, motion, st, a)
            S1 = sim.state(st["data"])
            pr, Rr, _, _, qr, _ = motion.ref_state(jnp.minimum(f1, c1))
            e_z = jnp.abs(pr[..., 2] - S1[0][..., 2])
            e_t = jnp.abs(Rr[..., 2, 2] - S1[1][..., 2, 2])
            vals = jnp.stack((geo(Rr, S1[1]), jnp.linalg.norm(pr[..., :2] - S1[0][..., :2], axis=-1), e_z, e_t,
                              jnp.sqrt(((qr - S1[4]) ** 2).mean(-1))), -1)  # fmt: skip
            hit = (f1[None, :] == probe_abs[:, None]) & (alive & ~out["term"])[None, :]
            new_fail = out["term"] & alive & (cr["fail_f"] < 0)
            marg = jnp.maximum(e_z / TERM_HEIGHT, e_t / TERM_TILT)
            up = alive & ~out["term"] & (marg > cr["mm"])
            st = {**st, "f": jnp.minimum(st["f"], c1 - 1)}
            return {"st": st, "hist": h, "first": jnp.zeros((), bool),
                    "fail_f": jnp.where(new_fail, f1, cr["fail_f"]), "fail_ez": jnp.where(new_fail, e_z, cr["fail_ez"]),
                    "fail_et": jnp.where(new_fail, e_t, cr["fail_et"]), "rec": jnp.where(hit[..., None], vals[None], cr["rec"]),
                    "mm": jnp.where(up, marg, cr["mm"]), "mm_f": jnp.where(up, f1, cr["mm_f"])}, None  # fmt: skip

        carry, _ = jax.lax.scan(step, carry, None, length=args.chunk)
        return carry, carry["st"]["done_eval"].all()

    t0 = time.time()
    n_steps = 0
    while True:
        carry, all_done = run(carry, model_b, motion)
        n_steps += args.chunk
        if bool(all_done) or n_steps > c1 - c0 + args.chunk:
            break
    failed = np.asarray(carry["st"]["failed_eval"]).reshape(M, S, R)
    fail_f = np.asarray(carry["fail_f"]).reshape(M, S, R) - c0
    fez, fet = np.asarray(carry["fail_ez"]).reshape(M, S, R), np.asarray(carry["fail_et"]).reshape(M, S, R)
    rec = np.asarray(carry["rec"]).reshape(P, M, S, R, 5)
    mm, mm_f = np.asarray(carry["mm"]).reshape(M, S, R), np.asarray(carry["mm_f"]).reshape(M, S, R) - c0
    its_m = [k[2]["iteration"] for k in cks]
    with open(args.out, "w") as fh:
        fh.write("iteration,start,rep,failed,fail_frame,fail_ez,fail_et,margin_max,margin_frame," +
                 ",".join("p%d_%s" % (p, n) for p in probes for n in NAMES) + "\n")
        for m in range(M):
            for s in range(S):
                for r in range(R):
                    fh.write("%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%d," % (its_m[m], starts[s], r, int(failed[m, s, r]),
                             fail_f[m, s, r] if failed[m, s, r] else -1, fez[m, s, r], fet[m, s, r], mm[m, s, r], mm_f[m, s, r]) +
                             ",".join("%.4f" % rec[p, m, s, r, k] for p in range(P) for k in range(5)) + "\n")
    print("RENT %s clip %s frames %d: %d worlds, %d steps in %.0f s" % (os.path.basename(args.run_dir.rstrip("/")), args.clip, c1 - c0 + 1, N, n_steps, time.time() - t0), flush=True)
    for m in range(M):
        print("RENT it %d failed of %d by start: " % (its_m[m], R) + "  ".join("%d:%d" % (starts[s], int(failed[m, s].sum())) for s in range(S)), flush=True)
    s0 = starts.index(0) if 0 in starts else None
    if s0 is not None:
        fl = failed[:, s0, :]
        for p in range(P):
            v = rec[p, :, s0, :, :]
            okm = v[..., 0] >= 0
            for nm, sel in (("failed", fl & okm), ("passed", ~fl & okm)):
                if sel.any():
                    print("RENT start 0 probe %d %s n=%d: " % (probes[p], nm, int(sel.sum())) +
                          "  ".join("%s mean %.3f max %.3f" % (NAMES[k], v[..., k][sel].mean(), v[..., k][sel].max()) for k in range(5)), flush=True)


if __name__ == "__main__":
    main()
