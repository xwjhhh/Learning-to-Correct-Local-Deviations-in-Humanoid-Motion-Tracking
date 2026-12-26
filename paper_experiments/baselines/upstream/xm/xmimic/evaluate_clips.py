"""TRACK-PROBE generation 8: the checkpoint evaluator of xmimic/evaluate.py with a per-clip record.

The play is the one of xmimic/evaluate.py (same simulator, same resets, same policy call, same reward sum, same
termination). This module only CARRIES more: for every world the frame of its first termination, the two termination
errors at that step, and the largest termination margin while it was alive (height error / 0.25 m and tilt error /
0.8, the larger of the two) with its frame. Nothing of it feeds back into the play.

    python -m xmimic.evaluate_clips <run_dir> [--reps 4] [--it_min A] [--it_max B] [--write_std 1]

Writes <run_dir>/eval_clips_r<reps>.csv: one row per checkpoint and clip (normalized return mean and min over the
replicas, failed replicas, first and last fail frame inside the clip, cause counts, the reference root height and its
vertical speed at the fail frame, the largest margin of the replicas and its frame) and, with --write_std 1,
<run_dir>/eval_jax_r<reps>.csv in the format of xmimic/evaluate.py for the checkpoints of the window.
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
from .mdp import MAX_STEP_REWARD, MDP, TERM_HEIGHT, TERM_TILT
from .model import load_model
from .motion import GOAL_Q_OFFSET, load_motion
from .sim import Sim


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--reps", type=int, default=4, help="replicas of every clip")
    ap.add_argument("--every", type=int, default=1, help="evaluate every n-th checkpoint")
    ap.add_argument("--chunk", type=int, default=500, help="control steps per compiled program")
    ap.add_argument("--motion_dir", default=None, help="default: the run's own")
    ap.add_argument("--group", type=int, default=0, help="checkpoints per batch (0: all at once)")
    ap.add_argument("--it_min", type=int, default=0, help="only checkpoints from this iteration on")
    ap.add_argument("--it_max", type=int, default=0, help="only checkpoints up to this iteration (0: all)")
    ap.add_argument("--coarse", type=int, default=0, help="outside [fine_min, fine_max] keep only checkpoints at multiples of this (0: keep all)")
    ap.add_argument("--fine_min", type=int, default=0)
    ap.add_argument("--fine_max", type=int, default=0)
    ap.add_argument("--write_std", type=int, default=0, help="1: also write eval_jax_r<reps>.csv (the format of xmimic/evaluate.py)")
    args = ap.parse_args(argv)
    files = sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.npz")))[:: args.every]
    assert files, args.run_dir

    def keep(f):
        it = int(os.path.basename(f)[5:11])
        if it < args.it_min or (args.it_max > 0 and it > args.it_max):
            return False
        if args.coarse > 0 and not (args.fine_min <= it <= args.fine_max) and it % args.coarse != 0:
            return False
        return True

    files = [f for f in files if keep(f)]
    assert files, "no checkpoint in the window"
    cfg = json.loads(str(np.load(files[0])["meta"]))["args"]
    nets.configure(cfg)  # TRACK NN: the run's activations
    mj, meta = load_model()
    kin = Kinematics(meta)
    feet = [meta["tracked_bodies"].index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    motion = load_motion(args.motion_dir or cfg["motion_dir"], kin, feet)
    C = len(motion.names)
    K, Hh = cfg["goal_frames"], cfg["hist"]
    ref = (GOAL_Q_OFFSET, jnp.asarray(meta["default_joint_pos"], jnp.float32), jnp.asarray(meta["action_scale"], jnp.float32))
    groups = [files] if args.group <= 0 else [files[i : i + args.group] for i in range(0, len(files), args.group)]
    rows, crow = [], []
    t_all = time.time()
    clip_start_np = np.asarray(motion.clip_start)
    clip_len = np.asarray(motion.clip_end - motion.clip_start + 1)
    root_z = np.asarray(motion.root_p[:, 2])
    root_vz = np.asarray(motion.root_v[:, 2])
    for grp in groups:
        cks = [load_ckpt(f) for f in grp]
        M, R = len(cks), args.reps
        N = M * R * C  # world n: checkpoint n // (R*C), replica (n // C) % R, clip n % C
        params = jax.tree.map(lambda *x: jnp.stack(x), *[c[0] for c in cks])
        bufs = jax.tree.map(lambda *x: jnp.stack(x), *[c[1] for c in cks])
        sim = Sim(mj, meta, N, None, eval_mode=True)
        mdp = MDP(kin, meta["default_joint_pos"], feet, sim.layout.dim)
        sim.mdp = mdp
        clip_of = jnp.arange(N) % C
        model_b, st = sim.init(jax.random.PRNGKey(0), motion)
        st = sim.reset_masked(motion, st, jnp.ones(N, bool), jax.random.PRNGKey(1), frames=motion.clip_start[clip_of])
        clip_end = motion.clip_end[clip_of]
        o = sim.observe(motion, st)
        carry = {"st": st, "hist": jnp.broadcast_to(o[:, None], (N, Hh, o.shape[-1])), "ret": jnp.zeros(N), "first": jnp.ones((), bool),
                 "fail_f": jnp.full(N, -1, jnp.int32), "fail_ez": jnp.zeros(N), "fail_et": jnp.zeros(N),
                 "mm": jnp.zeros(N), "mm_f": jnp.zeros(N, jnp.int32)}  # fmt: skip

        def act(p, b, h, g):
            return nets.pi_apply(p, b, h, g, ref)

        @jax.jit
        def run(carry, model_b, motion):
            def step(cr, _):
                st = cr["st"]
                o = sim.observe(motion, st)
                h = jnp.where(cr["first"], cr["hist"], jnp.concatenate((cr["hist"][:, 1:], o[:, None]), 1))
                g = motion.goal(st["f"], K)
                a = jax.vmap(act)(params, bufs, h.reshape(M, R * C, *h.shape[1:]), g.reshape(M, R * C, -1)).reshape(N, -1)
                alive = ~st["done_eval"]
                f1 = st["f"] + 1
                st, out = sim.step_core(model_b, motion, st, a)
                # the record (reads only, nothing below changes st, the return or the policy inputs)
                S1 = sim.state(st["data"])
                e_z = jnp.abs(motion.root_p[f1][..., 2] - S1[0][..., 2])
                e_t = jnp.abs(motion.root_R[f1][..., 2, 2] - S1[1][..., 2, 2])
                new_fail = out["term"] & alive & (cr["fail_f"] < 0)
                marg = jnp.maximum(e_z / TERM_HEIGHT, e_t / TERM_TILT)
                up = alive & ~out["term"] & (marg > cr["mm"])
                st = {**st, "f": jnp.minimum(st["f"], clip_end - 1)}
                return {"st": st, "hist": h, "ret": cr["ret"] + jnp.where(alive, out["r"], 0.0), "first": jnp.zeros((), bool),
                        "fail_f": jnp.where(new_fail, f1, cr["fail_f"]), "fail_ez": jnp.where(new_fail, e_z, cr["fail_ez"]),
                        "fail_et": jnp.where(new_fail, e_t, cr["fail_et"]),
                        "mm": jnp.where(up, marg, cr["mm"]), "mm_f": jnp.where(up, f1, cr["mm_f"])}, None  # fmt: skip

            carry, _ = jax.lax.scan(step, carry, None, length=args.chunk)
            return carry, carry["st"]["done_eval"].all()

        t0 = time.time()
        n_steps = 0
        while True:
            carry, all_done = run(carry, model_b, motion)
            n_steps += args.chunk
            if bool(all_done):
                break
        sh = (M, R, C)
        ret = np.asarray(carry["ret"]).reshape(sh)
        failed = np.asarray(carry["st"]["failed_eval"]).reshape(sh)
        fail_f = np.asarray(carry["fail_f"]).reshape(sh)
        fail_ez, fail_et = np.asarray(carry["fail_ez"]).reshape(sh), np.asarray(carry["fail_et"]).reshape(sh)
        mm, mm_f = np.asarray(carry["mm"]).reshape(sh), np.asarray(carry["mm_f"]).reshape(sh)
        norm = ret / ((clip_len - 1) * MAX_STEP_REWARD)
        for m, (f, (_, _, mt)) in enumerate(zip(grp, cks)):
            rows.append({"iteration": mt["iteration"], "train_wall_h": mt["wall_time"] / 3600, "norm_return": float(norm[m].mean()),
                         "norm_return_framew": float(ret[m].sum(-1).mean() / ((clip_len - 1).sum() * MAX_STEP_REWARD)),
                         "n_failed": float(failed[m].sum(-1).mean()),
                         "failed": "|".join(motion.names[i] for i in np.nonzero(failed[m].any(0))[0])})  # fmt: skip
            r = rows[-1]
            print(f"[eval] it {r['iteration']} ({r['train_wall_h'] * 60:.2f} min): return {r['norm_return']:.4f}, failed {r['n_failed']:.2f}/{C}", flush=True)
            for c in range(C):
                fl = failed[m, :, c]
                ff = fail_f[m, fl, c]
                k = int(np.argmax(mm[m, :, c]))
                if fl.any():
                    f_first = int(ff.min())
                    cz = int((fail_ez[m, fl, c] > TERM_HEIGHT).sum())
                    ct = int((fail_et[m, fl, c] > TERM_TILT).sum())
                    extra = (f"{f_first - clip_start_np[c]},{int(ff.max()) - clip_start_np[c]},{cz},{ct},"
                             f"{root_z[min(f_first, len(root_z) - 1)]:.3f},{root_vz[min(f_first, len(root_vz) - 1)]:.3f}")
                else:
                    extra = "-1,-1,0,0,0,0"
                crow.append(f"{mt['iteration']},{mt['wall_time']:.3f},{motion.names[c]},{clip_len[c]},{norm[m, :, c].mean():.5f},"
                            f"{norm[m, :, c].min():.5f},{int(fl.sum())},{extra},{mm[m, k, c]:.4f},{int(mm_f[m, k, c]) - clip_start_np[c]}")
        print(f"group of {M} checkpoints x {R} reps x {C} clips = {N} worlds: {n_steps} steps in {time.time() - t0:.0f} s", flush=True)
    with open(os.path.join(args.run_dir, f"eval_clips_r{args.reps}.csv"), "w") as fh:
        fh.write("iteration,wall_s,clip,clip_len,ret_mean,ret_min,fail_reps,fail_first,fail_last,cause_height,cause_tilt,ref_z,ref_vz,margin_max,margin_frame\n")
        fh.write("\n".join(sorted(crow, key=lambda s: int(s.split(",")[0]))) + "\n")
    rows.sort(key=lambda r: r["iteration"])
    if args.write_std:
        out = os.path.join(args.run_dir, f"eval_jax_r{args.reps}.csv")
        with open(out, "w") as fh:
            fh.write("iteration,train_wall_h,norm_return,norm_return_framew,n_failed,failed\n")
            for r in rows:
                fh.write(f"{r['iteration']},{r['train_wall_h']:.6f},{r['norm_return']:.6f},{r['norm_return_framew']:.6f},{r['n_failed']},{r['failed']}\n")
    ok = [r["norm_return"] >= 0.82 for r in rows]
    strict = [r["norm_return"] >= 0.82 and r["n_failed"] == 0 for r in rows]
    first = next((r for r, o in zip(rows, ok) if o), None)
    held = next((rows[i] for i in range(len(rows) - 2) if all(strict[i : i + 3])), None)
    fmt = lambda r: "--" if r is None else f"{r['train_wall_h'] * 60:.2f} min (it {r['iteration']})"  # noqa: E731
    print(f"first >= 0.82: {fmt(first)} | >= 0.82 and 0 failed, held x3 ON THE GRID OF THIS WINDOW: {fmt(held)} | total eval {time.time() - t_all:.0f} s, "
          f"{len(rows)} checkpoints -> eval_clips_r{args.reps}.csv")


if __name__ == "__main__":
    main()
