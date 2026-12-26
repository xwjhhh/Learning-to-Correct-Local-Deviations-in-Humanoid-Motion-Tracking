"""Score complete G1 rollouts with the HumanTracker whole_body rule on LAFAN1.

PYTHONPATH=src python strict.py --run_dir logs/<run> [--iteration 2000]
No HumanTracker test clips are used. The upstream geometry functions are
imported to check the batched implementation on each rollout.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os
import sys
import time

import mujoco
import numpy as np
import torch

import blinkmimic.networks as networks
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, flatten_state, unflatten_state
from blinkmimic.motion import MotionLib
from blinkmimic.robot import get_robot

UPSTREAM = Path(os.environ.get("HUMANTRACKER_UPSTREAM", Path(__file__).resolve().parents[2] / "evaluation" / "humantracker_upstream"))
sys.path.insert(0, str(UPSTREAM))
from humantracker.eval.core import termination_metrics as ht


def simulate(env, motion, pi, k, hist, refs, graph):
    """Run all frames, even after BlinkMimic termination, with no resets."""
    dev = motion.device
    n = env.N
    steps = int(motion.clip_len.max())
    cap = motion.clip_end[refs] - 1
    env.done_eval.zero_()
    env.failed_eval.zero_()
    env.reset(torch.arange(n, device=dev), motion.clip_start[refs].clone())
    history = env.observe().unsqueeze(1).repeat(1, hist, 1)
    env._obs = None
    pos, ep, prev = env.f, env.ep_step, env.a_prev
    initial = flatten_state(env.state())
    states = initial.new_empty((steps, *initial.shape))
    states[0].copy_(initial)
    t = torch.ones(1, device=dev, dtype=torch.long)

    def step():
        h = torch.cat((history[:, 1:], env.observe().unsqueeze(1)), 1)
        a = pi(h, motion.goal(env.f, k))
        out = env.step(a)
        states.index_copy_(0, t, out["s1"].unsqueeze(0))
        t.add_(1)
        history.copy_(h)
        pos.copy_(torch.minimum(env.f, cap))
        ep.copy_(env.ep_step)
        prev.copy_(env.a_prev)
        env.f, env.ep_step, env.a_prev = pos, ep, prev

    # Same capture integration as train.py:eprobe_graph_setup. The three
    # warm-up transitions belong to the trajectory. Capture executes no step.
    if graph and steps > 4:
        import warp as wp
        from mjlab.sim.sim_data import TorchArray
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        captured = torch.cuda.CUDAGraph()
        old_setitem, old_graph = TorchArray.__setitem__, env.sim.use_cuda_graph
        env.sim.use_cuda_graph = False
        TorchArray.__setitem__ = lambda self, i, v: self._tensor.__setitem__(i, v)
        try:
            with torch.cuda.graph(captured, stream=torch.cuda.Stream(), capture_error_mode="thread_local"):
                stream = wp.stream_from_torch(torch.cuda.current_stream())
                with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                    wp.capture_begin(stream=stream, external=True)
                    try:
                        step()
                    finally:
                        wp_graph = wp.capture_end(stream=stream)  # keep Warp kernels alive
        finally:
            TorchArray.__setitem__, env.sim.use_cuda_graph = old_setitem, old_graph
        for _ in range(steps - 4):
            captured.replay()
    else:
        for _ in range(steps - 1):
            step()
    torch.cuda.synchronize()
    assert int(t.item()) == steps
    return states


def navigation(p, R):
    """KPT-to-gravity-aligned pose from world poses, origin (pelvis.x,y,0)."""
    x, y = R[:, 0, 0, 0], R[:, 0, 1, 0]
    norm = torch.hypot(x, y)
    c = torch.where(norm < 1e-9, 1.0, x / norm)
    s = torch.where(norm < 1e-9, 0.0, y / norm)
    z, one = torch.zeros_like(c), torch.ones_like(c)
    inv = torch.stack((c, s, z, -s, c, z, z, z, one), -1).reshape(-1, 1, 3, 3)
    origin = torch.stack((p[:, 0, 0], p[:, 0, 1], z), -1)
    return (inv @ (p - origin[:, None]).unsqueeze(-1)).squeeze(-1), inv @ R


def errors(motion, kin, samples, frames):
    # inv(actual_to_navigation) @ reference_to_navigation
    position, rotation = kin.forward(*unflatten_state(samples.double()))[:2]
    p, R = navigation(position, rotation)
    pr, Rr = navigation(motion.body_p[frames].double(), motion.body_R[frames].double())
    Rt = R.transpose(-1, -2)
    return (Rt @ (pr - p).unsqueeze(-1)).squeeze(-1), Rt @ Rr


def score(states, refs, motion, kin, model):
    """Batch the geometry. Audit representative and borderline frames in upstream code."""
    for name in ("axes", "off_p", "off_R"):
        setattr(kin, name, getattr(kin, name).double())
    lengths = motion.clip_len[refs]
    starts = motion.clip_start[refs]
    p0, R0 = errors(motion, kin, states[0], starts)
    inv_R0 = torch.linalg.inv(R0)
    inv_p0 = -(inv_R0 @ p0.unsqueeze(-1))
    t, world = torch.where(torch.arange(len(states), device=refs.device)[:, None] < lengths)
    margin = torch.full(states.shape[:2], -torch.inf, device=refs.device, dtype=torch.float64)
    indices = ht.WHOLE_BODY_HEIGHT_INDICES.tolist()
    for i in range(0, len(t), 65536):
        ts, ws = t[i:i+65536], world[i:i+65536]
        batch = states[ts, ws]
        p, R = errors(motion, kin, batch, starts[ws] + ts)
        # For homogeneous matrices E @ inv(E0) the translation is
        # E.p + E.R @ inv(E0).p. Height here is in the local keypoint frame.
        dz = (p[:, :, 2] + (R[:, :, 2:3] @ inv_p0[ws]).flatten(1))[:, indices]
        pelvis = R[:, 0] @ inv_R0[ws, 0]
        angle = torch.acos(((pelvis.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))
        m = torch.maximum(dz.abs().amax(-1) - 0.25, angle - 1)
        margin[ts, ws] = torch.where(torch.isfinite(batch).all(1) & torch.isfinite(m), m, torch.inf)
    m = margin.cpu().numpy()
    valid_frames = lengths.cpu().tolist()
    # Numerical guard. At each critical point compare a double-precision
    # MuJoCo FK and the unmodified upstream alignment and termination functions.
    audit = set()
    tolerance = 2e-5
    for j, length in enumerate(valid_frames):
        v = m[:length, j]
        failed = np.flatnonzero(v > 0)
        audit.update((j, int(k)) for k in (0, length - 1, np.argmin(abs(v))))
        if len(failed):
            audit.add((j, int(failed[0])))
        audit.update((j, int(k)) for k in np.flatnonzero(abs(v) <= tolerance))
    idx = sorted(audit)
    w, f = torch.tensor(idx, device=refs.device).T
    rp, rR = navigation(motion.body_p[starts[w] + f].double(), motion.body_R[starts[w] + f].double())
    ref = np.broadcast_to(np.eye(4), (len(idx), len(ht.KPT_NAMES), 4, 4)).copy()
    ref[:, :, :3, :3] = rR.cpu().numpy()
    ref[:, :, :3, 3] = rp.cpu().numpy()
    data = mujoco.MjData(model)
    checked, overrides = 0, 0
    aligned = {}
    failed = m > 0
    for (j, k), sample, target in zip(idx, states[f, w].double().cpu().numpy(), ref):
        if not np.isfinite(sample).all():
            continue
        data.qpos[:] = np.r_[sample[:7], sample[13:42]]
        data.qvel[:] = np.r_[sample[7:13], sample[42:]]  # angular velocity used only for finiteness
        mujoco.mj_kinematics(model, data)
        state = {name: getattr(data, name) for name in ("qpos", "qvel", "xpos", "xmat")}
        error = ht._error_poses(state, target, model)
        if k == 0:
            aligned[j] = np.linalg.inv(error)
        if j not in aligned:
            continue
        actual = ht._whole_body_terminated(error @ aligned[j], state)
        checked += 1
        if actual != failed[k, j]:
            if abs(m[k, j]) > tolerance:
                raise RuntimeError(f"whole_body mismatch at world {j} frame {k}, margin {m[k,j]}")
            failed[k, j] = actual
            overrides += 1
    series = []
    for j, length in enumerate(valid_frames):
        bad = np.flatnonzero(failed[:length, j])
        first = int(bad[0]) + 1 if len(bad) else None
        series.append(dict(success=first is None, completion=(first or length) / length,
                           first_failure_frame_1based=first, nonfinite=bool(np.isposinf(m[:length, j]).any())))
    return series, dict(checked=checked, borderline_overrides=overrides, tolerance=tolerance)


def add_reasons(report, series, states, refs, motion, model):
    """Diagnose already-scored failures, outside the simulation and scoring timer."""
    from collections import Counter

    # Reuse exactly the first failed frame from the finalized mask. Its location
    # may differ from the first GPU threshold crossing after the upstream audit.
    pairs = []
    for j, row in enumerate(series):
        row.update(first_reason=None, first_reasons=[])
        if not row["success"]:
            pairs.extend(((j, 0), (j, row["first_failure_frame_1based"] - 1)))
    if pairs:
        w, f = torch.tensor(pairs, device=refs.device).T
        frames = motion.clip_start[refs[w]] + f
        p, R = navigation(motion.body_p[frames].double(), motion.body_R[frames].double())
        targets = np.broadcast_to(np.eye(4), (len(pairs), len(ht.KPT_NAMES), 4, 4)).copy()
        targets[:, :, :3, :3] = R.cpu().numpy()
        targets[:, :, :3, 3] = p.cpu().numpy()
        samples = states[f, w].double().cpu().numpy()
        data = mujoco.MjData(model)
        labels = {0: "pelvis_height", 3: "left_ankle", 6: "right_ankle",
                  10: "left_wrist", 13: "right_wrist"}

        def error(i):
            sample = samples[i]
            data.qpos[:] = np.r_[sample[:7], sample[13:42]]
            data.qvel[:] = np.r_[sample[7:13], sample[42:]]
            mujoco.mj_kinematics(model, data)
            state = {key: getattr(data, key) for key in ("qpos", "qvel", "xpos", "xmat")}
            return ht._error_poses(state, targets[i], model)

        for i in range(0, len(pairs), 2):
            row = series[pairs[i][0]]
            if not np.isfinite(samples[i:i+2]).all():
                causes = ["nonfinite"]
            else:
                delta = error(i+1) @ np.linalg.inv(error(i))
                ratios = {labels[k]: abs(delta[k, 2, 3]) / 0.25 for k in ht.WHOLE_BODY_HEIGHT_INDICES}
                ratios["pelvis_angle"] = ht.Rotation.from_matrix(delta[0, :3, :3]).magnitude() / 1.0
                causes = sorted((k for k, v in ratios.items() if v > 1), key=ratios.get, reverse=True)
            row.update(first_reason=causes[0] if causes else "unresolved", first_reasons=causes)

    def counts(rows):
        return dict(Counter(row["first_reason"] for row in rows if row["first_reason"]))

    report["first_reason_counts"] = counts(series)
    for clip in report["per_clip"].values():
        clip["first_reason_counts"] = counts(clip["replicas"])
    report["reason_rule"] = ("First failure only. first_reasons lists simultaneous violations ordered by "
                             "absolute error / threshold. first_reason counts only the largest per replica, "
                             "ties in upstream keypoint order then angle. Null means success.")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=2000)
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--motion_dir")
    parser.add_argument("--no_graph", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    t0 = time.monotonic()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda:0"
    model_path = args.run_dir / "last.pt"
    if args.iteration != 1000 or not model_path.exists():
        model_path = args.run_dir / f"ckpt_{args.iteration:06d}.pt"
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    assert ck["iteration"] == args.iteration and args.reps > 0
    a = ck["args"]
    robot = get_robot("g1")
    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    assert (model.nq, model.nv) == (36, 35)
    assert [model.joint(i).name for i in range(1, model.njnt)] == list(robot.joint_names)
    assert list(ht.KPT_NAMES) == list(robot.tracked_bodies)
    kin = Kinematics(robot, dev)
    folder = args.motion_dir or a.get("motion_dir") or robot.motion_dir
    motion = MotionLib.from_dir(str(folder), robot, kin, dev)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev),
              XiLayout(robot, dev).dim, robot.sensing)
    k, hist = a["goal_frames"], a["hist"]
    from blinkmimic.future import actor_goal
    motion.goal = actor_goal(motion, a)
    networks.AMP_DTYPE = torch.bfloat16 if a.get("amp") == "bf16" else None
    def widths(key):
        return tuple(int(x) for x in a.get(key, "2048,1024,512,256").split(","))
    pi = networks.Policy(mdp.obs_dim, motion.goal_dim(k), robot.num_joints, hist=hist,
                         enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"),
                         **networks.policy_kwargs(a, robot))
    pi.load_state_dict(ck["pi"])
    pi.to(dev).eval()
    count = len(motion.names)
    refs = torch.arange(count, device=dev).repeat(args.reps)
    env = TrackingSim(make_sim(robot), len(refs), robot, motion, mdp, dev, eval_mode=True, randomize=False)
    print(f"Strict: {count} clips x {args.reps} replicas, {model_path}", flush=True)
    states = simulate(env, motion, pi, k, hist, refs, not args.no_graph)
    print(f"Rollout ready at {time.monotonic()-t0:.1f}s, scoring...", flush=True)
    series, audit = score(states, refs, motion, kin, model)
    def summarize(rows):
        return {"success_rate": sum(r["success"] for r in rows) / len(rows),
                "completion": sum(r["completion"] for r in rows) / len(rows),
                "nonfinite": sum(r["nonfinite"] for r in rows)}
    per_clip = {}
    for j, (name, frames) in enumerate(zip(motion.names, motion.clip_len.tolist())):
        rows = series[j::count]
        per_clip[name] = dict(**summarize(rows), frames=frames, replicas=rows)
    metrics = summarize(series)
    report = dict(**metrics, params=sum(p.numel() for p in pi.parameters()), iteration=ck["iteration"], checkpoint=str(model_path.resolve()),
                  motion_dir=str(Path(folder).resolve()), clips=count, reps=args.reps, cuda_graph=not args.no_graph,
                  rule="HumanTracker whole_body on G1 LAFAN1 50Hz in BlinkMimic, initial alignment. "
                       "Any local |dz| > 0.25m at pelvis, ankles or wrists, pelvis angle > 1 rad, "
                       "or nonfinite state fails. Success requires all frames incl. the last. "
                       "Completion = first violating frame (1-based) / frames or 1. Equal clip/replica weights.",
                  upstream_sha256=hashlib.sha256(Path(ht.__file__).read_bytes()).hexdigest(),
                  audit=audit, elapsed_s=time.monotonic()-t0, per_clip=per_clip)
    add_reasons(report, series, states, refs, motion, model)
    output = args.output or (args.run_dir / "strict.json")
    tmp = output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(output)
    print(metrics, audit, f"{report['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
