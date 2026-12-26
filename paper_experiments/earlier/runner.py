"""Single-job adaptation of icml35_ram_v2/runner.py. Default is a dry run."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RECIPE = json.loads((HERE / "recipe.json").read_text(encoding="utf-8"))
EVAL = ROOT / "evaluation" / "diagnostics" / "eval_mem.py"


def run_one(name, seed, *, runtime, preset, output, flags=(), curve=False,
            strict_target=False, execute=False):
    """Transfer the EMA archive over a private pipe and evaluate it after training."""
    output, runtime = Path(output).resolve(), Path(runtime).resolve()
    data = Path(os.environ.get("WM10_DATA", ROOT / "data")).expanduser().resolve()
    train_dir = output / "train"
    tag = f"{name}_s{seed}"
    out = output / f"{tag}_evaluation"
    train = [sys.executable, "-u", "-m", "blinkmimic.train", "--log_dir", str(train_dir),
             *preset, "--seed", str(seed), *flags, "--iterations", "3500",
             "--ckpt_every", "0", "--ckpt_minutes", "0"]
    evaluate = [sys.executable, str(EVAL), "--output", str(out),
                "--train-log", str(train_dir / "train_log.csv"), "--group-size", "6"]
    if curve:
        evaluate.append("--full-curve")
    if strict_target:
        evaluate.append("--strict-target")
    interval = "100" if curve else "3500"
    print("runtime", runtime, "data", data, "BM_NO_CHECKPOINT=1", "BM_EVAL_EVERY=" + interval)
    print(shlex.join(train))
    print(shlex.join(evaluate), flush=True)
    if not execute:
        return
    if os.name != "posix" or not __debug__:
        raise RuntimeError("Use Linux Python without -O to retain the original protocol checks.")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not gpu or "," in gpu or gpu == "-1":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to a single available GPU.")
    for p in [runtime / "src/blinkmimic/train.py", runtime / "strict.py", EVAL,
              data / "g1_description/g1_29dof.xml"]:
        if not p.is_file():
            raise FileNotFoundError(p)
    if "--pi_arch" in flags and not (runtime / flags[flags.index("--pi_arch") + 1]).is_file():
        raise FileNotFoundError(runtime / flags[flags.index("--pi_arch") + 1])
    clips = [f for f in (data / "lafan1_g1").glob("*") if f.suffix in (".csv", ".npz")]
    if len(clips) != 40:
        raise RuntimeError(f"Expected 40 LAFAN1 clips, found {len(clips)}.")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu,
               OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1", BM_NO_CHECKPOINT="1",
               BM_EVAL_EVERY=interval, WM10_DATA=str(data))
    env.pop("BM_EVAL_FD", None)
    output.mkdir(parents=True, exist_ok=False)
    train_dir.mkdir()
    with tempfile.TemporaryDirectory(prefix="wm10_ram_") as tmp:
        # g1_constants.py in the archived runtimes uses abspath(__file__) to
        # find <runtime>/data. Link inputs privately instead of mutating the source.
        base = Path(tmp)
        (base / "src").symlink_to(runtime / "src", target_is_directory=True)
        (base / "data").symlink_to(data, target_is_directory=True)
        env["PYTHONPATH"] = os.pathsep.join(map(str, (base / "src", runtime,
                                              ROOT / "evaluation" / "humantracker_upstream")))
        with (output / "train.log").open("xb") as stdout:
            rfd, wfd = os.pipe()
            with os.fdopen(rfd, "rb") as reader:
                try:
                    proc = subprocess.Popen(train, cwd=runtime, stdout=stdout,
                                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                            env=dict(env, BM_EVAL_FD=str(wfd)), pass_fds=(wfd,))
                finally:
                    os.close(wfd)
                with proc:
                    payload = reader.read()
            if proc.returncode or not payload:
                raise RuntimeError(f"Training failed or sent no EMA archive. Inspect {output / 'train.log'}")
        if any(train_dir.glob("*.pt*")):
            raise RuntimeError("Unexpected weight file in a RAM-only run.")
        # The RAM evaluator reads the identical torch.save archive from stdin.
        # Relay the bytes directly, avoiding an additional deserialization/copy.
        with (output / "evaluation.log").open("xb") as stdout:
            subprocess.run(evaluate, cwd=runtime, input=payload, stdout=stdout,
                           stderr=subprocess.STDOUT, env=env, check=True)
        del payload
    strict = json.loads((output / f"{tag}_evaluation_strict.json").read_text())["3500"]
    snapshots = json.loads(out.with_suffix(".json").read_text())["snapshots"]
    if strict["total"] != 160 or strict["nonfinite"] or len(snapshots) != (35 if curve else 1):
        raise RuntimeError("Evaluation does not match the paper protocol.")
    print(tag, strict["passed"], "/ 160", snapshots[-1]["norm_return"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["B00", "RISK_MLP", "LS02", "RT01"])
    parser.add_argument("seed", type=int, choices=[1, 2, 3])
    parser.add_argument("--output", type=Path, help="New output directory for a single run")
    parser.add_argument("--execute", action="store_true", help="Actually train and evaluate this job")
    args = parser.parse_args()
    tag = f"{args.model}_s{args.seed}"
    record = RECIPE["records"][tag]
    flags = record["train_flags"][2:-6]
    run_one(args.model, args.seed, runtime=ROOT / "runtimes" / args.model,
            output=args.output or Path(os.environ.get("WM10_RUNS", ROOT / "runs")) / "earlier" / tag,
            preset=RECIPE["preset"], flags=flags, curve=record["in_memory_snapshots"] == 35,
            strict_target=args.model == "B00", execute=args.execute)


if __name__ == "__main__":
    main()
