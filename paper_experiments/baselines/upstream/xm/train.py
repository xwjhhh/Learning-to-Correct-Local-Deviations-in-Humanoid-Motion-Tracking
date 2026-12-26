"""Train XMimic.

    python train.py                       # one GPU
    python train.py --layout AWLP         # four GPUs (layouts: 1GPU, FP1, FP, AL, ALP, AWL, AWLP)
    python train.py --form best1        # the fastest measured form on one GPU (best2, best3, best4: two to four GPUs, see FORMS and run_best.sh)

Every option of xmimic/config.py is a flag (--name value); the defaults are the published H100 configuration. Checkpoints,
train_log.csv and args.json go to --log_dir; evaluate them with python -m xmimic.evaluate <log_dir>.
"""

import os
import subprocess
import sys


def _gpu_info():
    """Return first visible GPU's ((major, minor), vram_mb, name) via nvidia-smi (index or UUID safe), or ((0, 0), 0, '')."""
    try:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        cmd = ["nvidia-smi", "--query-gpu=compute_cap,memory.total,name", "--format=csv,noheader,nounits"]
        if vis:
            cmd[1:1] = ["-i", vis]
        parts = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=2, text=True).splitlines()[0].split(",", 2)
        maj, mn = parts[0].strip().split(".")
        nm = parts[2].strip() if len(parts) > 2 else ""
        return (int(maj), int(mn)), int(float(parts[1].strip())), nm
    except Exception:
        return (0, 0), 0, ""


def _gpu_arch_tag(cc, name: str = "") -> str:
    import re

    raw = f"sm{cc[0]}{cc[1]}_{name}" if cc != (0, 0) else (name or "unknown")
    return re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_") or "unknown"


# XLA's device description as a launch setting (native/xmdev.cpp). XMIMIC_XLA_DESC=<name> or a list
# "36=9001000,37=384" of CUDA device attributes (36 memory clock kHz, 37 memory bus bits, 13 clock kHz, 38 L2 bytes).
# XLA's fusion cost model reads these numbers. With the memory bandwidth of an L40S ("bw"), XLA fuses more aggressively
# on Hopper GPUs and every XLA program runs a few percent faster with bitwise identical numerics. Default off.
XLA_DESCS = {
    "bw": {36: 9001000, 37: 384},
    "bwclk": {36: 9001000, 37: 384, 13: 2520000},
    "halfbw": {36: 4500000, 37: 384},
    "qtrbw": {36: 2250000, 37: 384},
}


def xla_description():
    """XMIMIC_XLA_DESC: start this process again with native/bin/libxmdev.so preloaded (its dlsym hook hands XLA the changed
    attributes), and give the description its own persistent cache folder (JAX's cache key does not know the description,
    and a program compiled under one description must not be loaded under another)."""
    name = os.environ.get("XMIMIC_XLA_DESC", "")
    if name in ("", "none", "0"):
        return
    attrs = XLA_DESCS.get(name) or {int(k): int(v) for k, v in (kv.split("=") for kv in name.split(","))}
    tag = "desc" + "_".join(f"{k}-{v}" for k, v in sorted(attrs.items()))
    lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "bin", "libxmdev.so")
    if not os.path.exists(lib):
        print(f"XMIMIC_XLA_DESC={name}: {lib} is missing (bash native/build_xmk.sh), the card's own description is used", flush=True)
        return
    cache = os.environ.get("JAX_COMPILATION_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "xmimic", "jax"))
    if not cache.rstrip("/").endswith(tag):
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache.rstrip("/") + "_" + tag
    if lib in os.environ.get("LD_PRELOAD", "") and os.environ.get("XM_CUATTR_ON") == "1":
        return
    env = dict(os.environ, LD_PRELOAD=(lib + " " + os.environ.get("LD_PRELOAD", "")).strip(), XM_CUATTR_ON="1")
    env.update({f"XM_CUATTR_{k}": str(v) for k, v in attrs.items()})
    sys.stdout.flush()
    os.execve(sys.executable, list(sys.orig_argv), env)


# Named presets (--form NAME): sets the layout, environment variables, and CLI flags for a measured configuration.
# Any explicit CLI flag overrides the preset (whether placed before or after --form), and already-set env vars are kept.
# best1..best4 = fastest v4 configurations on 1 to 4 GPUs (NablaEngine physics, custom FFI kernels + bf16 ELU/hn + vec8 + SoA
# imagination, mirror-tied policy/WM/critic with HL-Gauss 32-atom rms critic + Polar-3 NorMuon, SO(3) strapdown WM, cosine LR
# with decay fix and annealing EMA, AOT/cross-node compile cache, and multi-GPU layouts). mach1 / mach4 = machinery-only presets
# keeping the v1 algorithm on MuJoCo Warp. sim2real1 / sim2real4 = opt-in hardware-ready presets (0% overhead on best*).
# Multi-GPU forms require CUDA MPS (started automatically by run_best.sh).
_RECIPE = ("--physics nabla --probe_physics nabla --nabla_hull 1 --nabla_defer 0 --enc_hidden 1024,512,256 --wm_norm rms "
           "--wm_lr_mult 2 --critic_lr_mult 2 --pi_sym 1 --lr_decay_ret 0 --lr_decay_by 700 --lr_decay_len 200 "
           "--src_share 0.1 --src_cap 500 --fail_lead 6 --fail_decay 0.99 --def_share 0.8 --nabla_defs SPLIT_POST_MINB=16")
_HOLD4 = ("--utd 0.25 --soft_k 2 --max_episode_steps 125 --ep_long_share 0.25 --src_share 0 --fail_lead 1 --pi_ema 0.99 "
          "--hard_slots 0.25 --hard_pi_p 0 --term_rot 1.5 --pi_gclip 2 --pi_gam 1.02")
_V3 = ("--wm_sym 1 --wm_mirror 0 --wm_window 8 --wm_step_gamma 0.96 --wm_lr_mult 4.5 --wm_lr_end 0.4 "
       "--wm_decay_at 150 --wm_decay_len 350 --wm_huber 3.0 --pi_lr_mult 6 --pi_ema 0.99 --pi_ema_warm 8 "
       "--pi_beta1 0.85 --pi_mom 0.88 --wm_mom 0.90 --ns_steps 5 --ns_polar 1 --pi_normuon 1 --wm_normuon 1 "
       "--warmup_steps 32 --critic_epochs 2 --critic_minibatches 3 --critic_lr_mult 4 --critic_vmax 1 --reset_keep_sq 1 "
       "--track_dense 0.4 --td_fade_it 1200 --lr_decay_interval 50 --hard_r22 0.6 --hard_lead 35")
_LEARN = "XMIMIC_FAST_OPTS=ffistep,stacksum,cbsplit4,goaltab,ffiwm XMIMIC_XLA_DESC=auto"
_LEARN_V3 = ("XMIMIC_FAST_OPTS=ffistep,stacksum,cbsplit4,goaltab,ffiwm,ffiwmfit,elubf16 "
             "XMK_FMAD=1 XMK_FASTMATH=1 XMIMIC_STEP_WM=1 XMIMIC_SKIP_PI_SORT=1 XMIMIC_IMAG_SOA=1 XMIMIC_SC_STAY=1 XMIMIC_XLA_DESC=auto")
_LEARN_V4 = ("XMIMIC_FAST_OPTS=ffistep,stacksum,cbsplit4,goaltab,ffiwm,ffiwmfit,elubf16,hnbf16 "
             "XMK_FMAD=1 XMK_FASTMATH=1 XMK_VEC8=2 XMIMIC_STEP_WM=1 XMIMIC_SKIP_PI_SORT=1 "
             "XMIMIC_IMAG_SOA=1 XMIMIC_SC_STAY=1 XMIMIC_GCLIP_MODE=rms XMIMIC_UNIFY_PAIR_GRADS=1 "
             "XMIMIC_AOT_CACHE=1 XMIMIC_CROSS_NODE_CACHE=1 XMIMIC_COMPILE_WORKERS=2 "
             "XMIMIC_COMPILE_LPT=1 XMIMIC_LLVM_PAR=0 XMIMIC_PERSIST_AUTOTUNE=1 XMIMIC_XLA_DESC=auto")
_V4 = ("--lr_decay_fix 1 --pi_lr_cos 1 --pi_wd 1e-4 --wm_strapdown 1 "
       "--critic_sym 1 --critic_hlg 1 --critic_hlg_atoms 32 --critic_hlg_zero_init 1 "
       "--critic_vclip_sym 1 --critic_norm rms --critic_hidden 512,256 --critic_muon 1 --critic_normuon 1 "
       "--nabla_iters 30 --ns_steps 3 --pi_ema 0.92 --pi_ema_end 0.992 --pi_ema_ramp 550")
_COLLECT = "XMIMIC_RN_FUSE=1 XMIMIC_TAIL_LEAN=1 XMIMIC_KIN_SOA=1 XMIMIC_BIN_SAMPLER=icdf"
_LAY = "XMIMIC_DISPATCH_THREADS=1 XMIMIC_PACK_MSGS=1 XMIMIC_STATS_RIDE=1 XMIMIC_FLAT_CONSTS=1 XMIMIC_ACTOR_HOLD=3 XMIMIC_STATS_HOST=1"
_MJW = "--probe_physics nabla --phys_call thin --phys_fuse 3 --phys_dense 0 --phys_cull 1"
FORMS = {
    "best1": ("1GPU", "XMIMIC_LOG_BG=1 XMIMIC_LEAN_SIM=1 " + _COLLECT + " " + _LEARN_V4,
              _RECIPE + " " + _HOLD4 + " " + _V3 + " " + _V4
              + " --utd 0.35 --hard_follow 1.0 --wm_batches 4 --wm_batch 1024 --pi_batch 1024 "
              + "--lr_decay_by 450 --lr_decay_len 350 --pi_lr_end 0.5"),
    "best4": ("AWLL", _LAY + " XMIMIC_PAIR=1 XMIMIC_PAIR_SERIAL=1 XMIMIC_CRIT_DEV=2,3 XMIMIC_ARENA_MB=2048 XMIMIC_TOUCH=1 "
              "XMIMIC_TOUCH_WM=1 XMIMIC_ROWS_BG=1 XMIMIC_LOG_BG=3 XMIMIC_LEAN_SIM=1 XMIMIC_PERSIST=1 XMIMIC_PAIR_AHEAD=1 "
              "XMIMIC_PAIR_LWP=1 XMIMIC_SYM_AT=grad XMIMIC_PACK_CARRY_W=1 XMIMIC_CRIT_FEAT_W=1 " + _COLLECT + " " + _LEARN_V4,
              _RECIPE + " --prober_gpu 0 " + _HOLD4 + " " + _V3 + " " + _V4
              + " --utd 0.30 --wm_batches 5 --wm_batch 1536 --pi_batch 1536 "
              + "--lr_decay_by 400 --lr_decay_len 300 --pi_lr_end 1.0"),
    "best2": ("AL", "XMIMIC_AL_WM_TAIL=1 XMIMIC_FLAT_CONSTS=1 XMIMIC_ACTOR_HOLD=3 XMIMIC_LOG_BG=1 XMIMIC_LEAN_SIM=1 XMIMIC_SYM_AT=grad "
              + _COLLECT + " " + _LEARN_V4,
              _RECIPE + " --prober_gpu 0 " + _HOLD4 + " " + _V3 + " " + _V4
              + " --utd 0.25 --wm_batches 5 --wm_batch 1536 --pi_batch 1536 --lr_decay_by 400 --lr_decay_len 300 --pi_lr_end 0.8"),
    "best3": ("AWL", _LAY + " XMIMIC_LOG_BG=1 XMIMIC_LEAN_SIM=1 XMIMIC_SYM_AT=grad XMIMIC_CRIT_DEV=0 XMIMIC_CRIT_FEAT_W=1 "
              + _COLLECT + " " + _LEARN_V4,
              _RECIPE + " --prober_gpu 0 " + _HOLD4 + " " + _V3 + " " + _V4
              + " --utd 0.25 --wm_batches 5 --wm_batch 1536 --pi_batch 1536 --lr_decay_by 400 --lr_decay_len 300 --pi_lr_end 0.8"),
    "mach1": ("1GPU", _LEARN, _MJW),
    "mach4": ("AWLP", _LAY + " XMIMIC_PROBER_PROC=1 XMIMIC_LOG_BG=1 " + _LEARN, _MJW),
}
FORMS["sim2real1"] = (FORMS["best1"][0], FORMS["best1"][1], FORMS["best1"][2] + " --sim2real 1")
FORMS["sim2real4"] = (FORMS["best4"][0], FORMS["best4"][1], FORMS["best4"][2] + " --sim2real 1")


def form(argv):
    """--form NAME: set the switches of the form (unless set already) and put its layout and flags in front of the other flags."""
    if "--form" not in argv:
        return argv
    i = argv.index("--form")
    layout, env, flags = FORMS[argv[i + 1]]
    for kv in env.split():
        k, v = kv.split("=", 1)
        os.environ.setdefault(k, v)
    print(f"form {argv[i + 1]}: layout {layout} | " + " ".join(f"{kv.split('=')[0]}={os.environ[kv.split('=')[0]]}" for kv in env.split()) + f" | {flags}", flush=True)
    # --iterations 100000: the forms stop by --max_minutes (the default of 3500 iterations would end a fast form after a minute)
    return ["--layout", layout, "--iterations", "100000"] + flags.split() + argv[:i] + argv[i + 2:]


def runtime_defaults():
    """XLA and JAX settings, unless set already (they must be in place before JAX starts, and spawned prober processes
    inherit them): cuBLAS for every GEMM (Triton GEMM fusions are slower for these sizes on Hopper), 90 % of the GPU memory
    preallocated, and a persistent compilation cache (with XLA's autotuning cache) so that later runs load their programs
    instead of compiling them. Python tracebacks are left out of the compiled programs' metadata, which halves cache loads."""
    # Hopper (sm_90) wants L40S-bw spoof + cuBLAS; Blackwell (sm_120), Ada (sm_89) & Ampere sm_86 want native desc + Triton GEMM.
    cc, vram_mb, gpu_name = _gpu_info()
    arch_tag = _gpu_arch_tag(cc, gpu_name)
    if os.environ.get("XMIMIC_XLA_DESC") == "auto":
        os.environ["XMIMIC_XLA_DESC"] = "bw" if cc == (9, 0) else "none"
    xla_description()
    desc_name = os.environ.get("XMIMIC_XLA_DESC", "")
    desc_tag = ""
    if desc_name not in ("", "none", "0"):
        attrs = XLA_DESCS.get(desc_name) or {int(k): int(v) for k, v in (kv.split("=") for kv in desc_name.split(","))}
        desc_tag = "desc" + "_".join(f"{k}-{v}" for k, v in sorted(attrs.items()))
    flags = os.environ.get("XLA_FLAGS", "")
    if "xla_gpu_enable_triton_gemm" not in flags and cc not in ((8, 6), (8, 9)) and cc[0] < 12:
        flags = (flags + " --xla_gpu_enable_triton_gemm=false").strip()
    # XOmnia verified 3.00x pol compile recipe: default llvm_par=0 (never set xla_gpu_force_compilation_parallelism=1).
    llvm_par = os.environ.get("XMIMIC_LLVM_PAR", "0").strip()
    if llvm_par == "0" and "xla_gpu_enable_llvm_module_compilation_parallelism" not in flags:
        flags = (flags + " --xla_gpu_enable_llvm_module_compilation_parallelism=false").strip()
    base_cache = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "xmimic")
    # Safe per-GPU-arch persistent autotune cache; NEVER enable xla_gpu_kernel_cache_file (cross-arch/NVLink poisoning).
    if os.environ.get("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "").strip().lower() in ("", "all"):
        os.environ["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"] = "xla_gpu_per_fusion_autotune_cache_dir"
    if os.environ.get("XMIMIC_PERSIST_AUTOTUNE", "1") != "0" and "xla_gpu_per_fusion_autotune_cache_dir" not in flags:
        at_dir = os.environ.get("XLA_AUTOTUNE_CACHE_DIR") or os.path.join(base_cache, f"autotune_{arch_tag}")
        if desc_tag and not at_dir.rstrip("/").endswith(desc_tag):
            at_dir = at_dir.rstrip("/") + "_" + desc_tag
        os.environ["XLA_AUTOTUNE_CACHE_DIR"] = at_dir
        try:
            os.makedirs(at_dir, exist_ok=True)
        except OSError:
            pass
        flags = (flags + f" --xla_gpu_per_fusion_autotune_cache_dir={at_dir}").strip()
    os.environ["XLA_FLAGS"] = flags
    if 0 < vram_mb <= 14000:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    else:
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "0")
    if "JAX_COMPILATION_CACHE_DIR" not in os.environ:
        jdir = os.path.join(base_cache, f"jax_{arch_tag}")
        if desc_tag:
            jdir = jdir + "_" + desc_tag
        os.environ["JAX_COMPILATION_CACHE_DIR"] = jdir
    aot_mode = os.environ.get("XMIMIC_AOT_CACHE", "0").strip().lower()
    if aot_mode not in ("", "0", "off", "false"):
        # Keep JAX's persistent cache enabled for setup JITs (saves ~5-6s warm startup); AOTCache skips main lowering/compile.
        os.environ.setdefault("JAX_ENABLE_COMPILATION_CACHE", "true")
        aot_dir = os.environ.get("XMIMIC_AOT_CACHE_DIR") or os.path.join(base_cache, f"aot_v1_{arch_tag}")
        if desc_tag and not aot_dir.rstrip("/").endswith(desc_tag):
            aot_dir = aot_dir.rstrip("/") + "_" + desc_tag
        os.environ["XMIMIC_AOT_CACHE_DIR"] = aot_dir
    os.environ.setdefault("JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS", "false")
    return cc, vram_mb


def main(argv=None):
    user_argv = sys.argv[1:] if argv is None else list(argv)
    argv = form(user_argv)
    _, vram_mb = runtime_defaults()
    explicit = {a.partition("=")[0] for a in user_argv}
    if 0 < vram_mb <= 14000:
        low = []
        for k, v in (("--num_envs", "2048"), ("--buffer_steps", "500"), ("--pi_batch", "512"), ("--wm_batch", "512")):
            if k not in explicit:
                low += [k, v]
        if low:
            print(f"low-VRAM GPU ({vram_mb} MiB): applying {' '.join(low)} (override with explicit flags)", flush=True)
            argv = argv + low
    from xmimic.config import parse_args

    cfg = parse_args(argv)
    if cfg.layout == "1GPU":
        from xmimic import single_gpu

        single_gpu.run(cfg)
    else:
        from xmimic import multi_gpu

        multi_gpu.run(cfg)


if __name__ == "__main__":
    main()
