"""The 1GPU layout: everything on one GPU, ``log_every`` (50) iterations per compiled XLA program.

Every buffer is donated and nothing returns to the host inside a program; the LR-decay trigger is evaluated on the device.
The host dispatches program k+1 before it logs program k, and checkpoints are written from a background thread, so the
GPU never waits for Python. Compilation happens before the training clock starts.
"""

from __future__ import annotations

import dataclasses
import os
import time

import jax
import jax.numpy as jnp

from . import trainer_class
from .aot_cache import AOTCache, AOTSpec
from .config import Config
from .runtime import RunLog, compile_all, freeze_gc, patch_cross_node_jax_cache, run_pipelined, write_json


def run(cfg: Config):
    os.makedirs(cfg.log_dir, exist_ok=True)
    env_rec = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("XM_", "XMIMIC_", "XMK_", "XLA_")) or k == "CUDA_VISIBLE_DEVICES"}
    meta = {**dataclasses.asdict(cfg), "gpus": cfg.gpus, "_env": env_rec}
    write_json(os.path.join(cfg.log_dir, "args.json"), meta)
    t_proc = time.time()
    xm = trainer_class(cfg)(cfg)
    consts, carry = xm.init(jax.random.PRNGKey(cfg.seed))
    jax.block_until_ready(carry)
    print(f"setup {time.time() - t_proc:.1f} s | motion {xm.motion.num_frames} frames, {xm.motion.num_bins} bins | "
          f"goal {xm.goal_dim} critic_in {xm.critic_in} wm_in {xm.wm_in} | devices {jax.devices()}", flush=True)
    patch_cross_node_jax_cache()
    # compile both programs, side by side, before the training clock starts (from the persistent cache: a load)
    t_c = time.time()
    warm, chunk = xm.make_warmup(cfg.warmup_steps), xm.make_chunk(cfg.log_every)
    carry_aval = jax.eval_shape(warm, consts, carry)[0]
    aot = AOTCache.from_env(xm, cfg)
    if aot is not None:
        warm, chunk = aot.compile_specs([
            AOTSpec("warm", warm, (consts, carry), target_devices=[jax.local_devices()[0]]),
            AOTSpec("chunk", chunk, (consts, carry_aval), target_devices=[jax.local_devices()[0]]),
        ])
    else:
        lw_warm = warm.lower(consts, carry)
        lw_chunk = chunk.lower(consts, carry_aval)
        warm, chunk = compile_all(
            [lw_warm.compile, lw_chunk.compile],
            names=["warm", "chunk"],
            weights=[len(lw_warm.as_text()), len(lw_chunk.as_text())],
        )
    compile_s = time.time() - t_c
    print(f"aot compile: {compile_s:.1f} s (excluded from the training clock)", flush=True)
    write_json(os.path.join(cfg.log_dir, "compile.json"), {"compile_s": compile_s})

    log = None
    if cfg.clock_prime >= 1:  # PROBE track: the run log's set-up work before the clock (it needs only the shape of the averaged policy)
        t_p = time.time()
        log = RunLog(xm, cfg, t_p, carry["avg"], meta)
        if cfg.clock_prime >= 2:  # first-call work of both programs on a scratch copy of the state (the real state and its
            # random keys are not touched): kernel loads, the first graph capture, first allocations
            scratch = jax.tree.map(jnp.copy, carry)
            scratch, _ = warm(consts, scratch)
            scratch, st_p, avg_p = chunk(consts, scratch)
            jax.block_until_ready((st_p, avg_p))
            del scratch, st_p, avg_p
        print(f"clock prime {cfg.clock_prime}: {time.time() - t_p:.1f} s (excluded from the training clock)", flush=True)
        write_json(os.path.join(cfg.log_dir, "prime.json"), {"prime_s": time.time() - t_p, "clock_prime": cfg.clock_prime})
    freeze_gc()
    t0 = time.time()  # the training clock
    carry, _ = warm(consts, carry)
    jax.block_until_ready(carry)
    print(f"warm-up: {cfg.warmup_steps} collection steps {time.time() - t0:.1f} s", flush=True)
    if log is None:
        log = RunLog(xm, cfg, t0, carry["avg"], meta)
    else:
        log.t0, log.t_log = t0, time.time()
    state = {"carry": carry, "it": 0}
    del carry

    def dispatch():
        state["carry"], st, avg_flat = chunk(consts, state["carry"])
        state["it"] += cfg.log_every
        return state["it"], st, avg_flat

    it = run_pipelined(dispatch, log, cfg.iterations, cfg.max_minutes)
    print(f"done: {it} iterations in {(time.time() - t0) / 60:.2f} min", flush=True)
