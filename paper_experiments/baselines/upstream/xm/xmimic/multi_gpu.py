"""XMimic on several GPUs: one host process dispatches a compiled program per GPU and iteration, and the programs run
concurrently. The layouts (--layout), by the roles of their GPUs:

  FP1   one GPU: the 1GPU trainer, probe sweeps in a second process on the same GPU (CUDA MPS)
  FP    the 1GPU trainer (25-iteration programs) | prober
  AL    actor | policy learner, probe sweeps in a second process on the learner's GPU (CUDA MPS)
  ALP   actor | policy learner | prober
  AWL   actor | world-model learner (+ critic) | policy learner, probe sweeps in a second process on the world-model GPU
  AWLP  actor | world-model learner (+ critic) | policy learner | prober

Actor and learners (AL, ALP, AWL, AWLP): in iteration i the actor collects with the policy of learner iteration i-1 and
samples the next imagination batch, while the policy learner updates on the batch and world model of iteration i-1. So
collection acts with a one-iteration-old policy and imagination uses a one-iteration-older world model: the staleness
InstantTrack v1.3 uses on one GPU, here across GPUs. AWL / AWLP move the world-model updates to their own GPU, which keeps
an exact replica of the actor's replay buffer; with critic_offload the critic fit runs there too, so the policy update
bootstraps with a critic one iteration older. Policy weights travel as bf16 (every matmul casts them to bf16 anyway).

Prober: BlinkMimic's evaluation-guided resets without stalling training. It sweeps the averaged policy over all clips under
evaluation conditions, one dispatched program per sweep, and hands the failure focus to the trainer when the sweep is done.
At 25-40 it/s a sweep (about 4 s) spans 100-150 iterations, so a sweep that falls due while one runs is skipped.

Dispatch: XLA:GPU reads the predicate of a data-dependent while loop on the host before every trip, so a program with
one returns only when the loop is done, and the GPU drains between trips. The collection schedule is deterministic
(floor(acc) steps with acc += 1 / utd), so the host computes each iteration's count (StepCounts) and calls one of two
compiled actor programs with a static loop bound. Dispatches then return right after enqueueing, the actor runs from its
own thread, and the host queues each program before its inputs exist (at most one iteration ahead).
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import math
import os
import queue
import threading
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import buffer as rb

_WALK = []


class _WalkProbe:
    """TRACK LAYOUT generation 12, XMIMIC_WALK_PROBE=1 (a timing probe, it changes no value): where the host time of one program
    call goes. Every 8th call from call 100 on it counts the leaves of the arguments and of the result, times the pytree flatten
    of the arguments, the abstract value lookup of every leaf (what a call of an ahead-of-time compiled program does in Python
    for every leaf), and the call itself (wall and thread CPU). One line WALK per program after 60 samples and at the exit."""

    def __init__(self, fn, idx):
        self.fn, self.idx, self.n, self.rows, self.said = fn, idx, 0, [], False
        self.addr, self.nby = {}, {}  # generation 13: device addresses seen per input leaf, bytes per input leaf
        _WALK.append(self)

    def __getattr__(self, name):
        return getattr(self.fn, name)

    def say(self):
        if self.said or not self.rows:
            return
        self.said = True
        med = lambda j: sorted(r[j] for r in self.rows)[len(self.rows) // 2]  # noqa: E731
        print(f"WALK program {self.idx}: calls {self.n}, samples {len(self.rows)}, leaves in {med(0)}, leaves out {med(1)}, median ms: "
              f"flatten {med(2):.3f}, leaf avals {med(3):.3f}, call {med(4):.3f}, call cpu {med(5):.3f}", flush=True)
        if self.addr:  # generation 13: how many different device addresses every input leaf had in the samples
            cnt = sorted(len(v) for v in self.addr.values())
            big = sorted(self.addr, key=lambda j: -self.nby.get(j, 0))[:6]
            calls = sorted(r[4] for r in self.rows)
            print(f"WALK program {self.idx} addresses: input leaves with a device address {len(cnt)}, with ONE address in {len(self.rows)} samples "
                  f"{sum(c == 1 for c in cnt)}, with two {sum(c == 2 for c in cnt)}, median {cnt[len(cnt) // 2]}, most {cnt[-1]} | the six largest leaves "
                  f"(MB: addresses): {', '.join(f'{self.nby[j] / 1e6:.1f}: {len(self.addr[j])}' for j in big)} | call ms min {calls[0]:.2f}, "
                  f"quarter {calls[len(calls) // 4]:.2f}, three quarters {calls[3 * len(calls) // 4]:.2f}, max {calls[-1]:.2f}", flush=True)

    def __call__(self, *a):
        self.n += 1
        if self.n < 100 or self.n % 8 or self.said:
            return self.fn(*a)
        t0 = time.perf_counter()
        leaves = jax.tree.leaves(a)
        t1 = time.perf_counter()
        try:
            for x in leaves:
                jax.core.get_aval(x)
        except Exception:
            pass
        try:
            for j, x in enumerate(leaves):
                if hasattr(x, "unsafe_buffer_pointer"):
                    self.addr.setdefault(j, set()).add(int(x.unsafe_buffer_pointer()))
                    self.nby[j] = int(x.size) * x.dtype.itemsize
        except Exception:
            pass
        t2 = time.perf_counter()
        c2 = time.thread_time()
        out = self.fn(*a)
        t3 = time.perf_counter()
        c3 = time.thread_time()
        self.rows.append((len(leaves), len(jax.tree.leaves(out)), (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (c3 - c2) * 1e3))
        if len(self.rows) >= 60:
            self.say()
        return out
from . import nets, trainer_class
from .algorithm import flat32, widths
from .aot_cache import AOTCache, AOTSpec
from .config import Config
from .runtime import RunLog, compile_all, freeze_gc, make_unflat, patch_cross_node_jax_cache, run_pipelined, write_json
from .sim import Sim

ACTOR_KEYS = ("env", "obs_hist", "buf", "pi_b", "wm", "wm_b", "opt_wm", "step_acc", "sim_steps", "decay_at", "dec_nd", "dec_rs")
ACTOR_KEYS_AWL = ("env", "obs_hist", "buf", "pi_b", "wm_b", "step_acc", "sim_steps", "decay_at", "dec_nd", "dec_rs")
LEARNER_KEYS = ("pi", "opt_pi", "avg", "avg_n", "critic", "critic_b", "opt_v", "nonfinite")
CRITIC_KEYS = ("critic", "critic_b", "opt_v")
FP_CHUNK = 25  # FP / FP1: iterations per trainer program (probe sweeps start at multiples of eprobe_every = 125)


class _Holders:
    """TRACK LEARNER, XMIMIC_PERSIST (MACH, the same values bit by bit): a message is copied into a holder on its card by a
    tiny program that donates the holder, so the reader finds it at the same device address in every pass."""

    def __init__(self):
        self.h, self.fn = {}, {}
        self.cp = jax.jit(lambda h, m: jax.tree.map(jnp.copy, m), donate_argnums=(0,), keep_unused=True)

    def make(self, name, template, dev):
        self.h[name] = jax.tree.map(lambda m: jax.device_put(np.zeros(m.shape, m.dtype), dev), template)
        self.fn[name] = self.cp.lower(self.h[name], sds(template, dev)).compile()

    def __call__(self, name, msg):
        self.h[name] = self.fn[name](self.h[name], msg)
        return self.h[name]


_ARENA_GUARDS = []


def _big_arena(dev, mb):
    """TRACK LAYOUT generation 13, XMIMIC_ARENA_MB (the arena of TRACK PROFILE, made on the card itself): a free chunk of ``mb``
    megabytes with a live guard array right behind it. The device allocator serves a request from the smallest free chunk that
    fits, so every buffer that fits comes from this chunk and the big free region behind the guard keeps its start."""
    n, tries = int(mb * 1048576) // 1024 * 256, 0
    with jax.default_device(dev):
        for _ in range(48):  # small plugs first: they fill the old holes that would take the guard
            _ARENA_GUARDS.append(jnp.zeros((1,), jnp.float32) + 0)
        jax.block_until_ready(_ARENA_GUARDS[-1])
        while True:
            tries += 1
            a = jnp.zeros((n,), jnp.float32)
            a.block_until_ready()
            g = jnp.zeros((1,), jnp.float32) + 0
            g.block_until_ready()
            _ARENA_GUARDS.append(g)
            pa, pg = int(a.unsafe_buffer_pointer()), int(g.unsafe_buffer_pointer())
            if pg - pa == 4 * n or tries >= 12:
                break
            _ARENA_GUARDS.append(a)  # not adjacent: keep both as plugs and try again
    del a
    return f"{mb:.0f} MB at {pa:#x}, guard at +{pg - pa} bytes ({'right behind it' if pg - pa == 4 * n else 'NOT behind it'}, {tries} tries)"


# ---------------------------------------------------------------- packing trees into flat vectors
def _is_w(path):
    return getattr(path[-1], "key", None) == "w"


def pack(tree):
    """(bf16 weight matrices, fp32 everything else) as two flat vectors. Always a fresh buffer: an output that is also a
    carry leaf could share its buffer with it, and the next program donates the carry."""
    leaves = jax.tree_util.tree_leaves_with_path(tree)
    return (jnp.concatenate([x.astype(jnp.bfloat16).ravel() for p, x in leaves if _is_w(p)]),
            jnp.concatenate([x.astype(jnp.float32).ravel() for p, x in leaves if not _is_w(p)]))  # fmt: skip


def make_unpack(template):
    """Inverse of pack() for trees shaped like ``template`` (weights come back bf16: every matmul casts them anyway)."""
    leaves, tdef = jax.tree_util.tree_flatten_with_path(template)
    spec = [(_is_w(p), x.shape, int(np.prod(x.shape))) for p, x in leaves]

    def unpack(packed):
        wv, ov = packed
        out, iw, io = [], 0, 0
        for is_w, shape, n in spec:
            if is_w:
                out.append(wv[iw : iw + n].reshape(shape))
                iw += n
            else:
                out.append(ov[io : io + n].reshape(shape))
                io += n
        return jax.tree_util.tree_unflatten(tdef, out)

    return unpack


def pack3(tree):
    """A message tree as three flat vectors (float32, int32, bf16), always fresh buffers. TRACK LAYOUT: every leaf of a
    message is its own cross-GPU copy and its own host call, and an actor iteration sends about 40 leaves. Bits are kept:
    bool leaves travel as int32 0 / 1, other 32-bit integers are bit-cast."""
    f, i, h = [], [], []
    for x in jax.tree.leaves(tree):
        if x.dtype == jnp.bfloat16:
            h.append(x.ravel())
        elif x.dtype == jnp.bool_:
            i.append(x.astype(jnp.int32).ravel())
        elif jnp.issubdtype(x.dtype, jnp.integer):
            assert x.dtype.itemsize == 4, x.dtype
            i.append((x if x.dtype == jnp.int32 else jax.lax.bitcast_convert_type(x, jnp.int32)).ravel())
        else:
            assert x.dtype == jnp.float32, x.dtype
            f.append(x.ravel())
    cat = lambda v, dt: jnp.concatenate(v) if v else jnp.zeros((0,), dt)  # noqa: E731
    return cat(f, jnp.float32), cat(i, jnp.int32), cat(h, jnp.bfloat16)


def make_unpack3(template):
    """Inverse of pack3() for trees shaped like ``template`` (arrays or abstract values)."""
    leaves, tdef = jax.tree.flatten(template)
    spec = [(tuple(x.shape), np.dtype(x.dtype), int(np.prod(x.shape))) for x in leaves]

    def unpack(packed):
        fv, iv, hv = packed
        out, o = [], [0, 0, 0]
        for shape, dt, n in spec:
            if dt == jnp.bfloat16:
                v, o[2] = hv[o[2] : o[2] + n], o[2] + n
            elif dt == np.bool_:
                v, o[1] = iv[o[1] : o[1] + n] != 0, o[1] + n
            elif np.issubdtype(dt, np.integer):
                v, o[1] = iv[o[1] : o[1] + n], o[1] + n
                v = v if dt == np.int32 else jax.lax.bitcast_convert_type(v, dt)
            else:
                v, o[0] = fv[o[0] : o[0] + n], o[0] + n
            out.append(v.reshape(shape))
        return jax.tree.unflatten(tdef, out)

    return unpack


def pack2(tree):
    """pack3() with the int32 vector bit-cast into the float32 vector: (fp32 + int bits, bf16). TRACK LAYOUT generation
    10: a state that travels between two GPUs. No small buffer is left (a small array's device_put may wait for its
    program), and every bit is kept (no arithmetic touches the values)."""
    f, i, h = pack3(tree)
    return jnp.concatenate((f, jax.lax.bitcast_convert_type(i, jnp.float32))), h


def make_unpack2(template):
    """Inverse of pack2() for trees shaped like ``template``."""
    un3 = make_unpack3(template)
    n_f = sum(int(np.prod(x.shape)) for x in jax.tree.leaves(template)
              if x.dtype != jnp.bfloat16 and x.dtype != np.bool_ and not np.issubdtype(np.dtype(x.dtype), np.integer))

    def unpack(packed):
        fx, h = packed
        return un3((fx[:n_f], jax.lax.bitcast_convert_type(fx[n_f:], jnp.int32), h))

    return unpack


def make_carry_pack(template, max_bytes):
    """TRACK LEARNER generation 13 (XMIMIC_PACK_CARRY): a carry tree as (tuple of its large leaves, ONE fp32 vector with every
    4-byte leaf of at most ``max_bytes``) -> (pack, unpack, number of packed leaves). Float32 leaves are copied, bool leaves
    travel as int32 0 / 1 and 32-bit integers as their bits (bit-cast, as in pack2), so every bit is kept. Leaves of other
    widths (bf16) and the large ones stay their own buffers: a copy of the weight matrices on every call would cost more
    than their host time."""
    leaves, tdef = jax.tree.flatten(template)
    spec = [(tuple(x.shape), np.dtype(x.dtype), int(np.prod(x.shape))) for x in leaves]
    small = [dt.itemsize == 4 and n * 4 <= max_bytes and (dt == np.float32 or dt == np.bool_ or np.issubdtype(dt, np.integer))
             or (dt == np.bool_ and n <= max_bytes) for _, dt, n in spec]  # fmt: skip

    def as_f32(x):
        if x.dtype == jnp.float32:
            return x.ravel()
        x = x.astype(jnp.int32) if x.dtype == jnp.bool_ else x
        return jax.lax.bitcast_convert_type(x, jnp.float32).ravel()

    def pack_c(tree):
        xs = jax.tree.leaves(tree)
        assert len(xs) == len(spec) and all(tuple(x.shape) == s and np.dtype(x.dtype) == dt for x, (s, dt, _) in zip(xs, spec)), "carry changed its form"
        return tuple(x for x, s in zip(xs, small) if not s), jnp.concatenate([as_f32(x) for x, s in zip(xs, small) if s])

    def unpack_c(packed):
        big, v = packed
        out, ib, o = [], 0, 0
        for (shape, dt, n), s in zip(spec, small):
            if not s:
                out.append(big[ib])
                ib += 1
                continue
            x, o = v[o : o + n], o + n
            if dt == np.bool_:
                x = jax.lax.bitcast_convert_type(x, jnp.int32) != 0
            elif dt != np.float32:
                x = jax.lax.bitcast_convert_type(x, dt)
            out.append(x.reshape(shape))
        return jax.tree.unflatten(tdef, out)

    return pack_c, unpack_c, sum(small)


def _pack_roundtrip_check(name, template, dev_a, dev_b):
    """XMIMIC_PACK_CHECK=1: a tree shaped like ``template`` with random bit patterns in every leaf (NaN payloads included)
    goes through pack3 on ``dev_a``, the copy to ``dev_b`` and make_unpack3 there, as a message does. Compares the bytes."""
    rng = np.random.default_rng(1)

    def rnd(x):
        dt, shp = np.dtype(x.dtype), tuple(x.shape)
        if dt == np.bool_:
            return rng.integers(0, 2, shp).astype(np.bool_)
        return rng.integers(0, 256, (int(np.prod(shp)) * dt.itemsize,), dtype=np.uint8).view(dt).reshape(shp)

    host = jax.tree.map(rnd, template)
    packed = jax.jit(pack3)(jax.device_put(host, dev_a))
    back = jax.device_get(jax.jit(make_unpack3(template))(jax.device_put(packed, dev_b)))
    a, b = jax.tree.leaves(host), [np.asarray(y) for y in jax.tree.leaves(back)]
    bad = sum(1 for x, y in zip(a, b) if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes())
    ok = bad == 0 and len(a) == len(b)
    print(f"PACK_CHECK {name}: {len(a)} leaves, {sum(x.nbytes for x in a)} bytes, dtypes {sorted({str(x.dtype) for x in a})}: "
          + ("bitwise equal" if ok else f"MISMATCH in {bad} of {len(a)} leaves (got {len(b)})"), flush=True)  # fmt: skip


def learner_options(cfg):
    """--learner_xla "key:value,...": compile options for the learner programs only (unlike XLA_FLAGS not applied to the
    programs with MuJoCo Warp physics). CONCURRENT command-buffer scheduling is ~3 % faster on the learners and 5 % slower on
    the physics."""
    opts = dict(x.split(":", 1) for x in cfg.learner_xla.split(",") if x)
    return {"compiler_options": opts} if opts else {}


def sds(tree, dev):
    """Abstract values of ``tree`` placed on ``dev`` (to compile a program for inputs that do not exist yet)."""
    return jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=jax.sharding.SingleDeviceSharding(dev)), tree)


def _bg_compile(fn_j, *avals, name="flat"):
    """PROBE track, XMIMIC_LOG_BG=1 (machinery, same clock): compile the jitted ``fn_j`` for ``avals`` in a thread, inside the
    training clock and beside the first iterations (upstream compiles it on the main thread at the first log line, which
    stalls the dispatch loop once). The returned function waits for that compile at its first call. Same program."""
    box = {}

    def work():
        t_b = time.time()
        try:
            box["c"] = fn_j.lower(*avals).compile()
            print(f"LOG_BG {name} program compiled in a thread in {time.time() - t_b:.2f} s", flush=True)
        except Exception as e:  # noqa: BLE001  (fall back to the compile at the first call, as upstream)
            print(f"LOG_BG thread compile failed ({e!r}): the first call compiles", flush=True)

    th = threading.Thread(target=work, daemon=True)
    th.start()

    def call(*xs):
        th.join()
        return box["c"](*xs) if "c" in box else fn_j(*xs)

    return call


class StepCounts:
    """BlinkMimic's collection schedule on the host (acc += 1 / utd; floor(acc) steps per iteration), in the float32
    arithmetic of the device's step_acc. The actors compile one program per count that occurs (2 and 3 for utd 0.4) and
    take the count as a static loop bound; each actor also reports whether the device's own count agrees (n_mismatch)."""

    def __init__(self, utd, step_acc=0.0):
        self.inc, self.acc = np.float32(1.0 / utd), np.float32(step_acc)
        acc, seen = self.acc, set()
        for _ in range(4096):
            acc = np.float32(acc + self.inc)
            seen.add(int(np.floor(acc)))
            acc = np.float32(acc - np.float32(np.floor(acc)))
        self.counts = tuple(sorted(seen))

    def next(self):
        acc = np.float32(self.acc + self.inc)
        n = int(np.floor(acc))
        self.acc = np.float32(acc - np.float32(n))
        return n


# ---------------------------------------------------------------- probers
class Prober:
    """Probe sweeps of the averaged policy on a dedicated GPU (BlinkMimic's eprobe burst, sweep steps and finish), one
    dispatched program per sweep, from a worker thread: the sweep's dispatch returns only when the sweep is nearly done, and
    from the training thread it would stall training for the whole sweep. The step loop always runs lead_max + tile steps:
    probes past the end of their tile keep stepping with the frame capped and record nothing, as BlinkMimic's do."""

    def __init__(self, xm, dev, key, unpack):
        c = self.cfg = xm.cfg
        self.xm, self.dev = xm, dev
        with jax.default_device(dev):
            self.motion = jax.device_put(xm.motion, dev)
            self.penv = Sim(xm.mj_model, xm.meta, xm.P, xm.mdp, eval_mode=True, gamma=c.gamma, device=dev,
                            physics=c.probe_physics, nabla_iters=c.nabla_iters, settled_starts=c.settled_starts)
            self.penv.set_physics(c.phys_call, c.phys_graph, c.phys_fuse, c.phys_dense, device=dev, cull=c.phys_cull)
            self.model, pst = self.penv.init(key, self.motion)
        P, nb = xm.P, xm.motion.num_bins
        self.state = jax.device_put({"pst": pst, "hist": jnp.zeros((P, c.hist, xm.obs_dim)), "fail_f": jnp.full((P,), -1, jnp.int32),
                                     "ep_fail": jnp.zeros(nb, jnp.float32)}, dev)  # fmt: skip
        if c.eprobe_relay:  # PROBE track: the tile each probe plays now, and whether a first relay sweep has run
            self.state.update(jax.device_put({"tix": jnp.arange(P, dtype=jnp.int32), "relay_ok": jnp.zeros((), bool)}, dev))
        self.unpack = unpack
        self.sweep_j = jax.jit(self._sweep, donate_argnums=(0,))
        self.busy, self.n_sweeps, self.last_fails = False, 0, -1
        self.rng = np.random.default_rng(c.seed + 1234)
        self.todo, self.done = queue.Queue(), queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        while True:
            req = self.todo.get()
            if req is None:
                return
            snap, lead = req
            try:
                t_s = time.time()
                snap = jax.device_put(snap, self.dev, may_alias=False)
                self.state, fq, has, nf = self.sweep_j(self.state, snap, jnp.int32(lead), self.model, self.motion)
                self.done.put((fq, bool(has), int(nf)))  # blocks this thread only
                print(f"PROBER_SWEEP thread lead {lead} fails {int(nf)} {time.time() - t_s:.2f} s", flush=True)
            except Exception as e:  # noqa: BLE001  (re-raised by poll)
                self.done.put(e)

    def _sweep(self, s, snap, lead, model, motion):
        """One sweep: every probe resets on the reference ``lead`` frames before its tile, runs to the tile's end, and its
        first failure counts towards the focus distribution (decayed counts per bin, spread over the eprobe_win bins
        before each failure)."""
        c, xm, penv = self.cfg, self.xm, self.penv
        sp, sb = self.unpack(snap)
        pst = {**s["pst"], "done_eval": jnp.zeros(xm.P, bool), "failed_eval": jnp.zeros(xm.P, bool)}
        if c.eprobe_relay:
            # PROBE track, --eprobe_relay 1 (as XMimic.eprobe_control does on one card): every probe goes on into the next
            # tile of its clip from the state in which it arrived. No reset and no lead, so a sweep is eprobe_tile steps.
            # A probe resets on the reference at its tile start only after a failure, at a clip's wrap and in the first sweep.
            tix = jnp.asarray(xm.ep_cyc)[s["tix"]]
            t0 = jnp.asarray(xm.ep_tile)[tix]
            cid = motion.clip_id[t0]
            stop = jnp.minimum(t0 + c.eprobe_tile, motion.clip_end[cid])
            fcap = jnp.minimum(stop, motion.clip_end[cid] - 1)
            fresh = (s["fail_f"] >= 0) | (s["pst"]["f"] != t0) | ~s["relay_ok"]
            pst = penv.reset_masked(motion, pst, fresh, jax.random.PRNGKey(0), frames=t0)
            o = penv.observe(motion, pst)
            hist0 = jnp.where(fresh[:, None, None], jnp.broadcast_to(o[:, None], s["hist"].shape), s["hist"])
        else:
            cid = motion.clip_id[xm.ep_tile]
            f0 = jnp.maximum(xm.ep_tile - lead, motion.clip_start[cid])
            stop = jnp.minimum(xm.ep_tile + c.eprobe_tile, motion.clip_end[cid])
            fcap = jnp.minimum(stop, motion.clip_end[cid] - 1)
            pst = penv.reset_masked(motion, pst, jnp.ones(xm.P, bool), jax.random.PRNGKey(0), frames=f0)
            o = penv.observe(motion, pst)
            hist0 = jnp.broadcast_to(o[:, None], s["hist"].shape)

        def step(_, st):
            pst, hist, fail_f = st
            o = penv.observe(motion, pst)
            h = jnp.concatenate((hist[:, 1:], o[:, None]), 1)
            a = nets.pi_apply(sp, sb, h, motion.goal(pst["f"], c.goal_frames), xm.ref)
            alive = ~pst["done_eval"]
            f_now = pst["f"]
            pst, out = penv.step_core(model, motion, pst, a, lean=bool(c.eprobe_lean))
            fail_f = jnp.where(alive & (out["term"] | ~jnp.isfinite(a).all(-1)), f_now, fail_f)
            pst = {**pst, "done_eval": pst["done_eval"] | (pst["f"] >= stop), "f": jnp.minimum(pst["f"], fcap)}
            return pst, h, fail_f

        # PROBE track, --eprobe_trip 1: after lead + tile steps every probe is past its tile (a probe starts at most lead frames
        # before it), and the further steps record nothing. The bound is then a device value (a while loop).
        n_steps = (lead + c.eprobe_tile) if c.eprobe_trip else (c.eprobe_lead_max + c.eprobe_tile)
        if c.eprobe_relay:
            n_steps = c.eprobe_tile
        pst, hist, ff = jax.lax.fori_loop(0, n_steps, step, (pst, hist0, jnp.full((xm.P,), -1, jnp.int32)))
        ep_fail = s["ep_fail"] * c.eprobe_decay
        ep_fail = ep_fail.at[motion.frame_bin[jnp.maximum(ff, 0)]].add((ff >= 0).astype(jnp.float32))
        w, q = ep_fail, ep_fail
        nb = motion.num_bins
        for _ in range(c.eprobe_win):
            w = w[xm.ep_next] * (xm.ep_next != np.arange(nb)).astype(np.float32)
            q = q + w
        out = {"pst": pst, "hist": hist, "fail_f": ff, "ep_fail": ep_fail}
        if c.eprobe_relay:
            out.update(tix=tix, relay_ok=jnp.ones((), bool))
        return out, q / jnp.maximum(q.sum(), 1e-12), ep_fail.sum() > 0, (ff >= 0).sum()

    def compile_job(self, snapshot):
        """A runtime.compile_all job that compiles the sweep program for snapshots shaped like ``snapshot`` (lowered now)."""
        lowered = self.sweep_j.lower(self.state, sds(snapshot, self.dev), jnp.int32(0), self.model, self.motion)

        def job():
            self.sweep_j = lowered.compile()

        return job

    def idle(self):
        return not self.busy

    def start(self, avg_snapshot):
        """Queue a sweep of ``avg_snapshot`` (the averaged policy, packed as ``unpack`` expects; on any device)."""
        lead = int(self.rng.integers(self.cfg.eprobe_lead_min, self.cfg.eprobe_lead_max + 1))
        self.busy = True
        self.todo.put((avg_snapshot, lead))

    def poll(self):
        """(focus distribution, any failures, number of failures) once the queued sweep is done, else None."""
        try:
            res = self.done.get_nowait()
        except queue.Empty:
            return None
        if isinstance(res, Exception):
            raise res
        self.busy, self.n_sweeps, self.last_fails = False, self.n_sweeps + 1, res[2]
        return res

    def close(self):
        """Let a sweep in flight finish and stop the worker: its dispatch runs MuJoCo Warp's Python callbacks, and the
        interpreter shutting down under them would abort the process."""
        if self.busy:
            self.done.get()
            self.busy = False
        self.todo.put(None)


def _prober_child(cfg_dict, todo, done, gpu, packed):
    """The prober process (FP1, AL, AWL): builds the probe simulator and the sweep program on a GPU it shares with a
    trainer process (no memory preallocation, it needs a few GB), then runs one sweep per request. Requests are (averaged
    policy, lead), the policy as one float32 vector (flat32) or, with ``packed``, as pack()'s (bf16 weights, float32 rest);
    replies are (focus distribution, any failures, number of failures)."""
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    # only the prober's GPU: no CUDA context on the others (TRACK LAYOUT: also when the variable is not set, else the
    # child would take GPU 0, the actor's card)
    os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[gpu] if visible else str(gpu)
    try:
        cfg = Config(**cfg_dict)
        xm = trainer_class(cfg)(dataclasses.replace(cfg, num_envs=8), probes=False)
        pi, pi_b = nets.pi_init(jax.random.PRNGKey(0), xm.obs_dim, xm.goal_dim, xm.J, cfg.hist, z_dim=cfg.z_dim,
                                enc_hidden=widths(cfg.enc_hidden), dec_hidden=widths(cfg.dec_hidden), norm=cfg.pi_norm,
                                out_gain=cfg.pi_out_gain)  # fmt: skip
        template = (pi, pi_b)
        prober = Prober(xm, jax.devices()[0], jax.random.PRNGKey(cfg.seed + 99), make_unpack(template) if packed else make_unflat(template))
        prober.compile_job(jax.eval_shape(pack if packed else flat32, template))()
        done.put("ready")
        while True:
            req = todo.get()
            if req is None:
                return
            snap, lead = req
            t_s = time.time()
            snap = jax.device_put(tuple(snap) if packed else snap)
            prober.state, fq, has, nf = prober.sweep_j(prober.state, snap, jnp.int32(lead), prober.model, prober.motion)
            done.put((np.asarray(fq), bool(has), int(nf)))
            print(f"PROBER_SWEEP process lead {lead} fails {int(nf)} {time.time() - t_s:.2f} s", flush=True)
    except Exception as e:  # noqa: BLE001  (re-raised in the trainer by poll / wait_ready)
        import traceback

        done.put(RuntimeError(f"prober process: {e}\n{traceback.format_exc()}"))


class ProberProcess:
    """The prober as a second process on a trainer's GPU. Under CUDA MPS the two processes' kernels run concurrently (the
    probes' small, latency-bound kernels fill SMs the trainer leaves idle); without MPS the GPU time-slices between them.
    Same interface as Prober; snapshots and focus distributions travel through the host."""

    def __init__(self, cfg, gpu, packed):
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        self.cfg = cfg
        self.todo, self.done = ctx.Queue(), ctx.Queue()
        self.proc = ctx.Process(target=_prober_child, args=(dataclasses.asdict(cfg), self.todo, self.done, gpu, packed), daemon=True)
        self.proc.start()
        self.busy, self.n_sweeps, self.last_fails = False, 0, -1
        self.rng = np.random.default_rng(cfg.seed + 1234)

    def wait_ready(self):
        msg = self.done.get()
        if isinstance(msg, Exception):
            raise msg
        assert msg == "ready", msg

    def compile_job(self, snapshot):
        return self.wait_ready  # the child compiles its sweep program itself; this waits until it is done

    def idle(self):
        return not self.busy

    def start(self, avg_snapshot):
        lead = int(self.rng.integers(self.cfg.eprobe_lead_min, self.cfg.eprobe_lead_max + 1))
        self.busy = True
        self.todo.put((jax.tree.map(np.asarray, jax.device_get(avg_snapshot)), lead))

    def poll(self):
        try:
            res = self.done.get_nowait()
        except queue.Empty:
            return None
        if isinstance(res, Exception):
            raise res
        self.busy, self.n_sweeps, self.last_fails = False, self.n_sweeps + 1, res[2]
        return res

    def close(self):
        """Let a sweep in flight finish, then end the child process."""
        if self.busy:
            self.done.get()
            self.busy = False
        self.todo.put(None)
        self.proc.join(timeout=60)
        if self.proc.is_alive():
            self.proc.terminate()


# ---------------------------------------------------------------- entry
def run(cfg: Config):
    layout = cfg.layout
    assert layout != "1GPU", "the 1GPU layout runs in single_gpu.py"
    probing = cfg.eprobe_share > 0
    prober = None
    # TRACK LAYOUT, XMIMIC_PROBER_PROC=1: ALP / AWLP run their prober as a PROCESS on the layout's last GPU (the form that AL
    # and AWL use on a shared card) instead of a thread of the trainer. MEASURED on H200: with the prober thread, 6 of 6
    # runs with flat consts died in a Warp graph capture of the actor at the prober's first sweep (CUDA error 904 / 901).
    # A prober process shares no CUDA context, no Warp graph cache, no callback lock and no GIL with the trainer.
    prober_proc = os.environ.get("XMIMIC_PROBER_PROC", "0") == "1" and layout in ("ALP", "AWLP")
    # TRACK LAYOUT generation 10, XMIMIC_PROBER_THREAD=1 (layout AWLL): the prober is a THREAD of the trainer on the GPU
    # --prober_gpu, as upstream ALP / AWLP have it on their own card. No prober process, so no CUDA MPS daemon (MEASURED
    # generation 8: the daemon costs the trainer 2.8 to 4.6 percent, and the policy dispatch is 6.6 against 4.3 ms). With
    # NablaEngine physics there is no Warp graph capture in the loop (the crash of the thread prober was in a capture).
    prober_thr = os.environ.get("XMIMIC_PROBER_THREAD", "0") == "1" and layout == "AWLL"
    if probing and prober_proc:
        _dm = [int(x) for x in os.environ.get("XMIMIC_DEV_MAP", "").split(",") if x != ""]
        if _dm or os.environ.get("XMIMIC_CRIT_DEV", "") != "":  # the prober shares a card with a trainer role: leave memory for it
            os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = os.environ.get("XMIMIC_TRAINER_MEM_FRACTION", "0.8")
        prober = ProberProcess(cfg, gpu=_dm[cfg.gpus - 1] if _dm else cfg.gpus - 1, packed=True)  # else a card of its own
    elif probing and layout in ("FP1", "AL", "AWL", "AWLL") and not prober_thr:  # start the prober process first: it builds and compiles while we do
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = os.environ.get("XMIMIC_TRAINER_MEM_FRACTION", "0.8")  # room for it
        gpu = cfg.prober_gpu if cfg.prober_gpu >= 0 else (0 if layout == "FP1" else 1)
        prober = ProberProcess(cfg, gpu=gpu, packed=layout != "FP1")
    devs = jax.devices()
    patch_cross_node_jax_cache()
    # TRACK LAYOUT, XMIMIC_DEV_MAP="a,w,l,p" (a test): the GPU index of each role of AWL / AWLP (actor, world-model learner,
    # policy learner, prober). Roles may share a GPU, for example "0,0,1,1" runs AWLP's four roles on two cards.
    dev_map = [int(x) for x in os.environ.get("XMIMIC_DEV_MAP", "").split(",") if x != ""]
    n_need = max(dev_map) + 1 if dev_map else cfg.gpus
    assert len(devs) >= n_need, f"layout {layout} needs {n_need} GPUs, found {len(devs)}"
    os.makedirs(cfg.log_dir, exist_ok=True)
    env_rec = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("XM_", "XMIMIC_", "XMK_", "XLA_")) or k == "CUDA_VISIBLE_DEVICES"}
    meta = {**dataclasses.asdict(cfg), "gpus": cfg.gpus, "_env": env_rec}
    write_json(os.path.join(cfg.log_dir, "args.json"), meta)
    t_proc = time.time()
    with jax.default_device(devs[0]):
        xm = trainer_class(cfg)(cfg, probes=False)  # probe sweeps, if any, run on a prober
        consts, carry = xm.init(jax.random.PRNGKey(cfg.seed))
    if probing and prober_thr:
        prober = Prober(xm, devs[cfg.prober_gpu if cfg.prober_gpu >= 0 else 0], jax.random.PRNGKey(cfg.seed + 99), make_unpack(carry["avg"]))
        print(f"XMIMIC_PROBER_THREAD=1: the prober is a thread of the trainer on GPU {cfg.prober_gpu if cfg.prober_gpu >= 0 else 0}", flush=True)
    elif probing and layout in ("FP", "ALP", "AWLP") and not prober_proc:  # a prober GPU: the last one of the layout
        unpack_snap = make_unflat(carry["avg"]) if layout == "FP" else make_unpack(carry["avg"])
        prober = Prober(xm, devs[dev_map[cfg.gpus - 1] if dev_map else cfg.gpus - 1], jax.random.PRNGKey(cfg.seed + 99), unpack_snap)

    owed = [False]  # PROBE track, --eprobe_catchup 1: a due sweep waits for the busy prober

    def prober_hand_off(it_done, snapshot, set_into, span=1):
        """After iteration ``it_done``, the last of ``span`` iterations since the previous call: apply a finished sweep, and
        start the next one if one fell due in those iterations (every eprobe_every from eprobe_start; a sweep that falls
        due while the prober is still busy is skipped). Returns the log columns."""
        if prober is None:
            return None
        res = prober.poll()
        if res is not None and res[1]:
            set_into(res[0])
        due = any(t >= cfg.eprobe_start and t % cfg.eprobe_every == 0 for t in range(it_done - span + 1, it_done + 1))
        if cfg.eprobe_catchup:  # PROBE track: a sweep that fell due while the prober was busy waits for it (not skipped)
            due = due or owed[0]
            owed[0] = due and not prober.idle()
        if prober.idle() and due:
            prober.start(snapshot)
        return {"probe_sweeps": prober.n_sweeps, "probe_fails": prober.last_fails}

    def set_focus(state, fq):
        """The prober's focus distribution into the reset sampler (fresh committed arrays: the compiled program is reused)."""
        env = state["env"]
        return {**state, "env": {**env, "focus_q": jax.device_put(fq, env["focus_q"].sharding),
                                 "focus_share": jax.device_put(np.float32(cfg.eprobe_share), env["focus_share"].sharding)}}  # fmt: skip

    ctx = dict(cfg=cfg, xm=xm, consts=consts, carry=carry, devs=devs, prober=prober, hand_off=prober_hand_off,
               set_focus=set_focus, meta=meta, extra_cols=("probe_sweeps", "probe_fails") if prober is not None else (),
               t_proc=t_proc)  # fmt: skip
    del carry
    if layout in ("FP", "FP1"):
        _run_fp(**ctx)
    elif layout in ("AL", "ALP"):
        _run_al(**ctx)
    else:
        _run_awl(**ctx)


def _setup_line(cfg, devs, compile_s, t_proc, t_c, prober, xm):
    print(f"setup {t_c - t_proc:.1f} s | layout {cfg.layout}: {devs[:cfg.gpus]} | aot compile {compile_s:.1f} s (excluded from the "
          f"training clock)" + (f" | prober: {xm.P} probe worlds" if prober is not None else ""), flush=True)
    write_json(os.path.join(cfg.log_dir, "compile.json"), {"compile_s": compile_s})


def _finish(prober, t0, it):
    print(f"done: {it} iterations in {(time.time() - t0) / 60:.2f} min", flush=True)
    if prober is not None:
        prober.close()


def _policy_learner(xm):
    """The policy learner's iteration (AL, ALP, AWL without critic offload): BPTT on the actor's batch of the previous
    iteration with the world model it sent, then the policy EMA and the critic."""

    def learner(consts, cL, msg):
        it = cL["it"]
        itf = it.astype(jnp.float32)
        lr = xm.lr_at(itf)
        pi_lr = lr * xm.pi_mult(itf, msg["decay_at"].astype(jnp.float32))
        key, k_p = jax.random.split(cL["key"])
        tmp = {**cL, "key": key, "wm": msg["wm"], "wm_b": msg["wm_b"], "pi_b": msg["pi_b"]}
        tmp, pstats = xm.policy_update(consts, tmp, k_p, xm.critic_lr(lr), pi_lr, batch=msg["batch"])
        out = {k: tmp[k] for k in cL}
        out["it"] = it + 1
        return out, pack(tmp["pi"]), pack(tmp["avg"]), {**pstats, "lr": lr, "pi_lr": pi_lr, "nonfinite": tmp["nonfinite"].astype(jnp.float32)}

    return learner


def _stack(acc):
    return jax.tree.map(lambda *x: jnp.stack(x), *acc)  # on each leaf's device


# ---------------------------------------------------------------- FP, FP1: the 1GPU trainer and a prober
def _run_fp(cfg, xm, consts, carry, devs, prober, hand_off, set_focus, meta, extra_cols, t_proc):
    t_c = time.time()
    warm = xm.make_warmup(cfg.warmup_steps)
    carry_aval = jax.eval_shape(warm, consts, carry)[0]
    jobs = [warm.lower(consts, carry).compile, xm.make_chunk(FP_CHUNK).lower(consts, carry_aval).compile]
    if prober is not None:
        jobs.append(prober.compile_job(jax.eval_shape(flat32, carry["avg"])))
    warm_c, chunk_c = compile_all(jobs)[:2]
    _setup_line(cfg, devs, time.time() - t_c, t_proc, t_c, prober, xm)

    freeze_gc()
    t0 = time.time()
    carry, _ = warm_c(consts, carry)
    jax.block_until_ready(carry)
    log = RunLog(xm, cfg, t0, carry["avg"], meta, extra_cols)
    state = {"carry": carry, "it": 0}
    del carry

    def dispatch():
        state["carry"], st, avg_flat = chunk_c(consts, state["carry"])
        state["it"] += FP_CHUNK
        return state["it"], st, avg_flat

    def on_done(it_done, avg_flat):  # program it_done is finished: its averaged policy is the snapshot of a sweep starting now
        return hand_off(it_done, avg_flat, lambda fq: state.update(carry=set_focus(state["carry"], fq)), span=FP_CHUNK)

    _finish(prober, t0, run_pipelined(dispatch, log, cfg.iterations, cfg.max_minutes, on_done))


# ---------------------------------------------------------------- AL, ALP: actor | policy learner (| prober)
def _run_al(cfg, xm, consts, carry, devs, prober, hand_off, set_focus, meta, extra_cols, t_proc):
    n_tail = int(os.environ.get("XMIMIC_AL_WM_TAIL", "0"))
    if n_tail > 0:  # TRACK LAYOUT: the last n_tail world-model updates run on the learner's GPU
        return _run_al_split(cfg, xm, consts, carry, devs, prober, hand_off, set_focus, meta, extra_cols, t_proc, n_tail)
    devA, devL = devs[0], devs[1]
    unpack_pi = make_unpack(carry["pi"])
    learner = _policy_learner(xm)

    def actor(consts, cA, pi_pk, n):
        """Actor iteration: ``n`` collection steps (static, from StepCounts) with the policy ``pi_pk`` of the previous
        learner iteration, the LR-decay trigger, the world-model updates, and the next imagination batch."""
        it = cA["it"]
        lr = xm.lr_at(it.astype(jnp.float32))
        key, k_c, k_w, _, k_b = jax.random.split(cA["key"], 5)
        acc = cA["step_acc"] + 1.0 / cfg.utd
        n_dev = jnp.floor(acc).astype(jnp.int32)
        tmp = {**cA, "key": key, "step_acc": acc - n, "pi": unpack_pi(pi_pk)}
        tmp, cstats = xm.collect(consts, tmp, k_c, n)
        tmp = xm.decay_tick(tmp, it, cstats)  # the LR-decay trigger needs the collection stats: decided here, sent along
        tmp, wstats = xm.wm_updates(tmp, k_w, xm.wm_lr(lr, it))
        msg = {"batch": xm.sample_policy_batch(consts, tmp["buf"], k_b), "wm": tmp["wm"], "wm_b": tmp["wm_b"], "pi_b": tmp["pi_b"],
               "decay_at": tmp["decay_at"] + 0}  # fmt: skip
        out = {k: tmp[k] for k in cA}
        out["it"] = it + 1
        stats = {"wm": wstats["wm"][-1], "wm8": wstats["wm8"][-1], "n_coll": jnp.asarray(n, jnp.float32), **cstats,
                 "sim_steps": tmp["sim_steps"], "decay_at": tmp["decay_at"].astype(jnp.float32),
                 "n_mismatch": (n_dev != n).astype(jnp.float32)}  # fmt: skip
        return out, msg, stats

    t_c = time.time()
    cA = {k: carry[k] for k in ACTOR_KEYS}
    cA["key"], cA["it"] = carry["key"], carry["it"]
    cL = jax.device_put({**{k: carry[k] for k in LEARNER_KEYS}, "key": jax.random.fold_in(carry["key"], 7), "it": carry["it"]}, devL)
    consts_L = jax.device_put({"motion": consts["motion"]}, devL)
    pi_w = jax.device_put(jax.jit(pack)(cL["pi"]), devA)
    warm_in = {**cA, "pi": unpack_pi(pi_w)}
    sched = StepCounts(cfg.utd, float(jax.device_get(cA["step_acc"])))  # the warm-up does not touch step_acc
    # TRACK LAYOUT generation 7 (MACH, the switches of _run_awl in the published two-card loop): XMIMIC_FLAT_CONSTS=1 = the
    # actor program takes the leaves of ``consts`` as a flat tuple (the Python flatten of the MJX model costs 3.8 ms per
    # call). XMIMIC_ACTOR_HOLD=K = the actor thread keeps the buffers of its last K iterations, so the buffer addresses
    # repeat and MuJoCo Warp finds its stored CUDA graph instead of capturing a new one (about 9 ms of host time each).
    flat_c = os.environ.get("XMIMIC_FLAT_CONSTS", "0") == "1"
    a_hold, ring = int(os.environ.get("XMIMIC_ACTOR_HOLD", "0")), []
    consts_A, actor_fn = consts, actor
    if flat_c:
        _c_leaves, _c_def = jax.tree.flatten(consts)
        consts_A = tuple(_c_leaves)

        def actor_fn(c_leaves, cA, pi_pk, n, _f=actor):
            return _f(jax.tree.unflatten(_c_def, c_leaves), cA, pi_pk, n)

        actor_fn.__name__ = actor.__name__
    actor_j = jax.jit(actor_fn, static_argnums=(3,), donate_argnums=(1,))
    msg_aval = jax.eval_shape(partial(actor, n=sched.counts[0]), consts, cA, pi_w)[1]
    jobs = [xm.make_warmup(cfg.warmup_steps).lower(consts, warm_in).compile]
    jobs += [actor_j.lower(consts_A, cA, pi_w, n).compile for n in sched.counts]
    jobs.append(partial(jax.jit(learner, donate_argnums=(1,)).lower(consts_L, cL, sds(msg_aval, devL)).compile, **learner_options(cfg)))
    if prober is not None:
        jobs.append(prober.compile_job(jax.eval_shape(pack, cL["avg"])))
    out = compile_all(jobs)
    warm_c, actor_c, learner_c = out[0], dict(zip(sched.counts, out[1:])), out[1 + len(sched.counts)]
    flat_j = jax.jit(flat32)
    avg_template = carry["avg"]
    del carry
    _setup_line(cfg, devs, time.time() - t_c, t_proc, t_c, prober, xm)

    log = None
    if cfg.clock_prime >= 1:  # PROBE track (as _run_awl): set-up work that upstream runs inside the clock, the run log and
        t_p = time.time()     # the compile of the small flat program
        log = RunLog(xm, cfg, t_p, avg_template, meta, extra_cols, motion_dev=(consts_L["motion"], devL))
        flat_j = flat_j.lower(cL["avg"]).compile()
        if cfg.clock_prime >= 2:  # first-call work of the warm-up program on a copy of its input (it donates its input):
            scratch = warm_c(consts, jax.tree.map(jnp.copy, warm_in))  # kernel loads and the first graph capture
            jax.block_until_ready(scratch)
            del scratch
        print(f"clock prime {cfg.clock_prime}: {time.time() - t_p:.1f} s (excluded from the training clock)", flush=True)
        write_json(os.path.join(cfg.log_dir, "prime.json"), {"prime_s": time.time() - t_p, "clock_prime": cfg.clock_prime})
    # PROBE track: XMIMIC_STATS_HOST=1 as in _run_awl (NATIVE_01). The statistics of an iteration are fetched to the host one
    # iteration later, so the log line stacks numpy rows and no longer runs about 1,300 small programs on the learner card.
    st_host, n_h = os.environ.get("XMIMIC_STATS_HOST", "0") == "1", [0]
    print(f"statistics fetched to the host one iteration late: {st_host}", flush=True)
    freeze_gc()
    t0 = time.time()
    if os.environ.get("XMIMIC_LOG_BG", "0") in ("1", "2") and cfg.clock_prime == 0:  # PROBE track: see _bg_compile
        flat_j = _bg_compile(flat_j, sds(avg_template, devL), name="flat")
    warm_out, _ = warm_c(consts, warm_in)
    cA = {k: warm_out[k] for k in cA}
    cA, msg, _ = actor_c[sched.next()](consts_A, cA, pi_w)  # actor iteration 0; the learner runs one iteration behind
    msg = jax.device_put(msg, devL)
    if log is None:
        log = RunLog(xm, cfg, t0, avg_template, meta, extra_cols, motion_dev=(consts_L["motion"], devL))
    else:
        log.t0, log.t_log = t0, time.time()

    # The actor runs in its own thread, and only this thread touches the actor's GPU: MuJoCo Warp re-captures its CUDA
    # graphs when buffer addresses change, and an operation on that GPU from another thread during a capture invalidates
    # it. The main thread runs the learner, the transfers to it and the bookkeeping.
    q_pi, q_msg, q_focus = queue.Queue(), queue.Queue(), queue.Queue()
    actor_state = {"cA": cA, "error": None}

    def actor_loop():
        try:
            while True:
                pi_in = q_pi.get()
                if pi_in is None:
                    return
                while not q_focus.empty():
                    actor_state["cA"] = set_focus(actor_state["cA"], q_focus.get())
                pi_dev = jax.device_put(pi_in, devA)
                actor_state["cA"], msg_new, sA = actor_c[sched.next()](consts_A, actor_state["cA"], pi_dev)
                q_msg.put((jax.device_put(msg_new, devL), jax.device_put(sA, devL)))
                if a_hold:  # the only place where the actor-side buffers of an iteration are freed
                    ring.append((pi_in, pi_dev, msg_new, sA))
                    if len(ring) > a_hold:
                        ring.pop(0)
        except Exception as e:  # noqa: BLE001  (re-raised by the main loop)
            actor_state["error"] = e
            q_msg.put(None)

    th = threading.Thread(target=actor_loop, daemon=True)
    th.start()
    q_pi.put(pi_w)  # actor iteration 1 acts with the initial policy; the learner runs one iteration behind
    it, acc, pending, stop = 0, [], None, False
    prev_sL, n_mismatch = None, 0.0
    while it < cfg.iterations and not stop:
        cL, pi_new, avg_new, sL = learner_c(consts_L, cL, msg)  # on actor iteration it-1's message
        if it + 1 < cfg.iterations:
            q_pi.put(pi_new)  # actor iteration it+1 acts with this update's policy (the actor thread copies it over)
        res = q_msg.get()  # actor iteration it
        if res is None:
            raise actor_state["error"]
        msg, sA = res
        acc.append({**sA, **sL})
        it += 1
        if pending is not None:  # the previous log interval, now that this iteration is queued behind it
            if log.add(*pending[:3], extra=pending[3]) >= cfg.max_minutes > 0:
                print(f"time budget {cfg.max_minutes} min reached at it {pending[0]}", flush=True)
                stop = True
            pending = None
        extra = hand_off(it, avg_new, q_focus.put)
        if it % cfg.log_every == 0 or it >= cfg.iterations or stop:
            if st_host:  # all on the host (this waits for the iteration's programs once per log line)
                for i_ in range(n_h[0], len(acc)):
                    acc[i_] = jax.device_get(acc[i_])
                stk = jax.tree.map(lambda *x: np.stack(x), *acc)
            else:
                stk = _stack(acc)
            pending = (it, stk, flat_j(cL["avg"]), extra)  # queued before the next learner call donates cL
            log.submitted(it, pending[1])
            n_mismatch = n_mismatch + (float(np.sum(pending[1]["n_mismatch"])) if st_host else jnp.sum(pending[1]["n_mismatch"]))
            acc, n_h[0] = [], 0
        if prev_sL is not None:  # run-ahead limit: the learner has finished the previous iteration
            jax.block_until_ready(prev_sL)
        prev_sL = sL["pi"]
        if st_host and len(acc) > 1:  # the statistics of the iteration before this one: computed by now, off the cards
            for i_ in range(n_h[0], len(acc) - 1):
                acc[i_] = jax.device_get(acc[i_])
            n_h[0] = len(acc) - 1
    q_pi.put(None)
    th.join()
    if pending is not None:
        log.add(*pending[:3], extra=pending[3])
    log.close()
    _finish(prober, t0, it)
    print(f"collection counts: host schedule != device step_acc in {int(n_mismatch)} iterations", flush=True)


# ---------------------------------------------------------------- AL with the world-model updates split over the two GPUs
def _run_al_split(cfg, xm, consts, carry, devs, prober, hand_off, set_focus, meta, extra_cols, t_proc, n_tail):
    """TRACK LAYOUT (generation 6), XMIMIC_AL_WM_TAIL=t: layout AL with the LAST t of the iteration's world-model updates on
    the learner's GPU. In AL the actor's GPU carries collection + all world-model updates and bounds the period on H200
    (about 40 ms against 29 ms on the learner's GPU). Here the actor's GPU runs two programs per iteration: (1) collection,
    the LR-decay trigger, the windows of ALL world-model updates and the imagination batch, (2) the first wm_batches - t
    updates on the world model that the learner's GPU returned. The learner's GPU runs (3) the last t updates on the
    windows that the actor sampled, sends the world model and its optimizer state back, and (4) the unchanged policy
    learner. Same algorithm as AL: the same keys, windows, update order and staleness (the policy update sees the world
    model after all updates of the actor's iteration, the actor acts with the same policy as in AL). Label MACH.
    XMIMIC_AL_SPLIT_CHECK=1 compares the split chain with xm.wm_updates on the same inputs before the loop."""
    from .fast import keyed_map

    assert hasattr(xm, "wm_update_presampled"), "XMIMIC_AL_WM_TAIL needs the fast learner"
    assert 0 < n_tail < cfg.wm_batches, "XMIMIC_AL_WM_TAIL: 1 .. wm_batches - 1"
    devA, devL = devs[0], devs[1]
    n_head = cfg.wm_batches - n_tail
    f32 = jnp.float32
    unpack_pi = make_unpack(carry["pi"])
    learner = _policy_learner(xm)
    WM_KEYS = ("wm", "opt_wm")
    fresh = lambda t: jax.tree.map(lambda x: x + 0, t)  # noqa: E731  (a message must not alias a donated carry)

    def collect(consts, cA, pi_pk, n):
        it = cA["it"]
        lr = xm.wm_lr(xm.lr_at(it.astype(f32)), it)  # the world-model rate of the chain (head and tail), as _run_al's xm.wm_updates(.., xm.wm_lr(lr, it))
        key, k_c, k_w, _, k_b = jax.random.split(cA["key"], 5)  # the keys of _run_al's actor
        acc = cA["step_acc"] + 1.0 / cfg.utd
        n_dev = jnp.floor(acc).astype(jnp.int32)
        tmp = {**cA, "key": key, "step_acc": acc - n, "pi": unpack_pi(pi_pk)}
        tmp, cstats = xm.collect(consts, tmp, k_c, n)
        tmp = xm.decay_tick(tmp, it, cstats)
        W = keyed_map(lambda k: xm.sample_wm_batch(tmp["buf"], k), jax.random.split(k_w, cfg.wm_batches))  # as xm.wm_updates
        wm_b = fresh(tmp["wm_b"])
        msg = {"batch": xm.sample_policy_batch(consts, tmp["buf"], k_b), "wm_b": wm_b, "pi_b": fresh(tmp["pi_b"]),
               "decay_at": tmp["decay_at"] + 0, "W": jax.tree.map(lambda x: x[n_head:], W), "lr": lr}  # fmt: skip
        out = {k: tmp[k] for k in cA}
        out["it"] = it + 1
        stats = {"n_coll": jnp.asarray(n, f32), **cstats, "sim_steps": tmp["sim_steps"], "decay_at": tmp["decay_at"].astype(f32),
                 "n_mismatch": (n_dev != n).astype(f32)}  # fmt: skip
        return out, {"W": jax.tree.map(lambda x: x[:n_head], W), "wm_b": fresh(wm_b), "lr": lr + 0}, msg, stats

    def wm_chain(cWm, W, wm_b, lr):
        PRE = jax.vmap(lambda w: xm._wm_targets(w, wm_b))(W)
        cr, ws = jax.lax.scan(lambda cr, wp: xm.wm_update_presampled(cr, wp[0], wp[1], lr), {**cWm, "wm_b": wm_b}, (W, PRE))
        return {k: cr[k] for k in WM_KEYS}, ws

    def head(cWm, hw):  # actor GPU, program 2
        return wm_chain(cWm, hw["W"], hw["wm_b"], hw["lr"])[0]

    def tail(cWm, W, wm_b, lr):  # learner GPU, before the policy learner
        out, ws = wm_chain(cWm, W, wm_b, lr)
        return out, {"wm": ws["wm"][-1], "wm8": ws["wm8"][-1]}

    def l_msg(msg, wm_fin):
        return {"batch": msg["batch"], "wm": wm_fin["wm"], "wm_b": msg["wm_b"], "pi_b": msg["pi_b"], "decay_at": msg["decay_at"]}

    t_c = time.time()
    cA = {k: carry[k] for k in ACTOR_KEYS if k not in WM_KEYS}
    cA["key"], cA["it"] = carry["key"], carry["it"]
    wm0 = {k: carry[k] for k in WM_KEYS}
    cL = jax.device_put({**{k: carry[k] for k in LEARNER_KEYS}, "key": jax.random.fold_in(carry["key"], 7), "it": carry["it"]}, devL)
    consts_L = jax.device_put({"motion": consts["motion"]}, devL)
    pi_w = jax.device_put(jax.jit(pack)(cL["pi"]), devA)
    warm_in = {**cA, "pi": unpack_pi(pi_w)}
    sched = StepCounts(cfg.utd, float(jax.device_get(cA["step_acc"])))
    flat_c = os.environ.get("XMIMIC_FLAT_CONSTS", "0") == "1"  # see _run_awl
    consts_A, collect_fn = consts, collect
    if flat_c:
        _c_leaves, _c_def = jax.tree.flatten(consts)
        consts_A = tuple(_c_leaves)

        def collect_fn(c_leaves, cA, pi_pk, n, _f=collect):
            return _f(jax.tree.unflatten(_c_def, c_leaves), cA, pi_pk, n)

        collect_fn.__name__ = collect.__name__
    collect_j = jax.jit(collect_fn, static_argnums=(3,), donate_argnums=(1,))
    _, hw_aval, msg_aval, _ = jax.eval_shape(partial(collect, n=sched.counts[0]), consts, cA, pi_w)
    wm_aval = jax.eval_shape(lambda t: t, wm0)
    lopts = learner_options(cfg)
    jobs = [xm.make_warmup(cfg.warmup_steps).lower(consts, warm_in).compile]
    jobs += [collect_j.lower(consts_A, cA, pi_w, n).compile for n in sched.counts]
    jobs.append(partial(jax.jit(head).lower(wm0, sds(hw_aval, devA)).compile, **lopts))
    jobs.append(partial(jax.jit(tail).lower(sds(wm_aval, devL), sds(msg_aval["W"], devL), sds(msg_aval["wm_b"], devL),
                                            sds(msg_aval["lr"], devL)).compile, **lopts))  # fmt: skip
    jobs.append(partial(jax.jit(learner, donate_argnums=(1,)).lower(consts_L, cL, sds(l_msg(msg_aval, wm_aval), devL)).compile, **lopts))
    if prober is not None:
        jobs.append(prober.compile_job(jax.eval_shape(pack, cL["avg"])))
    out = compile_all(jobs)
    k = len(sched.counts)
    warm_c, coll_c, head_c, tail_c, learner_c = out[0], dict(zip(sched.counts, out[1 : 1 + k])), out[1 + k], out[2 + k], out[3 + k]
    flat_j = jax.jit(flat32)
    avg_template = carry["avg"]
    del carry
    _setup_line(cfg, devs, time.time() - t_c, t_proc, t_c, prober, xm)
    print(f"AL with a split world-model chain: {n_head} updates on the actor GPU, {n_tail} on the learner GPU", flush=True)

    freeze_gc()
    t0 = time.time()
    warm_out, _ = warm_c(consts, warm_in)
    cA = {k: warm_out[k] for k in cA}

    if os.environ.get("XMIMIC_AL_SPLIT_CHECK") == "1":  # the split chain against xm.wm_updates, same inputs, both on real data
        def ref(buf, wm_b, cWm, k_w, lr):
            cr, ws = xm.wm_updates({"buf": buf, "wm_b": wm_b, **cWm}, k_w, lr)
            W = keyed_map(lambda k: xm.sample_wm_batch(buf, k), jax.random.split(k_w, cfg.wm_batches))
            return {k: cr[k] for k in WM_KEYS}, ws, W

        k_w, lr_ = jax.random.PRNGKey(123), xm.lr_at(jnp.zeros((), f32))
        ref_j = jax.jit(ref)
        r_wm, r_ws, W_ = ref_j(cA["buf"], cA["wm_b"], wm0, k_w, lr_)
        h_ = head_c(wm0, {"W": jax.tree.map(lambda x: x[:n_head], W_), "wm_b": cA["wm_b"], "lr": lr_})
        t_, t_ws = tail_c(jax.device_put(h_, devL), jax.device_put(jax.tree.map(lambda x: x[n_head:], W_), devL),
                          jax.device_put(cA["wm_b"], devL), jax.device_put(lr_, devL))  # fmt: skip
        r2_wm, _, _ = ref_j(cA["buf"], cA["wm_b"], wm0, k_w, lr_)  # the unsplit chain a second time: its own repeat error
        w0_, a_, a2_, b_ = (jax.device_get(x) for x in (wm0, r_wm, r2_wm, t_))

        def rel(x, y, z):  # relative L2 error of the change (y - x) against (z - x), over the float leaves
            num = den = 0.0
            for u, v, w in zip(jax.tree.leaves(x), jax.tree.leaves(y), jax.tree.leaves(z)):
                if np.issubdtype(np.asarray(u).dtype, np.integer):
                    continue
                u, v, w = (np.asarray(q).astype(np.float64) for q in (u, v, w))
                num += float(((v - u - (w - u)) ** 2).sum())
                den += float(((w - u) ** 2).sum())
            return (num / max(den, 1e-300)) ** 0.5

        la, lb = jax.tree.leaves(a_), jax.tree.leaves(b_)
        n_eq = sum(int(np.array_equal(x, y)) for x, y in zip(la, lb))
        n_rep = sum(int(np.array_equal(x, y)) for x, y in zip(la, jax.tree.leaves(a2_)))
        print(f"AL_SPLIT_CHECK ({n_head} + {n_tail} updates on real data after the warm-up): relative L2 error of the CHANGE made by the "
              f"{cfg.wm_batches} updates, split chain against xm.wm_updates: world model {rel(w0_['wm'], b_['wm'], a_['wm']):.3e}, optimizer state "
              f"{rel(w0_['opt_wm'], b_['opt_wm'], a_['opt_wm']):.3e} | xm.wm_updates against its own repeat: world model "
              f"{rel(w0_['wm'], a2_['wm'], a_['wm']):.3e}, optimizer state {rel(w0_['opt_wm'], a2_['opt_wm'], a_['opt_wm']):.3e} | leaves bitwise "
              f"equal: split {n_eq} of {len(la)}, repeat {n_rep} of {len(la)} | last loss unsplit {float(r_ws['wm'][-1]):.8f} split "
              f"{float(jax.device_get(t_ws['wm'])):.8f}, wm8 {float(r_ws['wm8'][-1]):.8f} / {float(jax.device_get(t_ws['wm8'])):.8f}", flush=True)  # fmt: skip

    cA, hw, msg0, _ = coll_c[sched.next()](consts_A, cA, pi_w)  # actor iteration 0
    msg = jax.device_put({**msg0, "wm_in": head_c(wm0, hw)}, devL)
    log = RunLog(xm, cfg, t0, avg_template, meta, extra_cols)

    q_pi, q_wm, q_msg, q_focus = queue.Queue(), queue.Queue(), queue.Queue(), queue.Queue()
    actor_state = {"cA": cA, "error": None}
    a_hold, ring = int(os.environ.get("XMIMIC_ACTOR_HOLD", "0")), []  # see _run_awl
    # TRACK LAYOUT generation 7, XMIMIC_AL_PACK=1 (MACH, bits kept by pack3 / make_unpack3): MEASURED on H200, the actor
    # thread of the split layout is the period, because its hand-over call blocks 23 to 26 ms (a copy of SMALL leaves does
    # not return before the producing programs are done). One packed message returns at once, so the next collection is
    # dispatched while the card still works. The pack runs on the actor's GPU, the unpack on the learner's GPU.
    pk2, pk_fn = os.environ.get("XMIMIC_AL_PACK", "0") == "1", []
    host_a = {k: [] for k in ("idle", "coll", "wait_wm", "head", "put")}
    n_cap = [0, 0.0]
    try:  # count the Warp graph captures as _run_awl does
        import warp as wp

        if not hasattr(wp.ScopedCapture, "_xm_enter"):
            wp.ScopedCapture._xm_enter, wp.ScopedCapture._xm_exit, wp.ScopedCapture._xm_count = wp.ScopedCapture.__enter__, wp.ScopedCapture.__exit__, n_cap

            def _enter(self):
                wp.ScopedCapture._xm_count[0] += 1
                self._xm_t0 = time.perf_counter()
                return wp.ScopedCapture._xm_enter(self)

            def _exit(self, *a):
                r = wp.ScopedCapture._xm_exit(self, *a)
                wp.ScopedCapture._xm_count[1] += time.perf_counter() - self._xm_t0
                return r

            wp.ScopedCapture.__enter__, wp.ScopedCapture.__exit__ = _enter, _exit
        else:
            n_cap = wp.ScopedCapture._xm_count
    except Exception as e:  # noqa: BLE001
        print(f"capture counter off: {e!r}", flush=True)
    cap0 = n_cap[0]

    def actor_loop():
        pca = time.perf_counter
        try:
            while True:
                a0 = pca()
                pi_in = q_pi.get()
                if pi_in is None:
                    return
                a1 = pca()
                while not q_focus.empty():
                    actor_state["cA"] = set_focus(actor_state["cA"], q_focus.get())
                pi_dev = jax.device_put(pi_in, devA)
                actor_state["cA"], hw, msg0, sA = coll_c[sched.next()](consts_A, actor_state["cA"], pi_dev)
                a2 = pca()
                wm_in = q_wm.get()  # the world model after the learner GPU's tail of the last iteration
                if wm_in is None:
                    return
                a3 = pca()
                wm_dev = jax.device_put(wm_in, devA)
                wm_h = head_c(wm_dev, hw)
                a4 = pca()
                pkd = None
                if pk2:  # XMIMIC_AL_PACK=1: one packed message (three flat vectors) instead of about 40 leaf copies
                    m_ = ({**msg0, "wm_in": wm_h}, sA)
                    if not pk_fn:
                        pk_fn.append(jax.jit(pack3))
                        pk_fn.append(jax.jit(make_unpack3(jax.eval_shape(lambda t: t, m_))))
                    pkd = pk_fn[0](m_)
                    q_msg.put(pk_fn[1](jax.device_put(pkd, devL)))
                else:
                    q_msg.put((jax.device_put({**msg0, "wm_in": wm_h}, devL), jax.device_put(sA, devL)))
                if a_hold:
                    ring.append((pi_in, pi_dev, wm_in, wm_dev, hw, msg0, wm_h, sA, pkd))
                    if len(ring) > a_hold:
                        ring.pop(0)
                for k_, v_ in zip(host_a, (a1 - a0, a2 - a1, a3 - a2, a4 - a3, pca() - a4)):
                    host_a[k_].append(v_)
        except Exception as e:  # noqa: BLE001  (re-raised by the main loop)
            actor_state["error"] = e
            q_msg.put(None)

    th = threading.Thread(target=actor_loop, daemon=True)
    th.start()
    q_pi.put(pi_w)
    it, acc, pending, stop = 0, [], None, False
    prev_sL, n_mismatch = None, 0.0
    host = {k: [] for k in ("tail", "pol", "wait_actor", "rest", "wait_pol")}
    pc = time.perf_counter
    while it < cfg.iterations and not stop:
        t1 = pc()
        wm_fin, sW = tail_c(msg["wm_in"], msg["W"], msg["wm_b"], msg["lr"])  # the last updates of the actor iteration behind msg
        q_wm.put(wm_fin)  # the actor thread copies it over for the head of its running iteration
        t2 = pc()
        cL, pi_new, avg_new, sL = learner_c(consts_L, cL, l_msg(msg, wm_fin))
        if it + 1 < cfg.iterations:
            q_pi.put(pi_new)
        t3 = pc()
        res = q_msg.get()
        if res is None:
            raise actor_state["error"]
        msg, sA = res
        t4 = pc()
        acc.append({**sA, **sW, **sL})
        it += 1
        if pending is not None:
            if log.add(*pending[:3], extra=pending[3]) >= cfg.max_minutes > 0:
                print(f"time budget {cfg.max_minutes} min reached at it {pending[0]}", flush=True)
                stop = True
            pending = None
        extra = hand_off(it, avg_new, q_focus.put)
        if it % cfg.log_every == 0 or it >= cfg.iterations or stop:
            pending = (it, _stack(acc), flat_j(cL["avg"]), extra)
            log.submitted(it, pending[1])
            n_mismatch = n_mismatch + jnp.sum(pending[1]["n_mismatch"])
            acc = []
        t5 = pc()
        if prev_sL is not None:
            jax.block_until_ready(prev_sL)
        prev_sL = sL["pi"]
        for k_, v_ in zip(host, (t2 - t1, t3 - t2, t4 - t3, t5 - t4, pc() - t5)):
            host[k_].append(v_)
    q_wm.put(None)
    q_pi.put(None)
    th.join()
    if pending is not None:
        log.add(*pending[:3], extra=pending[3])
    log.close()
    _finish(prober, t0, it)
    print(f"collection counts: host schedule != device step_acc in {int(n_mismatch)} iterations", flush=True)
    print(f"warp graph captures in the loop: {n_cap[0] - cap0} (before it: {cap0})", flush=True)
    print("main-thread ms per iteration (median / mean): " + ", ".join(
        f"{k_} {1e3 * float(np.median(v_)):.2f} / {1e3 * float(np.mean(v_)):.2f}" for k_, v_ in host.items()), flush=True)
    print("actor-thread ms per iteration (median / mean): " + ", ".join(
        f"{k_} {1e3 * float(np.median(v_)):.2f} / {1e3 * float(np.mean(v_)):.2f}" for k_, v_ in host_a.items() if v_), flush=True)


# ---------------------------------------------------------------- AWL, AWLP: actor | world-model learner | policy learner (| prober)
def _run_awl(cfg, xm, consts, carry, devs, prober, hand_off, set_focus, meta, extra_cols, t_proc):
    """Iteration i: the actor collects with policy i-1 and samples the imagination batch; the world-model learner appends
    the actor's transitions of iteration i-1 to its replica of the replay buffer (the actor sends the rows it wrote) and
    runs the iteration's world-model updates; the policy learner updates on the actor's batch of iteration i-1 with the
    world model of iteration i-1. Relative to AL the world model is one iteration older."""
    assert prober is not None or cfg.eprobe_share <= 0 or cfg.layout == "AWLP"
    _m = [int(x) for x in os.environ.get("XMIMIC_DEV_MAP", "").split(",") if x != ""]
    devA, devW, devL = (devs[_m[0]], devs[_m[1]], devs[_m[2]]) if _m else (devs[0], devs[1], devs[2])
    # TRACK LAYOUT generation 7, XMIMIC_CRIT_DEV=<GPU index> (MACH: the same programs, messages, order and staleness): the
    # critic fit of --critic_offload runs on this GPU instead of the world-model learner's GPU. In AWLP the prober's GPU
    # (index 3) is idle between the sweeps, and the critic fit is 5.2 of the 19.8 ms of the world-model GPU's round on H200.
    # It pays when that round bounds the period (more world-model updates per iteration, or a faster policy update).
    _cd = os.environ.get("XMIMIC_CRIT_DEV", "")
    _cds = [int(x) for x in _cd.split(",") if x != ""]
    devC = devs[_cds[0]] if _cds else devW
    # TRACK LAYOUT generation 10, XMIMIC_CRIT_DEV=<a>,<b> in the pair form (the same programs, order and staleness as with
    # one critic GPU): the critic fit of a pair's FIRST update runs on GPU a, the fit of its SECOND update on GPU b. With
    # a, b = learner 1's and learner 2's GPU every fit runs on the card that made its input, and the two fits of a pass
    # no longer sit on one learner card beside its gradient (MEASURED generation 9: learner 2's card 85 to 90 percent
    # busy, learner 1's 64 to 66). The critic state travels between the two cards once per fit as two flat buffers.
    devC2 = devs[_cds[1]] if len(_cds) > 1 else None
    n_max = math.ceil(1.0 / cfg.utd - 1e-9)  # collection steps per iteration: floor(acc) <= ceil(1 / utd)
    f32 = jnp.float32
    unpack_pi, unpack_wm = make_unpack(carry["pi"]), make_unpack(carry["wm"])
    learner = _policy_learner(xm)
    co = bool(cfg.critic_offload)
    if co:
        assert hasattr(xm, "critic_fit"), "--critic_offload needs the fast learner (or --critic_offload 0)"

    def actor(consts, cA, pi_pk, n):
        """Actor iteration: ``n`` collection steps (static, from StepCounts) with policy i-1, the LR-decay trigger, the
        rows it wrote for the world-model learner's replica, and the next imagination batch for the policy learner."""
        it = cA["it"]
        key, k_c, k_b = jax.random.split(cA["key"], 3)
        acc = cA["step_acc"] + 1.0 / cfg.utd
        n_dev = jnp.floor(acc).astype(jnp.int32)
        ptr0 = cA["buf"]["ptr"]
        tmp = {**cA, "key": key, "step_acc": acc - n, "pi": unpack_pi(pi_pk)}
        tmp, cstats = xm.collect(consts, tmp, k_c, n)
        tmp = xm.decay_tick(tmp, it, cstats)
        # the n_max rows from the write head on: the n new ones, then unchanged rows that the replica holds too
        idx = (ptr0 + jnp.arange(n_max)) % tmp["buf"]["s"].shape[0]
        msg_w = {"rows": {k: tmp["buf"][k][idx] for k in rb.FIELDS}, "n": jnp.asarray(n, jnp.int32),
                 "wm_b": jax.tree.map(lambda x: x + 0, tmp["wm_b"])}  # fmt: skip
        if cfg.hard_follow > 0 and cfg.hard_slots > 0:
            msg_w["bin_fail"] = tmp["env"]["bin_fail"] + 0
        fw_pi = xm._follow_w(tmp["env"]) if (cfg.hard_follow_pi > 0 and cfg.hard_slots > 0) else None
        msg_l = {"batch": xm.sample_policy_batch(consts, tmp["buf"], k_b, fw=fw_pi), "pi_b": jax.tree.map(lambda x: x + 0, tmp["pi_b"]),
                 "decay_at": tmp["decay_at"] + 0}  # fmt: skip
        out = {k: tmp[k] for k in cA}
        out["it"] = it + 1
        stats = {"n_coll": jnp.asarray(n, f32), **cstats, "sim_steps": tmp["sim_steps"], "decay_at": tmp["decay_at"].astype(f32),
                 "n_mismatch": (n_dev != n).astype(f32)}  # fmt: skip
        return out, msg_w, msg_l, stats

    def wm_learner(cW, msg_w):
        it = cW["it"]
        lr = xm.lr_at(it.astype(f32))
        key, k_w = jax.random.split(cW["key"])
        buf = cW["buf"]
        idx = (buf["ptr"] + jnp.arange(n_max)) % buf["s"].shape[0]
        buf = {**buf, **{k: buf[k].at[idx].set(msg_w["rows"][k]) for k in rb.FIELDS}, "ptr": (buf["ptr"] + msg_w["n"]) % buf["s"].shape[0],
               "size": jnp.minimum(buf["size"] + msg_w["n"], buf["s"].shape[0])}  # fmt: skip
        wm_in_cr = {"buf": buf, "wm": cW["wm"], "wm_b": msg_w["wm_b"], "opt_wm": cW["opt_wm"]}
        if "bin_fail" in msg_w:
            wm_in_cr["env"] = {"bin_fail": msg_w["bin_fail"]}
        tmp, wstats = xm.wm_updates(wm_in_cr, k_w, xm.wm_lr(lr, it))
        out = {"buf": tmp["buf"], "wm": tmp["wm"], "opt_wm": tmp["opt_wm"], "key": key, "it": it + 1}
        return out, {"wm": pack(tmp["wm"]), "wm_b": jax.tree.map(lambda x: x + 0, msg_w["wm_b"])}, {"wm": wstats["wm"][-1], "wm8": wstats["wm8"][-1]}

    def pol_learner(consts, cL, msg_l, msg_wm):
        return learner(consts, cL, {**msg_l, "wm": unpack_wm(msg_wm["wm"]), "wm_b": msg_wm["wm_b"]})

    # critic offload: the critic phase (normalizer, GAE targets, 20 regression steps) runs on the world-model learner's
    # GPU; policy update i bootstraps with the critic fitted on policy update i-2's imagination (i-1 without the offload)
    def pol_learner_co(consts, cL, msg_l, msg_wm, msg_c):
        it = cL["it"]
        itf = it.astype(f32)
        lr = xm.lr_at(itf)
        pi_lr = lr * xm.pi_mult(itf, msg_l["decay_at"].astype(f32))
        key, k_p = jax.random.split(cL["key"])
        tmp = {**cL, "key": key, "wm": unpack_wm(msg_wm["wm"]), "wm_b": msg_wm["wm_b"], "pi_b": msg_l["pi_b"], **msg_c}
        tmp, pstats, crit = xm.policy_update(consts, tmp, k_p, xm.critic_lr(lr), pi_lr, batch=msg_l["batch"], critic_out=True)
        out = {k: tmp[k] for k in cL}
        out["it"] = it + 1
        return out, pack(tmp["pi"]), pack(tmp["avg"]), {**pstats, "lr": lr, "pi_lr": pi_lr, "nonfinite": tmp["nonfinite"].astype(f32)}, crit

    def crit_learner(consts_W, cC, crit):
        chk = {}
        if "aux" in crit:  # XMIMIC_CRIT_FEAT_W=1: the policy card sent the kinematics, the features are built here
            feat = xm.critic_features(consts_W["motion"], {**crit["aux"], "F": crit["aux"]["F_all"][:-1]})
            if "feat" in crit:  # XMIMIC_CRIT_FEAT_W=2 (check mode): against the features that the policy card built
                d_ = jnp.abs(feat.astype(f32) - crit["feat"].astype(f32))
                chk = {"feat_err": d_.max(), "feat_max": jnp.abs(crit["feat"].astype(f32)).max(), "feat_neq": (d_ > 0).sum().astype(f32),
                       "feat_n": jnp.asarray(d_.size, f32), "feat_err_mean": d_.mean()}  # fmt: skip
        else:
            feat = crit["feat"]
        X = jnp.concatenate((feat, consts_W["motion"].goal(crit["F"], cfg.goal_frames)), -1)
        critic, critic_b, opt_v, v_losses = xm.critic_fit(cC, X, crit["r"], crit["d"], crit["k"], crit["lr"])
        fresh = lambda t: jax.tree.map(lambda x: x + 0, t)  # noqa: E731  (the message must not alias the donated carry)
        return {"critic": critic, "critic_b": critic_b, "opt_v": opt_v}, {"critic": fresh(critic), "critic_b": fresh(critic_b)}, {"v": v_losses[-1], **chk}

    # AWLL (TRACK LAYOUT): the policy update on two GPUs. Each learner GPU runs the imagination and its backward pass on
    # half of the actor's batch (same key, same policy, world model and critic); learner 1 averages the two gradients and
    # runs the clips, the MuonAdam step and the weight average, then sends the packed policy to learner 2 and the actor.
    # The rollouts of a batch are independent, so this is the unsplit update up to the fp32 summation order.
    split = cfg.layout == "AWLL"
    devL2 = devs[3] if split else None
    Bh = cfg.pi_batch // 2
    to32 = lambda t: jax.tree.map(lambda x: x.astype(f32), t)  # noqa: E731

    def _part_in(pi, msg_l, msg_wm, msg_c, update_index):
        # AWLL applies one policy update per iteration. Its avg_n and it advance together,
        # including skipped non-finite updates. The second gradient of a pair is for it + 1.
        return {"avg_n": update_index, "pi": pi, "pi_b": msg_l["pi_b"], "wm": unpack_wm(msg_wm["wm"]), "wm_b": msg_wm["wm_b"], **msg_c}

    def lead_grads(consts, cL, msg_l, msg_wm, msg_c):
        """Learner 1, gradient stage: rows 0:B/2 (also the critic phase's key and learning rate)."""
        _, k_p = jax.random.split(cL["key"])
        g, st, crit, k_c = xm.policy_part(consts, _part_in(cL["pi"], msg_l, msg_wm, msg_c, cL["it"]), k_p, msg_l["batch"], 0, Bh)
        return g, st, {**crit, "k": k_c, "lr": xm.critic_lr(xm.lr_at(cL["it"].astype(f32)))}

    def follow_grads(consts, c2, pi_pk, msg_l, msg_wm, msg_c):
        """Learner 2, gradient stage: rows B/2:B with learner 1's policy (packed bf16 weights, upcast: every matmul rounds
        the weights to bf16 anyway, and the gradient leaves stay fp32). Its key chain is learner 1's."""
        key, k_p = jax.random.split(c2["key"])
        g, st, crit, _ = xm.policy_part(consts, _part_in(to32(unpack_pi(pi_pk)), msg_l, msg_wm, msg_c, c2["it"]), k_p, msg_l["batch"], Bh, 2 * Bh)
        return {"key": key, "it": c2["it"] + 1}, g, st, crit

    def lead_apply(cL, g1, g2, st1, st2, msg_l):
        """Learner 1, update stage on the mean of the two gradients (no donation: lead_grads still reads cL)."""
        pi_b, decay_at = msg_l["pi_b"], msg_l["decay_at"]
        it = cL["it"]
        itf = it.astype(f32)
        lr = xm.lr_at(itf)
        pi_lr = lr * xm.pi_mult(itf, decay_at.astype(f32))
        key, _ = jax.random.split(cL["key"])
        new, gn = xm.policy_apply({**cL, "pi_b": pi_b}, jax.tree.map(lambda a, b: 0.5 * (a + b), g1, g2), pi_lr)
        out = {**{k: new.get(k, cL[k]) for k in cL}, "key": key, "it": it + 1}
        stats = {**{k: 0.5 * (st1[k] + st2[k]) for k in st1}, "gn": gn, "lr": lr, "pi_lr": pi_lr, "nonfinite": new["nonfinite"].astype(f32)}
        return out, pack(new["pi"]), pack(new["avg"]), stats

    # THE PAIR FORM (TRACK LAYOUT generation 8, label ALGO, layout AWLL with XMIMIC_PAIR=1): one pass of the loop makes TWO
    # policy updates. Both learner GPUs take a WHOLE-batch gradient side by side at the policy of the pair start, learner 1
    # on actor batch k and learner 2 on batch k+1. Learner 1 then makes the two updates in order, each with ONE gradient
    # (the second gradient is one update old when it is applied). The actor runs two iterations per pass with the policy
    # of the pass before, the world-model GPU makes two rounds per pass. Keys, learning rates and counters are those of
    # two upstream updates. Screened as XMIMIC_ACTOR_LAG=1 + XMIMIC_PI_DELAY=2 (xm1/notes/LAYOUT_NOTES.md 13 and 14).
    pair = split and os.environ.get("XMIMIC_PAIR", "0") == "1"
    unify_pair = pair and os.environ.get("XMIMIC_UNIFY_PAIR_GRADS", "1") != "0"
    crit2 = pair and co and devC2 is not None and devC2 != devC
    # TRACK LAYOUT generation 24, XMIMIC_PAIR_LWP=beta (ALGO, 0 = off): learner 2 computes the gradient of a pass's second
    # update at the pass-start policy plus beta times the last update step (a prediction of the policy that the update is
    # applied to), in place of the pass-start policy itself (one update old).
    lwp = float(os.environ.get("XMIMIC_PAIR_LWP", "0")) if pair else 0.0

    def pair_grads(consts, c_s, pi_pk, msg_l, msg_wm, msg_c):
        """Shared gradient stage for both pair learners (packed bf16 weights, upcast so gradient leaves stay fp32).
        Learner 1 starts at (key, it); learner 2 starts one split and +1 ahead so both compile to one identical StableHLO."""
        key1, k_p = jax.random.split(c_s["key"])
        key2, _ = jax.random.split(key1)
        g, st, crit, k_c = xm.policy_part(consts, _part_in(to32(unpack_pi(pi_pk)), msg_l, msg_wm, msg_c, c_s["it"]), k_p, msg_l["batch"], 0, cfg.pi_batch)
        return {"key": key2, "it": c_s["it"] + 2}, g, st, {**crit, "k": k_c, "lr": xm.critic_lr(xm.lr_at(c_s["it"].astype(f32)))}

    def lead_grads_pair(consts, cL, msg_l, msg_wm, msg_c):
        """Learner 1, gradient stage of the pair's first update: the whole batch at the newest policy."""
        _, k_p = jax.random.split(cL["key"])
        g, st, crit, k_c = xm.policy_part(consts, _part_in(cL["pi"], msg_l, msg_wm, msg_c, cL["it"]), k_p, msg_l["batch"], 0, cfg.pi_batch)
        return g, st, {**crit, "k": k_c, "lr": xm.critic_lr(xm.lr_at(cL["it"].astype(f32)))}

    def follow_grads_pair(consts, c2, pi_pk, msg_l, msg_wm, msg_c):
        """Learner 2, gradient stage of the pair's second update: the whole of the NEXT batch at the same policy (packed
        bf16 weights, as in follow_grads). Key and learning rate are those of the second update: learner 1's key chain one
        split further, its iteration count + 1."""
        key1, _ = jax.random.split(c2["key"])
        key2, k_p = jax.random.split(key1)
        g, st, crit, k_c = xm.policy_part(consts, _part_in(to32(unpack_pi(pi_pk)), msg_l, msg_wm, msg_c, c2["it"] + 1), k_p, msg_l["batch"], 0, cfg.pi_batch)
        return {"key": key2, "it": c2["it"] + 2}, g, st, {**crit, "k": k_c, "lr": xm.critic_lr(xm.lr_at((c2["it"] + 1).astype(f32)))}

    def pair_apply(cL, g, st, msg_l):
        """Learner 1, update stage on ONE whole-batch gradient (no donation: the gradient stage still reads cL)."""
        it = cL["it"]
        itf = it.astype(f32)
        lr = xm.lr_at(itf)
        pi_lr = lr * xm.pi_mult(itf, msg_l["decay_at"].astype(f32))
        key, _ = jax.random.split(cL["key"])
        new, gn = xm.policy_apply({**cL, "pi_b": msg_l["pi_b"]}, g, pi_lr)
        out = {**{k: new.get(k, cL[k]) for k in cL}, "key": key, "it": it + 1}
        res = (out, pack(new["pi"]), pack(new["avg"]), {**st, "gn": gn, "lr": lr, "pi_lr": pi_lr, "nonfinite": new["nonfinite"].astype(f32)})
        if lwp > 0:  # the predicted policy for learner 2: this update's step once more (fp32, then packed)
            res += (pack(jax.tree.map(lambda n_, o_: n_ + lwp * (n_ - o_), new["pi"], cL["pi"])),)
        return res

    def crit_learner2(consts_W, cC, c1, c2, _base=crit_learner):
        cat = lambda k: jnp.concatenate((c1[k], c2[k]), 1)  # noqa: E731  (rows 0:B/2 and B/2:B of every (H, B, ...) array)
        return _base(consts_W, cC, {**c1, **{k: cat(k) for k in ("feat", "F", "r", "d")}})

    def split_check(consts, cL, msg_l, msg_wm, msg_c):
        """XMIMIC_SPLIT_CHECK=1: the mean of the two half-batch gradients against the gradient of the unsplit update on
        the same inputs -> (relative L2 error, largest absolute error, largest absolute entry, losses)."""
        _, k_p = jax.random.split(cL["key"])
        tmp = _part_in(cL["pi"], msg_l, msg_wm, msg_c, cL["it"])
        gA, sA_, _, _ = xm.policy_part(consts, tmp, k_p, msg_l["batch"], 0, Bh)
        gB, sB_, _, _ = xm.policy_part(consts, tmp, k_p, msg_l["batch"], Bh, 2 * Bh)
        k_i = jax.random.split(k_p, 4)[2]
        start, o_hist0 = msg_l["batch"]
        loss, _, gF = xm.policy_grads(tmp, consts["motion"], start, o_hist0, jax.random.split(k_i, cfg.horizon))
        d = [0.5 * (a + b) - c for a, b, c in zip(jax.tree.leaves(gA), jax.tree.leaves(gB), jax.tree.leaves(gF))]
        num = jnp.sqrt(sum(jnp.sum(x**2) for x in d))
        den = jnp.sqrt(sum(jnp.sum(x**2) for x in jax.tree.leaves(gF)))
        return (num / den, jnp.stack([jnp.abs(x).max() for x in d]).max(), jnp.stack([jnp.abs(x).max() for x in jax.tree.leaves(gF)]).max(),
                loss, 0.5 * (sA_["pi"] + sB_["pi"]))  # fmt: skip

    t_c = time.time()
    put = partial(jax.device_put, may_alias=False) if _m else jax.device_put  # roles that share a GPU must never share a buffer
    cA = {k: carry[k] for k in ACTOR_KEYS_AWL + (("wspace_dw",) if "wspace_dw" in carry else ())}
    cA["key"], cA["it"] = carry["key"], carry["it"]
    cL = put({**{k: carry[k] for k in LEARNER_KEYS if not (co and k in CRITIC_KEYS)}, "key": jax.random.fold_in(carry["key"], 7),
              "it": carry["it"]}, devL)  # fmt: skip
    if co:
        cC = put({k: carry[k] for k in CRITIC_KEYS}, devC)
        consts_W = put({"motion": consts["motion"]}, devC)  # (only the critic fit reads it: it lives on the critic's GPU)
        if crit2:
            consts_W2 = put({"motion": consts["motion"]}, devC2)
            un_cC = make_unpack2({k: carry[k] for k in CRITIC_KEYS})
            cC = jax.jit(pack2)(cC)  # the critic state in its travel form, on the GPU of the first fit of the run
        msg_c = put({"critic": carry["critic"], "critic_b": carry["critic_b"]}, devL)
    cW = put({"buf": carry["buf"], "wm": carry["wm"], "opt_wm": carry["opt_wm"], "key": jax.random.fold_in(carry["key"], 11), "it": carry["it"]}, devW)
    consts_L = put({"motion": consts["motion"]}, devL)
    pi_pk0 = jax.jit(pack)(cL["pi"])
    pi_w = put(pi_pk0, devA)
    if split:
        assert co and cfg.pi_batch % 2 == 0, "AWLL needs --critic_offload 1 and an even --pi_batch"
        consts_L2 = put({"motion": consts["motion"]}, devL2)
        _k0 = jax.random.fold_in(carry["key"], 7)
        if unify_pair:
            c1 = put({"key": _k0, "it": carry["it"]}, devL)
            c2 = put({"key": jax.random.split(_k0)[0], "it": carry["it"] + 1}, devL2)
            pi_lead = pi_pk0
        else:
            c2 = put({"key": _k0, "it": carry["it"]}, devL2)
        pi2 = put(pi_pk0, devL2)
        msg_c2 = put({"critic": carry["critic"], "critic_b": carry["critic_b"]}, devL2)
    warm_in = {**cA, "pi": unpack_pi(pi_w)}
    sched = StepCounts(cfg.utd, float(jax.device_get(cA["step_acc"])))  # the warm-up does not touch step_acc
    _amb = float(os.environ.get("XMIMIC_ARENA_MB", "0"))
    if _amb > 0:  # TRACK LAYOUT generation 13 (before the compile and before the clock)
        print(f"XMIMIC_ARENA_MB: {', '.join(str(d_) + ': ' + _big_arena(d_, _amb) for d_ in dict.fromkeys(d_ for d_ in (devL, devL2) if d_ is not None))}", flush=True)

    # TRACK LAYOUT, XMIMIC_PACK_MSGS=1: every message between GPUs travels as three flat vectors (pack3) instead of one
    # copy per leaf. The programs pack their outgoing messages and unpack the incoming ones; the data is bitwise the same.
    pk_on = os.environ.get("XMIMIC_PACK_MSGS", "0") == "1"
    SA_KEYS, ride = None, False
    if pk_on:
        assert co, "XMIMIC_PACK_MSGS needs --critic_offload 1"
        _, mw_t, ml_t, sa_t = jax.eval_shape(partial(actor, n=sched.counts[0]), consts, cA, pi_w)
        mwm_t = jax.eval_shape(wm_learner, cW, sds(mw_t, devW))[1]
        SA_KEYS = sorted(sa_t)  # leaf order of a dict
        # XMIMIC_STATS_RIDE=1: the actor's statistics (float32 scalars) ride at the end of the batch message's float32
        # vector instead of being a message of their own. MEASURED on L40S: the copy call of the separate statistics
        # message keeps the actor thread for 20 ms per iteration (it returns only when the actor program is done).
        ride = os.environ.get("XMIMIC_STATS_RIDE", "0") == "1"
        un_w, un_wm, un_c = make_unpack3(mw_t), make_unpack3(mwm_t), make_unpack3(msg_c)
        if ride:
            _un_ls = make_unpack3((ml_t, sa_t))
            un_l = lambda p_: _un_ls(p_)[0]  # noqa: E731
        else:
            un_l = make_unpack3(ml_t)
        if pair:  # one gradient message form for both learners, one critic message form (key and learning rate inside)
            _pg = pair_grads if unify_pair else follow_grads_pair
            _, g2_t, s2_t, crit_t = jax.eval_shape(_pg, consts_L2, c2, pi2, sds(ml_t, devL2), sds(mwm_t, devL2), msg_c2)
            un_g, un_crit = make_unpack3((g2_t, s2_t)), make_unpack3(crit_t)
        elif split:
            _a = (sds(ml_t, devL), sds(mwm_t, devL), msg_c)
            crit1_t = jax.eval_shape(lead_grads, consts_L, cL, *_a)[2]
            _, g2_t, s2_t, crit2_t = jax.eval_shape(follow_grads, consts_L2, c2, pi2, sds(ml_t, devL2), sds(mwm_t, devL2), msg_c2)
            un_c1, un_c2, un_g = make_unpack3(crit1_t), make_unpack3(crit2_t), make_unpack3((g2_t, s2_t))
        else:
            crit_t = jax.eval_shape(pol_learner_co, consts_L, cL, sds(ml_t, devL), sds(mwm_t, devL), msg_c)[4]
            un_crit = make_unpack3(crit_t)
        if os.environ.get("XMIMIC_PACK_CHECK") == "1":  # every message tree with random bit patterns: pack on one GPU, copy, unpack on another
            _pack_roundtrip_check("rows", mw_t, devA, devW)
            _pack_roundtrip_check("batch", ml_t, devA, devL)
            _pack_roundtrip_check("stats", sa_t, devA, devL)
            _pack_roundtrip_check("batch+stats", (ml_t, sa_t), devA, devL)
            _pack_roundtrip_check("wm", mwm_t, devW, devL)
            _pack_roundtrip_check("critic", msg_c, devW, devL)
            if not split:
                _pack_roundtrip_check("crit", crit_t, devL, devW)

        def actor(consts, cA, pi_pk, n, _f=actor):
            out, mw, ml, st = _f(consts, cA, pi_pk, n)
            if ride:
                return out, pack3(mw), pack3((ml, st)), ()
            return out, pack3(mw), pack3(ml), pack3(st)[0]

        def wm_learner(cW, mw, _f=wm_learner):
            out, m, st = _f(cW, un_w(mw))
            return out, pack3(m), st

        def pol_learner_co(consts, cL, ml, mwm, mc, _f=pol_learner_co):
            out, pi_pk, avg_pk, st, crit = _f(consts, cL, un_l(ml), un_wm(mwm), un_c(mc))
            return out, pi_pk, avg_pk, st, pack3(crit)

        def crit_learner(consts_W, cC, crit, _f=crit_learner):
            out, m, st = _f(consts_W, cC, un_crit(crit))
            return out, pack3(m), st

        def lead_grads(consts, cL, ml, mwm, mc, _f=lead_grads):
            g, st, crit = _f(consts, cL, un_l(ml), un_wm(mwm), un_c(mc))
            return g, st, pack3(crit)

        def follow_grads(consts, c2, pi_pk, ml, mwm, mc, _f=follow_grads):
            c2n, g, st, crit = _f(consts, c2, pi_pk, un_l(ml), un_wm(mwm), un_c(mc))
            return c2n, pack3((g, st)), (), pack3(crit)

        def lead_apply(cL, g1, g2p, st1, st2, ml, _f=lead_apply):
            g2, s2 = un_g(g2p)
            return _f(cL, g1, g2, st1, s2, un_l(ml))

        def crit_learner2(consts_W, cC, c1, c2, _f=crit_learner2):
            out, m, st = _f(consts_W, cC, un_c1(c1), un_c2(c2))
            return out, pack3(m), st

        def split_check(consts, cL, ml, mwm, mc, _f=split_check):
            return _f(consts, cL, un_l(ml), un_wm(mwm), un_c(mc))

        if pair:

            def pair_grads(consts, c_s, pi_pk, ml, mwm, mc, _f=pair_grads):
                csn, g, st, crit = _f(consts, c_s, pi_pk, un_l(ml), un_wm(mwm), un_c(mc))
                return csn, pack3((g, st)), (), pack3(crit)

            def lead_grads_pair(consts, cL, ml, mwm, mc, _f=lead_grads_pair):
                g, st, crit = _f(consts, cL, un_l(ml), un_wm(mwm), un_c(mc))
                return pack3((g, st)), pack3(crit)

            def follow_grads_pair(consts, c2, pi_pk, ml, mwm, mc, _f=follow_grads_pair):
                c2n, g, st, crit = _f(consts, c2, pi_pk, un_l(ml), un_wm(mwm), un_c(mc))
                return c2n, pack3((g, st)), (), pack3(crit)

            def pair_apply(cL, gp, ml, _f=pair_apply):
                g, st = un_g(gp)
                return _f(cL, g, st, un_l(ml))

        msg_c = jax.jit(pack3)(msg_c)  # the start-up critic message in the packed form
        if split:
            msg_c2 = jax.jit(pack3)(msg_c2)
    if crit2:  # (the pair form asserts the packed messages: crit_learner is the packed form here)

        def crit_learner_x(consts_W, cC_pk, crit, _f=crit_learner):
            out, m, st = _f(consts_W, un_cC(cC_pk), crit)
            return pack2(out), m, st

    # TRACK LEARNER generation 13, XMIMIC_PACK_CARRY=<MB> (MACH, every value bit by bit the same): the policy learner's carry
    # lives between the calls as (the leaves above <MB> megabytes, ONE fp32 vector with all smaller leaves) instead of one
    # buffer per leaf. MEASURED on one H200 (tools/prof_var.py --pack 1): a program call costs 6.4 us of host time per array
    # leaf, and every graph node that reads a moved buffer is written again before the launch. The policy carry has more
    # than a hundred small leaves (biases, norm gains, optimizer scalars), read by most kernels of the 32 imagined steps.
    # Packed, the programs read them from slices of one buffer. Wired for AWL / AWLP with the critic offload and the pair form.
    pc_mb = float(os.environ.get("XMIMIC_PACK_CARRY", "0") or 0)
    pc_on = pc_mb > 0
    avg_t0 = cL["avg"]
    avg_tree = lambda c: c["avg"]  # noqa: E731
    if pc_on:
        assert pk_on and co and (pair or not split), "XMIMIC_PACK_CARRY needs XMIMIC_PACK_MSGS=1, --critic_offload 1, and AWL / AWLP or the pair form"
        pack_cL, un_cL, _n_small = make_carry_pack(cL, int(pc_mb * 2**20))
        if pair and not unify_pair:

            def lead_grads_pair(consts, cLp, ml, mwm, mc, _f=lead_grads_pair):
                return _f(consts, un_cL(cLp), ml, mwm, mc)

            def pair_apply(cLp, gp, ml, _f=pair_apply):
                res = _f(un_cL(cLp), gp, ml)
                return (pack_cL(res[0]),) + res[1:]

        elif pair:

            def pair_apply(cLp, gp, ml, _f=pair_apply):
                res = _f(un_cL(cLp), gp, ml)
                return (pack_cL(res[0]),) + res[1:]

        else:

            def pol_learner_co(consts, cLp, ml, mwm, mc, _f=pol_learner_co):
                out, pi_pk, avg_pk, st, crit = _f(consts, un_cL(cLp), ml, mwm, mc)
                return pack_cL(out), pi_pk, avg_pk, st, crit

        _n_all = len(jax.tree.leaves(cL))
        cL = jax.jit(pack_cL)(cL)
        avg_tree = jax.jit(lambda c: un_cL(c)["avg"]).lower(cL).compile()  # (the log lines and checkpoints read the average)
        print(f"XMIMIC_PACK_CARRY={pc_mb:g}: the policy carry has {_n_all} leaves, {_n_small} of them (up to {pc_mb:g} MB each) travel "
              f"in one vector of {int(cL[1].size)} elements, {len(cL[0])} stay as they are", flush=True)
    # XMIMIC_PACK_CARRY_W=<MB>: the same for the world-model learner's carry (the rows of the replay buffer and the weight
    # matrices stay as they are, the small leaves travel in one vector). MEASURED on one H200: the world-model fit call
    # 12.0 -> 10.3 ms with leaves up to 1 MB packed, bitwise equal.
    pcw_mb = float(os.environ.get("XMIMIC_PACK_CARRY_W", "0") or 0)
    pcw_on = pcw_mb > 0
    if pcw_on:
        assert pk_on, "XMIMIC_PACK_CARRY_W needs XMIMIC_PACK_MSGS=1"
        pack_cW, un_cW, _nw_small = make_carry_pack(cW, int(pcw_mb * 2**20))

        def wm_learner(cWp, mw, _f=wm_learner):
            out, m, st = _f(un_cW(cWp), mw)
            return pack_cW(out), m, st

        _nw_all, _buf_t = len(jax.tree.leaves(cW)), cW["buf"]
        cW = jax.jit(pack_cW)(cW)
        set_buf_w = jax.jit(lambda c, buf: pack_cW({**un_cW(c), "buf": buf})).lower(cW, _buf_t).compile()
        cW_buf = jax.jit(lambda c: un_cW(c)["buf"])
        print(f"XMIMIC_PACK_CARRY_W={pcw_mb:g}: the world-model carry has {_nw_all} leaves, {_nw_small} of them travel in one vector of "
              f"{int(cW[1].size)} elements, {len(cW[0])} stay as they are", flush=True)
    PK = pack3 if pk_on else (lambda t: t)
    # TRACK LEARNER generation 19, XMIMIC_PERSIST=1 (MACH: every value bit by bit the same. The pair form with two critic
    # cards). WHY: jaxlib 0.7.2 writes the whole command buffer of a program again when ONE argument or result has a new
    # device address (MEASURED: 4 to 13 ms of host time per call of a gradient stage, 1.5 ms with all addresses kept), and
    # the two calls of a pass stand one after the other in front of the cards' work. And a world-model round shared its
    # dispatch thread with the critic fit, whose hand-overs wait for the fit. HOW:
    # (1) A gradient stage takes only the leaves of the carry that it reads (pi, key, it). They and every message reach it
    #     through a holder (_Holders). (2) A stage gets its LAST results as one more argument that is donated and not read, so
    #     the new results take their buffers (learner 2 donates its key chain too). (3) Learner 2's critic inputs are read by
    #     another thread after the stage's next call: they go into one of two holders in turn. (4) A stage is called when
    #     its last call is done (its temporary block is free again and the new call gets the same block).
    # (5) The critic fits have a dispatch thread of their own, and the fit of a pass's second update is dispatched at the end
    #     of that pass (it then runs on learner 2's card in front of the next gradient stage). (6) Both world-model rounds of a
    #     pass are dispatched at its start. The first round sends nothing: its message was never read.
    # The same programs run on the same inputs in the same order on every card.
    persist = pair and os.environ.get("XMIMIC_PERSIST", "0") == "1"
    assert lwp == 0 or (pk_on and not pc_on), "XMIMIC_PAIR_LWP needs XMIMIC_PACK_MSGS=1 and no XMIMIC_PACK_CARRY"
    if persist:
        assert pk_on and not pc_on and crit2, "XMIMIC_PERSIST needs two critic cards (XMIMIC_CRIT_DEV=a,b) and no XMIMIC_PACK_CARRY"
        if unify_pair:
            def pair_grads(consts, c_s, pi_pk, ml, mwm, mc, last, _f=pair_grads):
                return _f(consts, c_s, pi_pk, ml, mwm, mc)
        else:
            p_of = lambda c: {k_: c[k_] for k_ in ("pi", "key", "it")}  # noqa: E731

            def lead_grads_pair(consts, p, ml, mwm, mc, last, _f=lead_grads_pair):
                return _f(consts, p, ml, mwm, mc)

            def follow_grads_pair(consts, c2, pi_pk, ml, mwm, mc, last, _f=follow_grads_pair):
                return _f(consts, c2, pi_pk, ml, mwm, mc)

    # TRACK LAYOUT, XMIMIC_FLAT_CONSTS=1: the actor programs take the leaves of ``consts`` as a flat tuple. Every call of a
    # program flattens its arguments in Python, and the MJX model (136 leaves in nested dataclasses) costs about 4 ms per
    # call with the GIL held (MEASURED by TRACK PROFILE). The compiled program is the same (same leaves, same order).
    flat_c = os.environ.get("XMIMIC_FLAT_CONSTS", "0") == "1"
    consts_A, actor_fn = consts, actor
    if flat_c:
        _c_leaves, _c_def = jax.tree.flatten(consts)
        consts_A = tuple(_c_leaves)

        def actor_fn(c_leaves, cA, pi_pk, n, _f=actor):
            return _f(jax.tree.unflatten(_c_def, c_leaves), cA, pi_pk, n)

        actor_fn.__name__ = actor.__name__  # the module name of the lowered program is the function's name

    actor_j = jax.jit(actor_fn, static_argnums=(3,), donate_argnums=(1,))
    if os.environ.get("XMIMIC_PACK_CHECK") == "1":
        import hashlib
        import re

        _norm = lambda low: re.sub(r'jax\.(arg|result)_info = "[^"]*"', "", low.as_text())  # noqa: E731
        _t1x = _norm(jax.jit(actor, static_argnums=(3,), donate_argnums=(1,)).lower(consts, cA, pi_w, sched.counts[0]))
        _t2x = _norm(actor_j.lower(consts_A, cA, pi_w, sched.counts[0]))
        _h1, _h2 = hashlib.sha1(_t1x.encode()).hexdigest(), hashlib.sha1(_t2x.encode()).hexdigest()
        if _h1 != _h2:  # show where the two texts part
            _l1, _l2 = _t1x.split("\n"), _t2x.split("\n")
            _d = [i for i, (x, y) in enumerate(zip(_l1, _l2)) if x != y]
            print(f"FLAT_CHECK lines {len(_l1)} / {len(_l2)}, differing {len(_d)}", flush=True)
            for _i in _d[:3]:  # the differing part of each line: from the first differing column on
                _c = next((j for j, (x, y) in enumerate(zip(_l1[_i], _l2[_i])) if x != y), min(len(_l1[_i]), len(_l2[_i])))
                print(f"FLAT_CHECK line {_i} (lengths {len(_l1[_i])} / {len(_l2[_i])}) parts at column {_c}: A {_l1[_i][max(_c - 60, 0):_c + 100]!r} "
                      f"B {_l2[_i][max(_c - 60, 0):_c + 100]!r}", flush=True)  # fmt: skip
        _t = time.perf_counter()
        for _ in range(20):
            jax.tree.flatten(consts)
        _t1 = time.perf_counter()
        for _ in range(20):
            jax.tree.flatten(consts_A)
        print(f"FLAT_CHECK actor program text (flat_consts {int(flat_c)}): nested {_h1} now {_h2}: {'identical' if _h1 == _h2 else 'DIFFERENT'} | "
              f"flatten of consts {50 * (_t1 - _t):.3f} ms per call, of the actor's consts argument {50 * (time.perf_counter() - _t1):.3f} ms", flush=True)  # fmt: skip
    _, mw_aval, ml_aval, _ = jax.eval_shape(partial(actor, n=sched.counts[0]), consts, cA, pi_w)
    mwm_aval = jax.eval_shape(wm_learner, cW, sds(mw_aval, devW))[1]
    lopts = learner_options(cfg)
    # TRACK LAYOUT generation 13, XMIMIC_GRAD_XLA="key:value,...": compile options of the two gradient-stage programs of the pair
    # form only (their dispatch call bounds the pair pass: 9.8 ms of host time each, MEASURED generation 10 to 12).
    _gx = dict(x.split(":", 1) for x in os.environ.get("XMIMIC_GRAD_XLA", "").split(",") if x)
    lopts_g = {"compiler_options": {**lopts.get("compiler_options", {}), **_gx}} if _gx else lopts
    if _gx:
        print(f"XMIMIC_GRAD_XLA: the gradient stages compile with {lopts_g['compiler_options']}", flush=True)
    aot = AOTCache.from_env(xm, cfg)
    specs, jobs, jnames, jw = [], [], [], []

    def _add_job(nm, fn, *args, kw=None, dev=None, static_argnums=()):
        jnames.append(nm)
        if aot is not None:
            specs.append(AOTSpec(nm, fn, args, static_argnums=static_argnums, compile_kwargs=kw, target_devices=None if dev is None else [dev]))
            return
        lw = fn.lower(*args)
        try:
            jw.append(len(lw.as_text()))
        except Exception:
            jw.append(0)
        jobs.append(partial(lw.compile, **kw) if kw else lw.compile)

    _add_job("warm", xm.make_warmup(cfg.warmup_steps), consts, warm_in, dev=devA)
    for n in sched.counts:
        _add_job(f"actor{n}", actor_j, consts_A, cA, pi_w, n, dev=devA, static_argnums=(3,))
    _add_job("wm", jax.jit(wm_learner, donate_argnums=(0,)), cW, sds(mw_aval, devW), kw=lopts, dev=devW)
    if pair:
        assert pk_on and os.environ.get("XMIMIC_DISPATCH_THREADS", "0") == "1" and os.environ.get("XMIMIC_SPLIT_CHECK") != "1" \
            and os.environ.get("XMIMIC_PUT_ASYNC", "0") != "1" and int(os.environ.get("XMIMIC_ROLE_PROF", "0")) == 0, \
            "XMIMIC_PAIR needs XMIMIC_PACK_MSGS=1 and XMIMIC_DISPATCH_THREADS=1 (no split check, no async puts, no role profile)"
        if unify_pair:
            la = (consts_L, c1, pi_lead, sds(ml_aval, devL), sds(mwm_aval, devL), msg_c)
            lb = (consts_L2, c2, pi2, sds(ml_aval, devL2), sds(mwm_aval, devL2), msg_c2)
            jg1 = jax.jit(pair_grads, donate_argnums=(1,))
            jg2 = jax.jit(pair_grads, donate_argnums=(1,))
            if persist:
                _, g2p_aval, _, cr2_aval = jax.eval_shape(pair_grads, *lb, None)
                gp_aval, crit_aval = g2p_aval, cr2_aval
                la, lb = la + (sds((gp_aval, crit_aval), devL),), lb + (sds((g2p_aval, cr2_aval), devL2),)
                jg1 = jax.jit(pair_grads, donate_argnums=(1, 6), keep_unused=True)
                jg2 = jax.jit(pair_grads, donate_argnums=(1, 6), keep_unused=True)
            else:
                _, gp_aval, _, crit_aval = jax.eval_shape(pair_grads, *la)
        else:
            la, lb = (consts_L, cL, sds(ml_aval, devL), sds(mwm_aval, devL), msg_c), (consts_L2, c2, pi2, sds(ml_aval, devL2), sds(mwm_aval, devL2), msg_c2)
            jg1, jg2 = jax.jit(lead_grads_pair), jax.jit(follow_grads_pair)
            if persist:  # the stage's own leaves of the carry, the last results as a donated argument that is kept though unread
                la = (consts_L, p_of(cL)) + la[2:]
                gp_aval, crit_aval = jax.eval_shape(lead_grads_pair, *la, None)
                _, g2p_aval, _, cr2_aval = jax.eval_shape(follow_grads_pair, *lb, None)
                la, lb = la + (sds((gp_aval, crit_aval), devL),), lb + (sds((g2p_aval, cr2_aval), devL2),)
                jg1 = jax.jit(lead_grads_pair, donate_argnums=(5,), keep_unused=True)
                jg2 = jax.jit(follow_grads_pair, donate_argnums=(1, 6), keep_unused=True)
            else:
                gp_aval, crit_aval = jax.eval_shape(lead_grads_pair, *la)
        _add_job("grads1", jg1, *la, kw=lopts_g, dev=devL)
        if crit2:
            _add_job("crit1", jax.jit(crit_learner_x), consts_W, cC, sds(crit_aval, devC), kw=lopts, dev=devC)
        else:
            _add_job("crit1", jax.jit(crit_learner, donate_argnums=(1,)), consts_W, cC, sds(crit_aval, devC), kw=lopts, dev=devC)
        _add_job("grads2", jg2, *lb, kw=lopts_g, dev=devL2)
        _add_job("apply", jax.jit(pair_apply), cL, sds(gp_aval, devL), sds(ml_aval, devL), kw=lopts, dev=devL)
        if crit2:  # the same fit compiled for the second critic GPU (the last job of the pair form: the indices above stay)
            _add_job("crit2", jax.jit(crit_learner_x), consts_W2, sds(cC, devC2), sds(crit_aval, devC2), kw=lopts, dev=devC2)
    elif split:
        la, lb = (consts_L, cL, sds(ml_aval, devL), sds(mwm_aval, devL), msg_c), (consts_L2, c2, pi2, sds(ml_aval, devL2), sds(mwm_aval, devL2), msg_c2)
        g_aval, st_aval, crit_aval = jax.eval_shape(lead_grads, *la)
        _, g2_aval, s2_aval, crit2_aval = jax.eval_shape(follow_grads, *lb)
        _add_job("grads1", jax.jit(lead_grads), *la, kw=lopts, dev=devL)
        _add_job("crit", jax.jit(crit_learner2, donate_argnums=(1,)), consts_W, cC, sds(crit_aval, devC), sds(crit2_aval, devC), kw=lopts, dev=devC)
        _add_job("grads2", jax.jit(follow_grads), *lb, kw=lopts, dev=devL2)
        gL, sL_ = sds(g_aval, devL), sds(st_aval, devL)
        _add_job("apply", jax.jit(lead_apply), cL, gL, sds(g2_aval, devL), sL_, sds(s2_aval, devL), sds(ml_aval, devL), kw=lopts, dev=devL)
        if os.environ.get("XMIMIC_SPLIT_CHECK") == "1":
            _add_job("split_check", jax.jit(split_check), *la, kw=lopts, dev=devL)
    elif co:
        _add_job("pol", jax.jit(pol_learner_co, donate_argnums=(1,)), consts_L, cL, sds(ml_aval, devL), sds(mwm_aval, devL), msg_c, kw=lopts, dev=devL)
        crit_aval = jax.eval_shape(pol_learner_co, consts_L, cL, sds(ml_aval, devL), sds(mwm_aval, devL), msg_c)[4]
        _add_job("crit", jax.jit(crit_learner, donate_argnums=(1,)), consts_W, cC, sds(crit_aval, devC), kw=lopts, dev=devC)
    else:
        _add_job("pol", jax.jit(pol_learner, donate_argnums=(1,)), consts_L, cL, sds(ml_aval, devL), sds(mwm_aval, devL), kw=lopts, dev=devL)
    if prober is not None:
        pj = prober.compile_job(jax.eval_shape(pack, avg_t0))
        jnames.append("prober")
        if aot is not None:
            specs.append(pj)
        else:
            jw.append(0)
            jobs.append(pj)
    out = aot.compile_specs(specs) if aot is not None else compile_all(jobs, names=jnames, weights=jw)
    k = len(sched.counts)
    if os.environ.get("XMIMIC_WALK_PROBE", "0") == "1":  # TRACK LAYOUT generation 12: see _WalkProbe (program numbers = the order of ``jobs``)
        import atexit

        out = [_WalkProbe(f, i) if callable(f) else f for i, f in enumerate(out)]
        atexit.register(lambda: [w.say() for w in _WALK])
        print(f"WALK programs: 0 warm-up, 1 to {k} actor, {1 + k} world model, {2 + k} policy (pair form: gradient stage of learner 1), {3 + k} critic fit, "
              f"{4 + k} gradient stage of learner 2, {5 + k} update stage, {6 + k} critic fit on the second critic card", flush=True)
        for i_, f_ in enumerate(out):  # generation 13: the size of the temporary buffer of every program (XLA's memory analysis)
            try:
                m_ = f_.memory_analysis()
                print(f"WALK program {i_} memory MB: temporary {m_.temp_size_in_bytes / 1e6:.1f}, arguments {m_.argument_size_in_bytes / 1e6:.1f}, "
                      f"outputs {m_.output_size_in_bytes / 1e6:.1f}, alias {m_.alias_size_in_bytes / 1e6:.1f}", flush=True)
            except Exception as e_:  # noqa: BLE001
                print(f"WALK program {i_} memory: not available ({e_!r})"[:200], flush=True)
    warm_c, actor_c, wm_c, pol_c = out[0], dict(zip(sched.counts, out[1 : 1 + k])), out[1 + k], out[2 + k]
    crit_c = out[3 + k] if co else None
    crit_c2 = out[6 + k] if crit2 else None
    if crit2:
        print(f"XMIMIC_CRIT_DEV={_cd}: two critic GPUs in the pair form, the critic state travels as {[int(x.size) for x in cC]} "
              f"elements (fp32 + int bits, bf16)", flush=True)
    if split:
        fg_c, la_c = out[4 + k], out[5 + k]
        check_c = out[6 + k] if os.environ.get("XMIMIC_SPLIT_CHECK") == "1" else None
    if persist:
        hold = _Holders()
        _h_items = (
            (("p1", pi_lead, devL),) if unify_pair else (("P", p_of(cL), devL),)
        ) + (
            ("l", ml_aval, devL), ("m", mwm_aval, devL), ("c", msg_c, devL),
            ("Q", pi2, devL2), ("L", ml_aval, devL2), ("M", mwm_aval, devL2), ("C", msg_c2, devL2),
            ("K0", cr2_aval, devL2), ("K1", cr2_aval, devL2),
        )
        for n_, t_, d_ in _h_items:
            hold.make(n_, t_, d_)
        z_ = lambda a_, d_: jax.tree.map(lambda s_: jax.device_put(np.zeros(s_.shape, s_.dtype), d_), a_)  # noqa: E731
        last = {1: z_((gp_aval, crit_aval), devL), 2: z_((g2p_aval, cr2_aval), devL2)}
        m1_, m2_ = pol_c.memory_analysis(), fg_c.memory_analysis()  # the proof of (2): the outputs that take a donated buffer
        print(f"XMIMIC_PERSIST: gradient stage 1 outputs {m1_.output_size_in_bytes / 1e6:.1f} MB, in donated buffers "
              f"{m1_.alias_size_in_bytes / 1e6:.1f} MB, temporary {m1_.temp_size_in_bytes / 1e6:.0f} MB | stage 2 outputs "
              f"{m2_.output_size_in_bytes / 1e6:.1f} MB, in donated buffers {m2_.alias_size_in_bytes / 1e6:.1f} MB", flush=True)
    # TRACK LAYOUT generation 14, XMIMIC_TOUCH (MACH: no training value changes, the calls run on scratch inputs and their
    # outputs are dropped). The FIRST call of a compiled program pays work that later calls do not pay (XLA builds the CUDA
    # graph of the program, the libraries make their handles). Upstream pays it inside the training clock, one program
    # after the other, in the first pass. XMIMIC_TOUCH=1: one thread per learner card makes the first call of that card's
    # programs right after the clock starts, WHILE the main thread runs the warm-up collection and the first actor and
    # world-model programs (the published clock: the learner cards idle in that time). The main thread joins the threads
    # before the first pass. XMIMIC_TOUCH=2: the same calls BEFORE the clock starts, twice (label PRE, the lines TOUCH say
    # what the first and the second call cost). XMIMIC_TOUCH_WM=1 adds the world-model program (on a copy of its state).
    touch_mode = int(os.environ.get("XMIMIC_TOUCH", "0"))
    touch_wm = os.environ.get("XMIMIC_TOUCH_WM", "0") == "1"
    assert touch_mode == 0 or (co and (pair or not split)), "XMIMIC_TOUCH: the pair form or a layout with --critic_offload 1 (not the plain AWLL)"
    touch_ms = []

    def _zeros(aval, dev):
        return jax.tree.map(lambda s_: jax.device_put(np.zeros(s_.shape, s_.dtype), dev), aval)

    def _touch_run(name, fn, *xs):
        t_ = time.perf_counter()
        o_ = fn(*xs)
        jax.block_until_ready(o_)
        touch_ms.append((name, (time.perf_counter() - t_) * 1e3))
        return o_

    def _touch_l1():
        fresh = lambda t: jax.device_put(t, devL, may_alias=False) if t is cL else jax.device_put(t, devC, may_alias=False)  # noqa: E731  (a donated argument gets a device copy: no program)
        zl, zm = _zeros(ml_aval, devL), _zeros(mwm_aval, devL)
        if persist and unify_pair:
            o_ = _touch_run("gradient stage 1", pol_c, consts_L, jax.device_put(c1, devL, may_alias=False), hold("p1", pi_lead),
                            hold("l", zl), hold("m", zm), hold("c", msg_c), last[1])
            last[1], gp, crit = (o_[1], o_[3]), o_[1], o_[3]
            _touch_run("update stage", la_c, cL, gp, zl)
        elif persist:  # through the holders, into the buffers of the first real call
            gp, crit = last[1] = _touch_run("gradient stage 1", pol_c, consts_L, hold("P", p_of(cL)), hold("l", zl), hold("m", zm), hold("c", msg_c), last[1])
            _touch_run("update stage", la_c, cL, gp, zl)
        elif pair and unify_pair:
            o_ = _touch_run("gradient stage 1", pol_c, consts_L, jax.device_put(c1, devL, may_alias=False), pi_lead, zl, zm, msg_c)
            gp, crit = o_[1], o_[3]
            _touch_run("update stage", la_c, cL, gp, zl)
        elif pair:
            gp, crit = _touch_run("gradient stage 1", pol_c, consts_L, cL, zl, zm, msg_c)
            _touch_run("update stage", la_c, cL, gp, zl)
        else:
            crit = _touch_run("policy update", pol_c, consts_L, fresh(cL), zl, zm, msg_c)[4]
        _touch_run("critic fit", crit_c, consts_W, cC if crit2 else fresh(cC), put(crit, devC))

    def _touch_l2():
        if persist:  # (the stage donates its key chain: it gets a device copy)
            o_ = _touch_run("gradient stage 2", fg_c, consts_L2, jax.device_put(c2, devL2, may_alias=False), hold("Q", pi2),
                            hold("L", _zeros(ml_aval, devL2)), hold("M", _zeros(mwm_aval, devL2)), hold("C", msg_c2), last[2])
            last[2], crit = (o_[1], o_[3]), o_[3]
        else:
            crit = _touch_run("gradient stage 2", fg_c, consts_L2, c2, pi2, _zeros(ml_aval, devL2), _zeros(mwm_aval, devL2), msg_c2)[3]
        if crit2:
            _touch_run("critic fit 2", crit_c2, consts_W2, put(cC, devC2), put(crit, devC2))

    def _touch_w(cw_):
        _touch_run("world model", wm_c, cw_, _zeros(mw_aval, devW))

    def _touch_start():
        def guard(f_):
            def run():
                try:
                    f_()
                except Exception as e_:  # noqa: BLE001  (a failed scratch call must never stop the run)
                    print(f"TOUCH {getattr(f_, '__name__', 'world model')} failed: {e_!r}"[:400], flush=True)
            return run

        fs_ = [_touch_l1] + ([_touch_l2] if pair else [])
        if touch_wm:  # the copy on THIS thread: the first real world-model call donates cW
            cw_ = jax.device_put(cW, devW, may_alias=False)  # (a device copy: an eager x + 0 would compile one program per leaf shape)
            fs_.append(partial(_touch_w, cw_))
        ths = [threading.Thread(target=guard(f_), daemon=True) for f_ in fs_]
        for th_ in ths:
            th_.start()
        return ths

    def _touch_join(ths, when):
        t_ = time.perf_counter()
        for th_ in ths:
            th_.join()
        print(f"TOUCH mode {touch_mode} ({when}): " + ", ".join(f"{n_} {m_:.0f} ms" for n_, m_ in touch_ms)
              + f" | the main thread waited {(time.perf_counter() - t_) * 1e3:.0f} ms for the threads", flush=True)  # fmt: skip
        touch_ms.clear()

    flat_j = jax.jit(flat32)
    rows_j = jax.jit(lambda buf, wm_b: PK({"rows": {k: buf[k][(buf["ptr"] + jnp.arange(n_max)) % buf["s"].shape[0]] for k in rb.FIELDS},
                                           "n": jnp.zeros((), jnp.int32), "wm_b": jax.tree.map(lambda x: x + 0, wm_b),
                                           **({"bin_fail": jnp.zeros(xm.motion.num_bins, jnp.float32)} if (cfg.hard_follow > 0 and cfg.hard_slots > 0) else {})}))  # fmt: skip
    avg_template = carry["avg"]
    del carry
    _setup_line(cfg, devs, time.time() - t_c, t_proc, t_c, prober, xm)

    trace = os.environ.get("XMIMIC_T0_TRACE") == "1"  # PROBE track: where the start-up time inside the clock goes

    def mark(what, *xs):
        if trace:
            jax.block_until_ready(xs)
            print(f"T0_TRACE {what} {time.time() - t0:.3f} s", flush=True)

    log = None
    if cfg.clock_prime >= 1:  # set-up work that upstream runs inside the clock: the run log and two small compiles
        t_p = time.time()
        log = RunLog(xm, cfg, t_p, avg_template, meta, extra_cols, motion_dev=(consts_L["motion"], devL))
        rows_j = rows_j.lower(cA["buf"], cA["wm_b"]).compile()
        flat_j = flat_j.lower(avg_tree(cL)).compile()
        if cfg.clock_prime >= 2:  # first-call work on scratch data: Warp kernel loads and the first graph capture of the
            # warm-up program (on a copy: the real state and its random keys are not touched), and the
            # first allocation of the replica on the world-model card
            scratch = warm_c(consts, jax.tree.map(jnp.copy, warm_in))  # the program donates its input: a copy
            jax.block_until_ready(scratch)
            scratch = put(cA["buf"], devW)
            jax.block_until_ready(scratch)
            del scratch
        print(f"clock prime {cfg.clock_prime}: {time.time() - t_p:.1f} s (excluded from the training clock)", flush=True)
        write_json(os.path.join(cfg.log_dir, "prime.json"), {"prime_s": time.time() - t_p, "clock_prime": cfg.clock_prime})
    if touch_mode == 2:  # TRACK LAYOUT generation 14: the first calls of the learner programs before the clock (label PRE)
        t_p2 = time.time()
        _touch_join(_touch_start(), "first calls, before the clock")
        _touch_join(_touch_start(), "second calls, before the clock")
        print(f"TOUCH prime: {time.time() - t_p2:.2f} s (excluded from the training clock, label PRE)", flush=True)
    freeze_gc()
    t0 = time.time()
    touch_ths = _touch_start() if touch_mode == 1 else None  # TRACK LAYOUT generation 14: first calls beside the warm-up collection
    if os.environ.get("XMIMIC_LOG_BG", "0") in ("1", "2", "3") and cfg.clock_prime == 0:  # PROBE track: see _bg_compile
        flat_j = _bg_compile(flat_j, sds(avg_template, devL), name="flat")
    if os.environ.get("XMIMIC_ROWS_BG", "0") == "1" and cfg.clock_prime == 0:  # TRACK LAYOUT generation 14: the rows program too (abstract
        rows_j = _bg_compile(rows_j, sds(cA["buf"], devA), sds(cA["wm_b"], devA), name="rows")  # values: the warm-up donates the arrays)
        if os.environ.get("XMIMIC_LOG_BG") == "2":  # the rows program is needed right after the warm-up: compile beside it
            rows_j = _bg_compile(rows_j, sds(cA["buf"], devA), sds(cA["wm_b"], devA), name="rows")
    warm_out, _ = warm_c(consts, warm_in)
    cA = {k: warm_out[k] for k in cA}
    mark("warm-up done", cA)
    # the world-model learner's replica starts as the actor's buffer after the warm-up; its first updates append nothing
    cW = set_buf_w(cW, put(cA["buf"], devW)) if pcw_on else {**cW, "buf": put(cA["buf"], devW)}
    mark("buffer copied to the world-model card", cW if pcw_on else cW["buf"])
    rows0 = rows_j(cA["buf"], cA["wm_b"])
    mark("rows program", rows0)
    cW, msg_wm, _ = wm_c(cW, put(rows0, devW))
    del rows0
    msg_wm2 = put(msg_wm, devL2) if split else None
    msg_wm = put(msg_wm, devL)
    mark("first world-model program", msg_wm)
    cA, msg_w, msg_l, _ = actor_c[sched.next()](consts_A, cA, pi_w)  # actor iteration 0 with the initial policy
    msg_l2 = put(msg_l, devL2) if split else None
    msg_w, msg_l = put(msg_w, devW), put(msg_l, devL)
    mark("first actor program", msg_w, msg_l)
    if pair:  # the first pair needs two batches: actor iteration 1 acts with the initial policy too
        cA, msg_wb, msg_lb, _ = actor_c[sched.next()](consts_A, cA, pi_w)
        msg_l2b = put(msg_lb, devL2)
        msg_wb, msg_lb = put(msg_wb, devW), put(msg_lb, devL)

    def run_split_check(tag):
        if split and check_c is not None:
            rel, dmax, gmax, l_full, l_split = (float(x) for x in jax.device_get(check_c(consts_L, cL, msg_l, msg_wm, msg_c)))
            print(f"SPLIT_CHECK {tag}: relative L2 error of the split gradient {rel:.3e}, largest abs error {dmax:.3e}, largest abs "
                  f"entry {gmax:.3e}, loss unsplit {l_full:.6f} split {l_split:.6f}", flush=True)  # fmt: skip

    run_split_check("start")
    if touch_ths is not None:
        _touch_join(touch_ths, f"inside the clock, joined at {time.time() - t0:.3f} s")

    # TRACK LAYOUT: XMIMIC_ROLE_PROF=K runs K iterations one role at a time (each program and each hand-over alone, the host
    # blocks after each), prints the time of every role, and then goes on with the normal pipelined loop. The serial
    # iterations are real training iterations (same programs, same messages), only without overlap. Not for scored runs.
    prof_n = int(os.environ.get("XMIMIC_ROLE_PROF", "0"))
    if prof_n > 0:
        bur, pcp = jax.block_until_ready, time.perf_counter
        names = ("actor2", "actor3", "actor_disp", "put_rows", "put_batch", "pol", "pol_disp", "wm", "wm_disp", "put_crit", "crit",
                 "crit_disp", "put_critic", "put_wm", "put_pi", "grads2", "put_grads", "apply", "apply_disp", "put_pi2")  # fmt: skip
        T = {k: [] for k in names}
        pi_cur = pi_w
        for _ in range(prof_n):
            n = sched.next()
            ta = pcp()
            cA, mw, ml, sA_p = actor_c[n](consts_A, cA, pi_cur)
            tb = pcp()
            bur((cA, mw, ml, sA_p))
            T[f"actor{n}"].append(pcp() - ta)
            T["actor_disp"].append(tb - ta)
            ta = pcp()
            mw_d = bur(put(mw, devW))
            T["put_rows"].append(pcp() - ta)
            ta = pcp()
            ml_d = bur(put(ml, devL))
            T["put_batch"].append(pcp() - ta)
            ta = pcp()
            if split:  # "pol" = learner 1's gradient stage alone, "grads2" = learner 2's, then the hand-over and the update
                g1, st1, crit_new = pol_c(consts_L, cL, msg_l, msg_wm, msg_c)
                tb = pcp()
                bur((g1, st1, crit_new))
                T["pol"].append(pcp() - ta)
                T["pol_disp"].append(tb - ta)
                ta = pcp()
                c2, g2, st2, crit_new2 = bur(fg_c(consts_L2, c2, pi2, msg_l2, msg_wm2, msg_c2))
                T["grads2"].append(pcp() - ta)
                ta = pcp()
                g2_d = bur(put((g2, st2), devL))
                T["put_grads"].append(pcp() - ta)
                ta = pcp()
                cL, pi_new, avg_new, sL_p = la_c(cL, g1, g2_d[0], st1, g2_d[1], msg_l)
                tb = pcp()
                bur((cL, pi_new, avg_new, sL_p))
                T["apply"].append(pcp() - ta)
                T["apply_disp"].append(tb - ta)
                ta = pcp()
                pi2 = bur(put(pi_new, devL2))
                T["put_pi2"].append(pcp() - ta)
            else:
                if co:
                    cL, pi_new, avg_new, sL_p, crit_new = pol_c(consts_L, cL, msg_l, msg_wm, msg_c)
                else:
                    cL, pi_new, avg_new, sL_p = pol_c(consts_L, cL, msg_l, msg_wm)
                tb = pcp()
                bur((cL, pi_new, avg_new, sL_p))
                T["pol"].append(pcp() - ta)
                T["pol_disp"].append(tb - ta)
            ta = pcp()
            cW, msg_wm_new, sW_p = wm_c(cW, msg_w)
            tb = pcp()
            bur((cW, msg_wm_new, sW_p))
            T["wm"].append(pcp() - ta)
            T["wm_disp"].append(tb - ta)
            if co:
                ta = pcp()
                crit_d = bur(put((crit_new, crit_new2) if split else (crit_new,), devC))
                T["put_crit"].append(pcp() - ta)
                ta = pcp()
                cC, msg_c_new, sC_p = crit_c(consts_W, cC, *crit_d)
                tb = pcp()
                bur((cC, msg_c_new, sC_p))
                T["crit"].append(pcp() - ta)
                T["crit_disp"].append(tb - ta)
                ta = pcp()
                msg_c = bur(put(msg_c_new, devL))
                T["put_critic"].append(pcp() - ta)
                if split:
                    msg_c2 = put(msg_c_new, devL2)
            ta = pcp()
            msg_wm = bur(put(msg_wm_new, devL))
            T["put_wm"].append(pcp() - ta)
            ta = pcp()
            pi_cur = bur(put(pi_new, devA))
            T["put_pi"].append(pcp() - ta)
            if split:
                msg_wm2, msg_l2 = put(msg_wm_new, devL2), put(ml, devL2)
            msg_w, msg_l = mw_d, ml_d
        pi_w = pi_cur
        skip = min(5, prof_n // 4)  # the first calls carry one-time work (graph capture, first transfers)
        for k in names:
            v = np.asarray(T[k][skip:] if len(T[k]) > skip else T[k])
            if v.size:
                print(f"ROLE_PROF {k} n {v.size} median_ms {1e3 * np.median(v):.3f} mean_ms {1e3 * v.mean():.3f} min_ms {1e3 * v.min():.3f} "
                      f"p90_ms {1e3 * np.percentile(v, 90):.3f}", flush=True)  # fmt: skip
        nbytes = lambda t: sum(int(np.prod(x.shape)) * x.dtype.itemsize for x in jax.tree.leaves(t))  # noqa: E731
        sizes = {"rows": nbytes(msg_w), "batch": nbytes(msg_l), "wm": nbytes(msg_wm), "pi": nbytes(pi_w)}
        if co:
            sizes.update(crit=nbytes(crit_new), critic=nbytes(msg_c))
        if split:
            sizes.update(grads=nbytes(g2))
        print("ROLE_PROF message MB: " + ", ".join(f"{k} {v / 1e6:.2f}" for k, v in sizes.items()), flush=True)
        t0 = time.time()  # the pipelined loop below gets its own clock
    # XMIMIC_PROBER_PRELOAD=1 (TRACK LAYOUT): load every Warp module on the prober's GPU now. MEASURED on H200 (run
    # g2a_3_TPRF): the prober's first sweep loads its modules while the actor thread captures a graph, and Warp aborts with
    # "CUDA error 904: capturing stream has unjoined work". The load runs here, once, inside the training clock.
    if os.environ.get("XMIMIC_PROBER_PRELOAD", "0") == "1" and isinstance(prober, Prober):
        import warp as wp

        _tp = time.time()
        try:
            wp.force_load(wp.get_device(f"cuda:{prober.dev.id}"))
            print(f"prober preload: Warp modules loaded on cuda:{prober.dev.id} in {time.time() - _tp:.1f} s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"prober preload FAILED: {e!r}", flush=True)
    if log is None:
        log = RunLog(xm, cfg, t0, avg_template, meta, extra_cols, motion_dev=(consts_L["motion"], devL))
    else:
        log.t0, log.t_log = t0, time.time()
    mark("run log ready")

    # the actor in its own thread, the only one that touches the actor's GPU (see _run_al)
    q_pi, q_msg, q_focus = queue.Queue(), queue.Queue(), queue.Queue()
    actor_state = {"cA": cA, "error": None}
    host_a = {k: [] for k in ("idle", "put_pi", "disp", "put_rows", "put_batch", "put_rest", "wait_pi", "wait_gpu")}  # actor-thread seconds per iteration
    # XMIMIC_ACTOR_WAIT=1 (TRACK LAYOUT): after its hand-overs the actor thread waits until its program is done on the GPU
    # before it dispatches the next one. MEASURED on H200: without the wait every iteration gets new buffer addresses and
    # Warp captures its CUDA graph again in Python (one capture per iteration, inside the dispatch call).
    a_wait = int(os.environ.get("XMIMIC_ACTOR_WAIT", "0"))  # 1: block_until_ready, 2: read one scalar to the host, 3: as 1, but
    # first wait for the policy copy alone (timer wait_pi: is the actor's program late because its policy arrives late?)
    # XMIMIC_ACTOR_HOLD=K (found by TRACK NATIVE in layout AL): the actor thread keeps the actor-side buffers of its last K
    # iterations (policy copy, messages) in a ring and drops the oldest at one fixed point of its cycle. Without it these
    # buffers are freed when their copies to the other cards end, at a random time, the allocator hands out new addresses
    # and Warp captures its CUDA graph again. No blocking, same programs and messages.
    a_hold, ring, marks = int(os.environ.get("XMIMIC_ACTOR_HOLD", "0")), [], []
    # XMIMIC_STATS_HOST=1 (TRACK NATIVE, NATIVE_01, ported by the integrator): the statistics of an iteration are fetched to
    # the host one iteration later (when they are computed) instead of living on the learner cards until the log line and
    # being stacked there by small programs. Same numbers, numpy on the host. Off with the logger thread (--log_thread 1).
    st_host, n_h = os.environ.get("XMIMIC_STATS_HOST", "0") == "1" and not bool(cfg.log_thread), [0]
    print(f"statistics fetched to the host one iteration late: {st_host}", flush=True)
    # XMIMIC_ACTOR_WAIT=4: the actor thread takes the next policy and starts its copy FIRST, then waits for its last program,
    # then dispatches. MEASURED on H200 (waits 1 and 2): 41 ms per iteration = actor + policy update. INFERRED cause: the
    # copies that leave one card run one after the other in the order of their calls. With waits 1 and 2 the copy of policy
    # n is called after the copy of the critic inputs of update n+1, so it starts only when update n+1 is done.
    # XMIMIC_RECAPTURE_EVERY=N (TRACK LAYOUT, a test of one question: is a Warp graph that was captured long ago slower
    # than a fresh one?): every N actor iterations the actor thread drops all stored Warp graphs, so the next physics call
    # captures again. Only while the prober is idle (its graphs live in the same cache).
    recap, n_recap = int(os.environ.get("XMIMIC_RECAPTURE_EVERY", "0")), [0]

    def drop_graphs():
        import warp as wp
        from warp._src.jax import ffi as wffi

        with wffi._FFI_CALLBACK_LOCK:
            for c_ in getattr(wp, "_xm_callables", []):
                caps = getattr(c_, "captures", None)
                if caps:
                    caps.clear()
        n_recap[0] += 1
    # XMIMIC_PUT_ASYNC=1 (TRACK LAYOUT, a test): the actor's hand-overs leave the actor thread for a helper thread, so the
    # actor thread can dispatch its next iteration at once. The helper then touches the actor's GPU (copies from it), which
    # the comment in _run_al warns about for the time of a Warp graph capture: only for runs that count the captures.
    put_async = os.environ.get("XMIMIC_PUT_ASYNC", "0") == "1"
    exP = concurrent.futures.ThreadPoolExecutor(1) if put_async else None
    n_cap = [0, 0.0]  # count, host seconds inside the captures
    if os.environ.get("XMIMIC_COUNT_CAPTURES", "1") == "1":  # how often Warp captures a CUDA graph again (cache misses)
        import warp as wp

        if not hasattr(wp.ScopedCapture, "_xm_enter"):
            wp.ScopedCapture._xm_enter = wp.ScopedCapture.__enter__
            wp.ScopedCapture._xm_count = n_cap

            wp.ScopedCapture._xm_exit = wp.ScopedCapture.__exit__

            def _enter(self):
                lk = getattr(wp.ScopedCapture, "_xm_lock", None)
                if lk is not None:  # XMIMIC_CAP_LOCK: no other thread of this process launches on this card meanwhile
                    lk.acquire()
                wp.ScopedCapture._xm_count[0] += 1
                self._xm_t0 = time.perf_counter()
                return wp.ScopedCapture._xm_enter(self)

            def _exit(self, *a):
                try:
                    r = wp.ScopedCapture._xm_exit(self, *a)
                finally:
                    lk = getattr(wp.ScopedCapture, "_xm_lock", None)
                    if lk is not None:
                        lk.release()
                wp.ScopedCapture._xm_count[1] += time.perf_counter() - self._xm_t0
                return r

            wp.ScopedCapture.__enter__ = _enter
            wp.ScopedCapture.__exit__ = _exit
        else:
            n_cap = wp.ScopedCapture._xm_count
    cap0, cap0_s = n_cap[0], n_cap[1]
    # XMIMIC_CAP_LOCK=1 (the lock of TRACK NATIVE, for roles that share the actor's card, XMIMIC_DEV_MAP=0,0,1,1): Warp
    # captures in the global mode, and a launch of another thread on the same card during a capture kills the run
    # (MEASURED: CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED). The world-model round takes this lock around its dispatches.
    # XMIMIC_CAP_LOCK=2 (generation 4): the world-model round also HOLDS the lock until its programs are done on the card.
    # So a capture of the actor never overlaps a program of another role on its card, in both directions (the lock of the
    # dispatch call alone did not cure it: run g3b_9_TPRFZHM died at once). With the actor hold ring captures are rare,
    # and the round runs in its own dispatch thread, so the wait costs nothing while no capture happens.
    cap_lock = threading.RLock() if os.environ.get("XMIMIC_CAP_LOCK", "0") in ("1", "2") else None
    cap_block = os.environ.get("XMIMIC_CAP_LOCK", "0") == "2"
    assert cap_lock is None or not persist, "XMIMIC_PERSIST=1 dispatches its rounds and fits outside XMIMIC_CAP_LOCK: use one of the two"
    if os.environ.get("XMIMIC_COUNT_CAPTURES", "1") == "1":
        wp.ScopedCapture._xm_lock = cap_lock

    # XMIMIC_HOST_STAGE=1 (TRACK LAYOUT, a test): the actor's hand-overs go through host memory by hand (device to numpy,
    # numpy to the other GPU) instead of a device-to-device copy call.
    stage = os.environ.get("XMIMIC_HOST_STAGE", "0") == "1"

    def send(x, dev):
        return put(jax.tree.map(np.asarray, x), dev) if stage else put(x, dev)

    def hand_over(mw, ml, sA):
        return (send(mw, devW), send(ml, devL), send(sA, devL)) + ((send(ml, devL2),) if split else ())

    def actor_loop():
        pca = time.perf_counter
        try:
            while True:
                a0 = pca()
                pi_in = q_pi.get()
                if pi_in is None:
                    return
                a1 = pca()
                while not q_focus.empty():
                    actor_state["cA"] = set_focus(actor_state["cA"], q_focus.get())
                pi_dev = put(pi_in, devA)
                if a_wait == 4:
                    aw = pca()
                    jax.block_until_ready(actor_state["cA"]["it"])
                    w4 = pca() - aw
                elif a_wait == 5:  # generation 8 (pair form): wait for the program BEFORE the last one only. The actor thread
                    aw = pca()  # still dispatches one program ahead (the dispatch walk hides behind the running program), and
                    if len(marks) >= 2:  # every dispatch sees the same state of the card: one program running, the rest done.
                        jax.block_until_ready(marks[-2])
                    w4 = pca() - aw
                if recap and len(host_a["disp"]) % recap == recap - 1 and (prober is None or prober.idle()):
                    drop_graphs()
                a2 = pca()
                actor_state["cA"], mw, ml, sA = actor_c[sched.next()](consts_A, actor_state["cA"], pi_dev)
                a3 = pca()
                if a_wait == 5:
                    marks.append(jax.tree.leaves(mw)[0])  # an output that no later program donates (the state is donated)
                    del marks[:-2]
                if put_async:
                    q_msg.put(exP.submit(hand_over, mw, ml, sA))
                    a4 = a5 = pca()
                else:
                    m1 = send(mw, devW)
                    a4 = pca()
                    m2 = send(ml, devL)
                    a5 = pca()
                    q_msg.put((m1, m2, send(sA, devL)) + ((send(ml, devL2),) if split else ()))
                if a_hold:
                    ring.append((pi_in, pi_dev, mw, ml, sA))
                    if len(ring) > a_hold:
                        ring.pop(0)  # the only place where the actor-side message buffers are freed
                a6 = a7 = pca()
                if a_wait == 3:
                    jax.block_until_ready(pi_dev)
                    a7 = pca()
                if a_wait in (1, 3):
                    jax.block_until_ready(actor_state["cA"]["it"])
                elif a_wait == 2:
                    np.asarray(actor_state["cA"]["it"])
                for k, v in zip(host_a, (a1 - a0, a2 - a1 - (w4 if a_wait in (4, 5) else 0.0), a3 - a2, a4 - a3, a5 - a4, a6 - a5, a7 - a6,
                                         w4 if a_wait in (4, 5) else pca() - a7)):
                    host_a[k].append(v)
        except Exception as e:  # noqa: BLE001  (re-raised by the main loop)
            actor_state["error"] = e
            q_msg.put(None)

    th = threading.Thread(target=actor_loop, daemon=True)
    th.start()
    q_pi.put(pi_w)  # actor iteration 1 acts with the initial policy, as the learner's first update has not happened yet
    if pair:
        q_pi.put(pi_w)  # (pair form: two actor iterations per pass)
    it, acc, pending, stop = 0, [], None, False
    host = {k: [] for k in ("pol", "wm", "wait_actor", "rest", "wait_pol")}  # main-thread seconds per iteration
    pc = time.perf_counter
    prev_sL, n_mismatch = None, 0.0
    crit_msg, sC = None, {"v": put(np.zeros((), np.float32), devL)}  # (never the default device: that is the actor's GPU)
    lt = bool(cfg.log_thread)  # PROBE track: the log interval's work in its own thread
    q_log, lt_state = queue.Queue(), {"stop": False, "error": None, "n_mismatch": 0.0}

    def log_loop():
        try:
            while True:
                item = q_log.get()
                if item is None:
                    return
                it_l, acc_l, avg_l, extra_l = item
                host_acc = jax.device_get(acc_l)
                st = {k: np.stack([np.asarray(a[k]) for a in host_acc]) for k in host_acc[0]}
                if "_sA" in st:  # the actor's statistics travel as one vector per iteration (packed messages)
                    v = st.pop("_sA")
                    st.update({k_: v[:, i_] for i_, k_ in enumerate(SA_KEYS)})
                lt_state["n_mismatch"] += float(np.sum(st["n_mismatch"]))
                if log.add(it_l, st, avg_l, extra=extra_l) >= cfg.max_minutes > 0 and not lt_state["stop"]:
                    print(f"time budget {cfg.max_minutes} min reached at it {it_l}", flush=True)
                    lt_state["stop"] = True
        except Exception as e:  # noqa: BLE001  (re-raised after the loop)
            lt_state["error"], lt_state["stop"] = e, True

    th_log = threading.Thread(target=log_loop, daemon=True)
    if lt:
        th_log.start()

    # TRACK LAYOUT, XMIMIC_DISPATCH_THREADS=1: every GPU gets its dispatches from its own host thread. A dispatch walks the
    # whole compiled program on the host (measured: 12 to 18 ms for the policy update, 6 to 11 ms for the world-model and
    # critic programs), and with all of them on the main thread the host bounds the iteration. The programs, the messages
    # and their order are unchanged: the world-model GPU's round of iteration i (world-model updates on the actor's rows
    # of i-1, critic phase of policy update i-1) is only dispatched side by side with policy update i instead of after
    # it, and the actor thread gets the new policy right after the policy dispatch.
    thr = os.environ.get("XMIMIC_DISPATCH_THREADS", "0") == "1"
    stW = {"cW": cW, "cC": cC if co else None}
    st2 = {"c2": c2} if split else None

    p_prof = os.environ.get("XMIMIC_PAIR_PROF", "0") == "1"
    sc_stay = os.environ.get("XMIMIC_SC_STAY", "0") == "1" and st_host
    host_w = {k: [] for k in ("wm_disp", "wm_card", "crit_disp", "crit_card", "puts", "cpu")}  # world-model thread, per round
    host_2 = {k: [] for k in ("disp", "card", "put", "cpu")}  # learner 2's thread, per pass (cpu = thread CPU time of the dispatch)
    p_serial = os.environ.get("XMIMIC_PAIR_SERIAL", "0") == "1"  # generation 10: learner 2's dispatch after learner 1's
    host_p = {k: [] for k in ("grad_disp", "grad_card", "sub_wb", "apply1", "wait_l2", "apply2", "apply_card", "put_pi2", "wait_wa", "wait_wb", "grad_cpu")}

    def w_round(msg_w, crit_msg, cx=0):
        if cap_lock is None:
            return w_round_(msg_w, crit_msg, cx)
        with cap_lock:
            out = w_round_(msg_w, crit_msg, cx)
            if cap_block:
                jax.block_until_ready(stW["cW"])
                if stW["cC"] is not None:
                    jax.block_until_ready(stW["cC"])
            return out

    def w_round_(msg_w, crit_msg, cx=0):
        """World-model GPU, one iteration: the world-model updates on the replica with the actor's rows, then the critic
        phase of the previous policy update. Returns the messages for the policy learners."""
        w0, wc0 = pc(), time.thread_time()
        stW["cW"], msg_wm_new, sW = wm_c(stW["cW"], msg_w)
        w1 = pc()
        if p_prof:
            jax.block_until_ready(msg_wm_new)
        w2 = w3 = w4 = pc()
        out_c = None
        if wm_first and not split:
            msg_wm_new = put(msg_wm_new, devL)
        if co and crit_msg is not None:
            if crit2:  # cx 1 = the fit of a pair's second update on devC2, cx 0 = of its first update on devC
                c_fn, c_w, d_at, d_to = (crit_c2, consts_W2, devC2, devC) if cx else (crit_c, consts_W, devC, devC2)
                cC_n, msg_c_new, sC_new = c_fn(c_w, put(stW["cC"], d_at), *crit_msg)
                stW["cC"] = put(cC_n, d_to)  # to the GPU of the next fit, while other work goes on
            else:
                stW["cC"], msg_c_new, sC_new = crit_c(consts_W, stW["cC"], *crit_msg)
            w3 = pc()
            if p_prof:
                jax.block_until_ready(msg_c_new)
            w4 = pc()
            # (XMIMIC_SC_STAY=1, generation 9: the critic's statistics stay on the critic's card. jax.device_put of a small
            # array blocks until its program is done, so this hand-over held the world-model thread for the whole critic fit.
            # Only with the statistics on the host, which fetches them from any card.)
            if crit2 and cx:  # (the pair pass reads only the statistics of this fit: its critic is not sent to the learners)
                out_c = (None, sC_new if sc_stay else put(sC_new, devL), None)
            else:
                out_c = (put(msg_c_new, devL), sC_new if sc_stay else put(sC_new, devL), put(msg_c_new, devL2) if split else None)
        if wm_first and not split:
            return msg_wm_new, None, sW, out_c
        out_w = put(msg_wm_new, devL), (put(msg_wm_new, devL2) if split else None), sW, out_c
        for k_, v_ in zip(host_w, (w1 - w0, w2 - w1, w3 - w2, w4 - w3, pc() - w4, time.thread_time() - wc0)):
            host_w[k_].append(v_)
        return out_w

    def wait_done(x_):
        """XMIMIC_PERSIST (4): until the last call of a gradient stage is done. A poll of its own result: jax.block_until_ready
        waits for everything that is queued on the card (MEASURED), also the critic fit and the update behind the stage."""
        a_ = jax.tree.leaves(x_)[0]
        if not hasattr(a_, "is_ready"):  # (an older jax: the wait for the whole card)
            return jax.block_until_ready(x_)
        while not a_.is_ready():
            time.sleep(5e-5)

    def wm_only(msg_w, send):
        """XMIMIC_PERSIST (6): one world-model round alone. Only the second round of a pass sends its world model."""
        w0 = pc()
        stW["cW"], m_, sW = wm_c(stW["cW"], msg_w)
        w1 = pc()
        out_w = (put(m_, devL), put(m_, devL2), sW) if send else (None, None, sW)
        host_w["wm_disp"].append(w1 - w0)
        host_w["puts"].append(pc() - w1)
        return out_w

    def c_fit(cx, crit_msg):
        """XMIMIC_PERSIST (5): one critic fit in the critic's own thread (cx 0: of a pass's first update on devC, its critic
        goes to the learners. cx 1: of its second update on devC2). The calls of w_round_ with two critic cards. The statistics
        stay on the fit's card when the host fetches them (a copy of a small array waits for the fit)."""
        c0 = pc()
        c_fn, c_w, d_at, d_to = (crit_c2, consts_W2, devC2, devC) if cx else (crit_c, consts_W, devC, devC2)
        cC_n, msg_c_new, sC_new = c_fn(c_w, put(stW["cC"], d_at), *crit_msg)
        stW["cC"] = put(cC_n, d_to)
        c1 = pc()
        s_ = sC_new if (sc_stay or st_host) else put(sC_new, devL)
        out_c = (None, s_, None) if cx else (put(msg_c_new, devL), s_, put(msg_c_new, devL2))
        host_w["crit_disp"].append(c1 - c0)
        return out_c

    def l2_round(pi2, msg_l2, msg_wm2, msg_c2):
        """Policy learner 2, one iteration: its gradient stage, the gradient sent to learner 1."""
        l0, lc0 = pc(), time.thread_time()
        if persist:
            wait_done(last[2])  # (4)
            st2["c2"], g2, s2, crit2 = fg_c(consts_L2, st2["c2"], hold("Q", pi2), hold("L", msg_l2), hold("M", msg_wm2), hold("C", msg_c2), last[2])
            last[2], st2["n"] = (g2, crit2), st2.get("n", 0) + 1
            if os.environ.get("XMIMIC_PAIR_AHEAD", "0") == "1":  # a first poll now (see XMIMIC_PAIR_AHEAD below)
                getattr(jax.tree.leaves(g2)[0], "is_ready", bool)()
            crit2 = hold("K%d" % (st2["n"] & 1), crit2)  # (3): two holders in turn, the fit of the last pass still reads the other one
        else:
            st2["c2"], g2, s2, crit2 = fg_c(consts_L2, st2["c2"], pi2, msg_l2, msg_wm2, msg_c2)
        l1, lc1 = pc(), time.thread_time()
        if p_prof:
            jax.block_until_ready(g2)
        l2_ = pc()
        out2 = put((g2, s2), devL), crit2
        for k_, v_ in zip(host_2, (l1 - l0, l2_ - l1, pc() - l2_, lc1 - lc0)):
            host_2[k_].append(v_)
        return out2

    # TRACK LAYOUT tests of one question: do stable buffer addresses on the learner cards shorten the learner dispatch
    # (TRACK PROFILE counted 596 re-recordings of cuBLAS calls per iteration)?
    # XMIMIC_RUNAHEAD=0: the main thread waits for policy update n (not n-1) before it dispatches update n+1.
    # XMIMIC_LEARNER_HOLD=K: the main thread keeps the policy card's messages and outputs of the last K iterations and
    # drops the oldest at one fixed point. XMIMIC_WM_FIRST=1: the world-model card sends the world model before the
    # critic (the copies leave a card in call order, and the world model is ready about 5 ms before the critic).
    strict = os.environ.get("XMIMIC_RUNAHEAD", "1") == "0"
    l_hold, l_ring = int(os.environ.get("XMIMIC_LEARNER_HOLD", "0")), []
    wm_first = os.environ.get("XMIMIC_WM_FIRST", "0") == "1"
    # XMIMIC_ACTOR_LAG=1 (generation 6, label ALGO, a screen): actor iteration it+1 acts with the policy of update it-1
    # instead of update it. This is the staleness that a loop needs to pass the chain bound (actor program + policy
    # update) / 2: with it the actor never waits for the update that runs on its last batch.
    a_lag, pi_lag = os.environ.get("XMIMIC_ACTOR_LAG", "0") == "1", pi_w
    assert not (a_lag and split), "XMIMIC_ACTOR_LAG is not wired for AWLL"
    exW = concurrent.futures.ThreadPoolExecutor(1) if thr else None
    exL2 = concurrent.futures.ThreadPoolExecutor(1) if thr and split else None
    exC, fC = concurrent.futures.ThreadPoolExecutor(1) if persist else None, None  # (5): fC = the fit of the last pass's second update
    # TRACK LEARNER generation 20, XMIMIC_PAIR_AHEAD=1 (MACH: the same programs on the same inputs in the same order. With
    # XMIMIC_PERSIST=1 and XMIMIC_STATS_HOST=1). WHY: at the end of a pass the main thread waited until learner 1's card was
    # idle (the run-ahead limit) and then read the last pass's statistics, and only then dispatched the next gradient stage
    # (holders + 1.5 ms). MEASURED on four L40S: the card that bounds the pass (gradient stage, update, critic fit, update)
    # stood idle for 3.6 to 4.9 ms of every 52 ms pass. HOW: no wait at the end of a pass (the pass is paced by the critic
    # fit's result and by wait_done), and the statistics of the passes before are read right after the dispatch of this pass's
    # first update, where the main thread waits for the gradient stages anyway (a read waits for the queue of its card).
    ahead = bool(persist) and st_host and os.environ.get("XMIMIC_PAIR_AHEAD", "0") == "1"
    if ahead:
        print("XMIMIC_PAIR_AHEAD=1: the next gradient stage is dispatched behind the last update, the statistics are read behind it", flush=True)
    while it < cfg.iterations and not stop:
        t1 = pc()
        if pair:  # ONE PASS = ONE PAIR: the updates it and it+1 on the batches msg_l (learner 1) and msg_lb (learner 2)
            if persist:  # (6): both world-model rounds of the pass (rows of batch k, then of batch k+1)
                fW, fWb = exW.submit(wm_only, msg_w, False), exW.submit(wm_only, msg_wb, True)
            else:
                fW = exW.submit(w_round, msg_w, crit_msg, 1)  # rows of batch k, critic phase of the last pair's second update
            if not p_serial:
                f2 = exL2.submit(l2_round, pi2, msg_l2b, msg_wm2, msg_c2)  # learner 2: gradient of update it+1
            gc0 = time.thread_time()
            if persist and unify_pair:  # learner 1: unified pair_grads, every buffer at its old address
                wait_done(last[1])  # (4)
                c1, gp1, _, crit_a = pol_c(consts_L, c1, hold("p1", pi_lead), hold("l", msg_l), hold("m", msg_wm), hold("c", msg_c), last[1])
                last[1] = (gp1, crit_a)
            elif persist:  # learner 1: gradient of update it, every buffer at its old address
                wait_done(last[1])  # (4)
                gp1, crit_a = last[1] = pol_c(consts_L, hold("P", p_of(cL)), hold("l", msg_l), hold("m", msg_wm), hold("c", msg_c), last[1])
            elif unify_pair:
                c1, gp1, _, crit_a = pol_c(consts_L, c1, pi_lead, msg_l, msg_wm, msg_c)
            else:
                gp1, crit_a = pol_c(consts_L, cL, msg_l, msg_wm, msg_c)  # learner 1: gradient of update it
            host_p["grad_cpu"].append(time.thread_time() - gc0)
            if p_serial:  # XMIMIC_PAIR_SERIAL=1: the two gradient dispatch walks one after the other
                f2 = exL2.submit(l2_round, pi2, msg_l2b, msg_wm2, msg_c2)
            p1 = pc()
            if p_prof:
                jax.block_until_ready(gp1)
            p2 = pc()
            if persist:
                fCa = exC.submit(c_fit, 0, (put(crit_a, devC),))  # critic phase of update it
            else:
                fWb = exW.submit(w_round, msg_wb, (put(crit_a, devC),))  # rows of batch k+1, critic phase of update it
            p3 = pc()
            cL, pi_a, avg_a, sLa = la_c(cL, gp1, msg_l)[:4]  # update it
            avg_state_a = avg_tree(cL)  # retain the first update's full-precision checkpoint state
            p4 = pc()
            if ahead:
                getattr(jax.tree.leaves(last[1])[0], "is_ready", bool)()  # a first poll now: wait_done of the next pass then stands behind this stage only
                for i_ in range(n_h[0], len(acc)):  # the statistics of the passes before this one (each read waits for its card)
                    acc[i_] = jax.device_get(acc[i_])
                n_h[0] = len(acc)
            g2_d, crit_b = f2.result()
            p5 = pc()
            o2_ = la_c(cL, g2_d[0], msg_lb)  # update it+1 (its gradient is one update old, or at the predicted policy)
            cL, pi_new, avg_new, sL = o2_[:4]
            if unify_pair:
                pi_lead = pi_new
            p6 = pc()
            if p_prof:
                jax.block_until_ready(pi_new)
            p7 = pc()
            pi2 = put(o2_[4] if lwp > 0 else pi_new, devL2)
            t2 = pc()
            if it + 2 < cfg.iterations and not stop:
                q_pi.put(pi_new)  # the next two actor iterations act with this pair's policy
                q_pi.put(pi_new)
            if persist:
                (_, _, sWa), out_ca = fW.result(), (fC.result() if fC is not None else None)
                p8 = pc()
                (msg_wm_n, msg_wm2_n, sW), out_c = fWb.result(), fCa.result()
            else:
                _, _, sWa, out_ca = fW.result()
                p8 = pc()
                msg_wm_n, msg_wm2_n, sW, out_c = fWb.result()
            for k_, v_ in zip(host_p, (p1 - t1, p2 - p1, p3 - p2, p4 - p3, p5 - p4, p6 - p5, p7 - p6, t2 - p7, p8 - t2, pc() - p8)):
                host_p[k_].append(v_)
            sCa = out_ca[1] if out_ca is not None else sC
            if out_c is not None:
                msg_c, sC, msg_c2 = out_c
            crit_msg = (put(crit_b, devC2 if crit2 else devC),)
            if persist:
                fC = exC.submit(c_fit, 1, crit_msg)  # (5): critic phase of update it+1
            t3 = pc()
            res = q_msg.get()  # actor iteration it
            res_b = q_msg.get() if res is not None else None  # actor iteration it+1
            if res is None or res_b is None:
                raise actor_state["error"]
            sAa = res[1][0][-len(SA_KEYS) :] if ride else res[2]
            sA = res_b[1][0][-len(SA_KEYS) :] if ride else res_b[2]
            msg_w, msg_l = res[:2]
            msg_wb, msg_lb, msg_l2b = res_b[0], res_b[1], res_b[3]
            t4 = pc()
            msg_wm, msg_wm2 = msg_wm_n, msg_wm2_n
            halves = ((sAa, sWa, sLa, sCa, avg_a, avg_state_a), (sA, sW, sL, sC, avg_new, avg_tree(cL)))
        else:
            if thr:
                fW = exW.submit(w_round, msg_w, crit_msg)
                if split:
                    f2 = exL2.submit(l2_round, pi2, msg_l2, msg_wm2, msg_c2)
            if split:  # both gradient stages side by side, then learner 1's update stage on the two gradients
                g1, st1, crit_new = pol_c(consts_L, cL, msg_l, msg_wm, msg_c)
                g2_d, crit_new2 = f2.result() if thr else l2_round(pi2, msg_l2, msg_wm2, msg_c2)
                cL, pi_new, avg_new, sL = la_c(cL, g1, g2_d[0], st1, g2_d[1], msg_l)
                pi2 = put(pi_new, devL2)
            elif co:  # policy update on actor iteration it-1's batch, bootstrapping with the critic fitted on update it-2
                cL, pi_new, avg_new, sL, crit_new = pol_c(consts_L, cL, msg_l, msg_wm, msg_c)
                if l_hold:
                    l_ring.append((msg_l, msg_wm, msg_c, pi_new, avg_new, crit_new, crit_msg))
            else:
                cL, pi_new, avg_new, sL = pol_c(consts_L, cL, msg_l, msg_wm)
            t2 = pc()
            if a_lag:  # XMIMIC_ACTOR_LAG=1: the actor acts with the policy of the update BEFORE this one (one update staler)
                pi_new, pi_lag = pi_lag, pi_new
            if thr and it + 1 < cfg.iterations and not stop:
                q_pi.put(pi_new)  # at once: the actor thread goes on while this thread finishes the iteration's hand-overs
            # world-model updates on the replica with actor iteration it-1's rows, and the critic phase of policy update it-1
            msg_wm_n, msg_wm2_n, sW, out_c = fW.result() if thr else w_round(msg_w, crit_msg)
            if out_c is not None:
                msg_c, sC, msg_c2 = out_c
                if "feat_err" in sC:  # XMIMIC_CRIT_FEAT_W=2: print the comparison now and then, keep the statistics as they were
                    c_ = {k_: sC[k_] for k_ in ("feat_err", "feat_max", "feat_neq", "feat_n", "feat_err_mean")}
                    sC = {"v": sC["v"]}
                    if it < 3 or it % 250 == 0:
                        c_ = {k_: float(v_) for k_, v_ in jax.device_get(c_).items()}
                        print(f"CRIT_FEAT_CHECK it {it}: largest abs difference {c_['feat_err']:.3e}, mean {c_['feat_err_mean']:.3e}, largest abs "
                              f"feature {c_['feat_max']:.3e}, differing entries {int(c_['feat_neq'])} of {int(c_['feat_n'])}", flush=True)  # fmt: skip
            if co:
                crit_msg = put((crit_new, crit_new2) if split else (crit_new,), devC)
            t3 = pc()
            if not thr and it + 1 < cfg.iterations and not stop:
                q_pi.put(pi_new)  # actor iteration it+1 acts with this update's policy (copied to its GPU by the actor thread)
            res = q_msg.get()  # actor iteration it
            if res is None:
                raise actor_state["error"]
            if put_async:
                res = res.result()
            msg_w, msg_l, sA = res[:3]
            if pk_on and ride:
                sA = msg_l[0][-len(SA_KEYS) :]
            t4 = pc()
            msg_wm, msg_wm2 = msg_wm_n, msg_wm2_n
            if split:
                msg_l2 = res[3]
            halves = ((sA, sW, sL, sC, avg_new, avg_tree(cL)),)
        for sA, sW, sL, sC_h, avg_h, avg_state_h in halves:  # the bookkeeping of one update
            acc.append({**({"_sA": sA} if pk_on else sA), **sW, **sL, **(sC_h if co else {})})
            it += 1
            if pending is not None:
                if log.add(*pending[:3], extra=pending[3]) >= cfg.max_minutes > 0:
                    print(f"time budget {cfg.max_minutes} min reached at it {pending[0]}", flush=True)
                    stop = True
                pending = None
            extra = hand_off(it, avg_h, q_focus.put)
            if lt and lt_state["stop"]:
                stop = True
            if lt and (it % cfg.log_every == 0 or it >= cfg.iterations or stop):
                # the last iteration's statistics tell the watcher when the interval is done on the devices
                log.submitted(it, acc[-1])
                q_log.put((it, acc, flat_j(avg_state_h), extra))
                acc = []
            elif it % cfg.log_every == 0 or it >= cfg.iterations or stop:
                if st_host:  # all on the host (this waits for the iteration's programs once per log line)
                    for i_ in range(n_h[0], len(acc)):
                        acc[i_] = jax.device_get(acc[i_])
                    stk = jax.tree.map(lambda *x: np.stack(x), *acc)
                else:
                    stk = _stack(acc)
                if pk_on:  # the actor's statistics travel as one vector per iteration
                    v = stk.pop("_sA")
                    stk.update({k_: v[:, i_] for i_, k_ in enumerate(SA_KEYS)})
                pending = (it, stk, flat_j(avg_state_h), extra)
                log.submitted(it, pending[1])
                n_mismatch = n_mismatch + (float(np.sum(pending[1]["n_mismatch"])) if st_host else jnp.sum(pending[1]["n_mismatch"]))
                acc, n_h[0] = [], 0
        t5 = pc()
        if strict:  # the policy learner has finished THIS iteration
            jax.block_until_ready(sL["pi"])
        elif prev_sL is not None and not ahead:  # run-ahead limit: the policy learner has finished the previous iteration
            jax.block_until_ready(prev_sL)
        prev_sL = sL["pi"]
        n_new = 2 if pair else 1  # (the pair form dispatched two updates in this pass)
        if st_host and not ahead and len(acc) > n_new:  # the statistics of the iterations before this pass: computed by now, off the cards
            for i_ in range(n_h[0], len(acc) - n_new):
                acc[i_] = jax.device_get(acc[i_])
            n_h[0] = max(n_h[0], len(acc) - n_new)
        if len(l_ring) > l_hold:
            l_ring.pop(0)  # the only place where the policy card's message buffers are freed
        for k, v in zip(host, (t2 - t1, t3 - t2, t4 - t3, t5 - t4, pc() - t5)):
            host[k].append(v)
        if trace and (it <= 6 or it in (10, 20, 50, 51, 52, 100)):
            print(f"T0_TRACE iteration {it} dispatched {time.time() - t0:.3f} s (pol {t2 - t1:.3f} wm {t3 - t2:.3f} wait {t4 - t3:.3f} "
                  f"rest {t5 - t4:.3f} run-ahead {pc() - t5:.3f})", flush=True)
    q_pi.put(None)
    th.join()
    print(f"warp graph captures in the loop: {n_cap[0] - cap0} (before it: {cap0}), host time inside them {n_cap[1] - cap0_s:.2f} s "
          f"= {1e3 * (n_cap[1] - cap0_s) / max(it, 1):.2f} ms per iteration", flush=True)  # fmt: skip
    if recap:
        print(f"recapture: stored Warp graphs dropped {n_recap[0]} times (every {recap} actor iterations)", flush=True)
    for ex in (exW, exL2, exP, exC):
        if ex is not None:
            ex.shutdown()
    cA, cW = actor_state["cA"], stW["cW"]
    if pending is not None:
        log.add(*pending[:3], extra=pending[3])
    if lt:
        q_log.put(None)
        th_log.join()
        if lt_state["error"] is not None:
            raise lt_state["error"]
        n_mismatch = lt_state["n_mismatch"]
    log.close()
    run_split_check(f"after {it} iterations")
    _finish(prober, t0, it)
    print(f"collection counts: host schedule != device step_acc in {int(n_mismatch)} iterations", flush=True)
    print("main-thread ms per iteration (median / mean): " + ", ".join(
        f"{k} {1e3 * float(np.median(v)):.2f} / {1e3 * float(np.mean(v)):.2f}" for k, v in host.items()), flush=True)
    for name_, h_ in (("pair-pass main thread ms per pass", host_p), ("world-model thread ms per round", host_w), ("learner-2 thread ms per pass", host_2)):
        if any(h_.values()):
            print(f"{name_} (median / mean): " + ", ".join(
                f"{k} {1e3 * float(np.median(v[len(v) // 4:])):.2f} / {1e3 * float(np.mean(v[len(v) // 4:])):.2f}" for k, v in h_.items() if v), flush=True)
    print("actor-thread ms per iteration (median / mean): " + ", ".join(
        f"{k} {1e3 * float(np.median(v)):.2f} / {1e3 * float(np.mean(v)):.2f}" for k, v in host_a.items() if v), flush=True)
    if os.environ.get("XMIMIC_CHECK_REPLICA") == "1":  # the replica must equal the actor's buffer except the last rows
        bA, bW, n_last = jax.device_get(cA["buf"]), jax.device_get(cW_buf(cW) if pcw_on else cW["buf"]), int(jax.device_get(msg_w["n"]))
        T = bA["s"].shape[0]
        fresh = (int(bW["ptr"]) + np.arange(n_last)) % T
        keep = np.setdiff1d(np.arange(T), fresh)
        bad = [k for k in rb.FIELDS if not np.array_equal(bA[k][keep], bW[k][keep])]
        ok = not bad and (int(bW["ptr"]) + n_last) % T == int(bA["ptr"])
        print(f"replica check: actor ptr {int(bA['ptr'])} size {int(bA['size'])}, replica ptr {int(bW['ptr'])} size "
              f"{int(bW['size'])}, last n {n_last}: {'replica == actor buffer' if ok else 'MISMATCH ' + str(bad)}", flush=True)
