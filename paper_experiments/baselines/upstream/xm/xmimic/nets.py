"""World model, policy (motion encoder + shared decoder) and critic as pure functions on parameter pytrees, a port of
blinkmimic/networks.py.

Matmuls take bf16 inputs and accumulate in fp32 (BlinkMimic's --amp bf16); LayerNorm, normalizers, the state integration
and everything outside the MLPs stay fp32. Running normalizers are separate "buffer" pytrees: they are updated from data,
never by gradients, and are part of the policy's weight average (torch AveragedModel with use_buffers=True).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .mdp import invariant_features
from .rot import mm3, mv3, so3_exp, so3_log, tr3, yaw_mat

BF16 = jnp.bfloat16
# Matmul output dtype. The trainer sets bfloat16, as torch autocast does: the cotangent that reaches each matmul is then
# bf16 too, and JAX's transpose rule keeps the backward GEMMs on bf16 tensor cores (with float32 outputs every backward GEMM
# becomes float32 x float32, TF32 at best). The evaluator keeps the float32 default.
MM_OUT = jnp.float32


# ---------------------------------------------------------------- TRACK NN options (set by configure, like MM_OUT)
ACTS = {"elu": jax.nn.elu, "silu": jax.nn.silu, "gelu": jax.nn.gelu, "relu": jax.nn.relu, "mish": jax.nn.mish, "tanh": jnp.tanh}
PI_ACT, WM_ACT, CRITIC_ACT = jax.nn.elu, jax.nn.silu, jax.nn.elu
NORM_EPS = 1e-5


def configure(cfg):
    """Set the activations from a Config or from a checkpoint's args dict (runs without these fields keep the defaults)."""
    global PI_ACT, WM_ACT, CRITIC_ACT
    get = (lambda k, d: cfg.get(k, d)) if isinstance(cfg, dict) else (lambda k, d: getattr(cfg, k, d))
    PI_ACT, WM_ACT, CRITIC_ACT = ACTS[get("pi_act", "elu")], ACTS[get("wm_act", "silu")], ACTS[get("critic_act", "elu")]


def rms_norm(h, g):
    """RMSNorm (arXiv 1910.07467): no mean subtraction, one row reduction, a gain and no bias."""
    return h * jax.lax.rsqrt((h * h).mean(-1, keepdims=True) + NORM_EPS) * g


def dyt(h, a, g, b):
    """Dynamic Tanh (arXiv 2503.10622): g * tanh(a h) + b, elementwise, no reduction."""
    return jnp.tanh(a * h) * g + b


# ---------------------------------------------------------------- MLPs
def mlp_init(key, sizes: list[int], layer_norm: bool = False, norm: str = "none"):
    """torch.nn.Linear's default init (U(+-1/sqrt(fan_in)) for weights and biases); weights stored (in, out).
    norm: ln | rms | dyt after every hidden layer, ln1 | rms1 | dyt1 after the first hidden layer only (layer_norm = ln)."""
    layers = []
    keys = jax.random.split(key, len(sizes) - 1)
    for k, (i, o) in zip(keys, zip(sizes[:-1], sizes[1:])):
        kw, kb = jax.random.split(k)
        bound = 1.0 / np.sqrt(i)
        layer = {"w": jax.random.uniform(kw, (i, o), minval=-bound, maxval=bound), "b": jax.random.uniform(kb, (o,), minval=-bound, maxval=bound)}
        layers.append(layer)
    if layer_norm:
        norm = "ln"
    kind = norm[:-1] if norm.endswith("1") else norm
    for layer in () if kind == "none" else (layers[:1] if norm.endswith("1") else layers[:-1]):
        n = layer["b"].shape[0]
        if kind == "ln":
            layer["ln_g"], layer["ln_b"] = jnp.ones(n), jnp.zeros(n)
        elif kind == "rms":
            layer["rms_g"] = jnp.ones(n)
        elif kind == "dyt":
            layer["dyt_a"], layer["dyt_g"], layer["dyt_b"] = jnp.ones(1), jnp.ones(n), jnp.zeros(n)
        else:
            raise ValueError(norm)
    return layers


def mlp_pack(layers):
    """TRACK PHYSICS generation 24: the part of mlp_apply that does not change while the weights stay (a collection loop):
    every weight as bf16 with the zero rows and zero columns that XLA adds for its GEMM (each side to a multiple of 8).
    Done once in front of the loop, a step then has no cast and no pad kernel of a weight. The numbers are the same."""
    return [{**layer, "w": jnp.pad(layer["w"].astype(BF16), ((0, -layer["w"].shape[0] % 8), (0, -layer["w"].shape[1] % 8)))}
            for layer in layers]  # fmt: skip


def mlp_apply(layers, x, act, out_dtype=jnp.float32):
    """Linear (bf16 matmul) -> [LayerNorm] -> activation for every layer but the last."""
    h = x
    for i, layer in enumerate(layers):
        w, nb = layer["w"], layer["b"].shape[0]
        if w.shape[0] > h.shape[-1]:  # a weight of mlp_pack: its zero rows meet zero columns of the input
            h = jnp.pad(h, [(0, 0)] * (h.ndim - 1) + [(0, w.shape[0] - h.shape[-1])])
        h = jnp.dot(h.astype(BF16), w.astype(BF16), preferred_element_type=MM_OUT)
        if w.shape[1] > nb:  # a weight of mlp_pack: its zero columns are cut
            h = h[..., :nb]
        h = h.astype(jnp.float32) + layer["b"]
        if i == len(layers) - 1:
            return h.astype(out_dtype)
        if "ln_g" in layer:
            mu = h.mean(-1, keepdims=True)
            var = ((h - mu) ** 2).mean(-1, keepdims=True)
            h = (h - mu) * jax.lax.rsqrt(var + 1e-5) * layer["ln_g"] + layer["ln_b"]
        elif "rms_g" in layer:
            h = rms_norm(h, layer["rms_g"])
        elif "dyt_a" in layer:
            h = dyt(h, layer["dyt_a"], layer["dyt_g"], layer["dyt_b"])
        h = act(h)


def muon_mask(layers):
    """True for the hidden weight matrices (every Linear except the first and last), as blinkmimic.optim.MuonAdam."""
    return [{k: (k == "w" and 0 < i < len(layers) - 1) for k in layer} for i, layer in enumerate(layers)]


# ---------------------------------------------------------------- running normalizer
def rn_init(dim: int):
    return {"mean": jnp.zeros(dim), "var": jnp.ones(dim), "count": jnp.zeros(())}


def rn_update(st, x, max_count: float = 2e8):
    """blinkmimic RunningNorm.update (no_sync form): merge the batch statistics until max_count samples, then freeze."""
    x = x.reshape(-1, x.shape[-1]).astype(jnp.float32)
    n = x.shape[0]
    m, v = x.mean(0), x.var(0)
    cnt = st["count"]
    tot = cnt + n
    delta = m - st["mean"]
    mean = st["mean"] + delta * n / tot
    var = (st["var"] * cnt + v * n + delta**2 * cnt * n / tot) / tot
    live = (cnt < max_count) & jnp.all(jnp.isfinite(mean)) & jnp.all(jnp.isfinite(var))
    return {"mean": jnp.where(live, mean, st["mean"]), "var": jnp.where(live, var, st["var"]), "count": jnp.where(live, tot, cnt)}


def rn_update_fused(st, x, count=None, max_count: float = 2e8):
    """rn_update with ONE reduction kernel (TRACK PHYSICS generation 12, XMIMIC_RN_FUSE=1): the sums of (x - c) and
    (x - c)^2 around the running mean c in one variadic reduce. In real numbers the same batch mean and variance
    (var = E[(x - c)^2] - (m - c)^2), so the same merge. ``count`` = a running count shared by several normalizers that
    are always updated together (collect_step's five): then no count kernel of its own is emitted."""
    x = x.reshape(-1, x.shape[-1]).astype(jnp.float32)
    n = x.shape[0]
    c = st["mean"]
    d = x - c
    z = np.float32(0)
    s1, s2 = jax.lax.reduce((d, d * d), (z, z), lambda p, q: (p[0] + q[0], p[1] + q[1]), (0,))
    delta = s1 / n
    v = s2 / n - delta * delta
    cnt = st["count"] if count is None else count
    tot = cnt + n
    mean = c + delta * n / tot
    var = (st["var"] * cnt + v * n + delta**2 * cnt * n / tot) / tot
    live = (cnt < max_count) & jnp.all(jnp.isfinite(mean)) & jnp.all(jnp.isfinite(var))
    return {"mean": jnp.where(live, mean, c), "var": jnp.where(live, var, st["var"]), "count": jnp.where(live, tot, cnt)}


def rn_update_packed(sts, xs, count, max_count: float = 2e8):
    """rn_update_fused for several normalizers that see the same rows and share the running ``count``: the inputs side by
    side along the feature axis, so ONE subtract kernel, ONE reduce and ONE merge for all (TRACK PHYSICS generation 20).
    Every column sees the same sums as in rn_update_fused: bitwise equal."""
    x = jnp.concatenate([v.reshape(-1, v.shape[-1]).astype(jnp.float32) for v in xs], -1)
    st = {"mean": jnp.concatenate([s["mean"] for s in sts]), "var": jnp.concatenate([s["var"] for s in sts])}
    out = rn_update_fused(st, x, count=count, max_count=max_count)
    cut = np.cumsum([s["mean"].shape[0] for s in sts])[:-1]
    return [{"mean": m, "var": v, "count": out["count"]} for m, v in zip(jnp.split(out["mean"], cut), jnp.split(out["var"], cut))]


def rn_apply(st, x, eps: float = 1e-2):
    return (x - st["mean"]) / jnp.sqrt(st["var"] + eps**2)


def rn_std(st, eps: float = 1e-2):
    return jnp.sqrt(st["var"] + eps**2)


# ---------------------------------------------------------------- world model (semi-implicit, BlinkMimic --wm_structured)
# The world model predicts normalized state increments in the root (heading) frame. Positions are integrated with a
# semi-implicit drift from the old and new velocities; the network predicts only the residual.
DRIFT_W = 0.625  # (n + 1) / (2 n) for n = 4 semi-implicit substeps


def wm_init(key, in_dim: int, out_dim: int, hidden=(1024, 1024, 1024), norm: str = "ln"):
    layers = mlp_init(key, [in_dim, *hidden, out_dim], norm=norm)
    layers[-1]["w"] = jnp.zeros_like(layers[-1]["w"])
    layers[-1]["b"] = jnp.zeros_like(layers[-1]["b"])
    return {"net": layers}, {"in_norm": rn_init(in_dim), "out_norm": rn_init(out_dim), "inc_norm": rn_init(out_dim)}


def wm_inputs(S, a, xi_n, strapdown: bool = False):
    return jnp.concatenate((invariant_features(S, strapdown=strapdown), a, xi_n), -1)


def _drift(S, v1, w1, qd1, dt, strapdown: bool = False):
    p, R, v, w, q, qd = S
    a, b = dt * (1 - DRIFT_W), dt * DRIFT_W
    H = R if strapdown else yaw_mat(R)
    return mv3(tr3(H), a * v + b * v1), mv3(tr3(R), a * w + b * w1), a * qd + b * qd1


def increments(S, S1, strapdown: bool = False):
    p, R, v, w, q, qd = S
    p1, R1, v1, w1, q1, qd1 = S1
    Rt = tr3(R)
    Ht = Rt if strapdown else tr3(yaw_mat(R))
    return jnp.concatenate((mv3(Ht, p1 - p), so3_log(mm3(Rt, R1)), mv3(Rt, v1 - v), mv3(Rt, w1 - w), q1 - q, qd1 - qd), -1)


def wm_targets(S, S1, dt, strapdown: bool = False):
    inc = increments(S, S1, strapdown=strapdown)
    J = S[4].shape[-1]
    dp, dth, dv, dw, dq, dqd = jnp.split(inc, np.cumsum([3, 3, 3, 3, J])[:5], -1)
    gp, gth, gq = _drift(S, S1[2], S1[3], S1[5], dt, strapdown=strapdown)
    return jnp.concatenate((dp - gp, dth - gth, dv, dw, dq - gq, dqd), -1)


def wm_integrate(S, d, dt, strapdown: bool = False):
    p, R, v, w, q, qd = S
    J = q.shape[-1]
    dp, dth, dv, dw, dq, dqd = jnp.split(d, np.cumsum([3, 3, 3, 3, J])[:5], -1)
    v1, w1, qd1 = v + mv3(R, dv), w + mv3(R, dw), qd + dqd
    gp, gth, gq = _drift(S, v1, w1, qd1, dt, strapdown=strapdown)
    H = R if strapdown else yaw_mat(R)
    return p + mv3(H, dp + gp), mm3(R, so3_exp(dth + gth)), v1, w1, q + dq + gq, qd1


def wm_step(params, bufs, S, a, xi_n, dt, strapdown: bool = False):
    """One imagined control step: state, action and normalized sim context -> next state."""
    y = mlp_apply(params["net"], rn_apply(bufs["in_norm"], wm_inputs(S, a, xi_n, strapdown=strapdown)), WM_ACT)
    return wm_integrate(S, y * rn_std(bufs["out_norm"], 1e-4) + bufs["out_norm"]["mean"], dt, strapdown=strapdown)


def state_error(S_hat, S, strapdown: bool = False):
    """Prediction error in the true state's root frame (the world-model loss before normalization)."""
    p, R, v, w, q, qd = S
    ph, Rh, vh, wh, qh, qdh = S_hat
    Rt = tr3(R)
    Ht = Rt if strapdown else tr3(yaw_mat(R))
    return jnp.concatenate((mv3(Ht, ph - p), so3_log(mm3(Rt, Rh)), mv3(Rt, vh - v), mv3(Rt, wh - w), qh - q, qdh - qd), -1)


# ---------------------------------------------------------------- policy
def pi_init(key, obs_dim: int, goal_dim: int, act_dim: int, hist: int, z_dim: int = 32,
            enc_hidden=(2048, 1024, 512, 256), dec_hidden=(2048, 1024, 512, 256), norm: str = "none", out_gain: float = 0.01):  # fmt: skip
    ke, kd = jax.random.split(key)
    enc = mlp_init(ke, [goal_dim, *enc_hidden, z_dim], norm=norm)
    dec = mlp_init(kd, [z_dim + obs_dim * hist, *dec_hidden, act_dim], norm=norm)
    dec[-1]["w"] = dec[-1]["w"] * out_gain
    dec[-1]["b"] = jnp.zeros_like(dec[-1]["b"])
    return {"enc": enc, "dec": dec}, {"obs_norm": rn_init(obs_dim), "goal_norm": rn_init(goal_dim)}


def pi_encode(params, bufs, goal):
    return jnp.tanh(mlp_apply(params["enc"], rn_apply(bufs["goal_norm"], goal), PI_ACT))


def pi_apply(params, bufs, obs_hist, goal, ref, z=None):
    """a = dec(enc(g), o_{t-9..t}) + (q_ref(f+1) - q0) / alpha (--pi_ref_skip); ref = (goal offset of q(f+1), q0, alpha)."""
    off, q0, alpha = ref
    o = rn_apply(bufs["obs_norm"], obs_hist).reshape(obs_hist.shape[:-2] + (-1,))
    if z is None:
        z = pi_encode(params, bufs, goal)
    a = mlp_apply(params["dec"], jnp.concatenate((z, o), -1), PI_ACT)
    J = a.shape[-1]
    return a + (goal[..., off : off + J] - q0) / alpha


def pi_apply_with_last_h(params, bufs, obs_hist, goal, ref, z=None):
    """Like pi_apply, also returning the decoder's last hidden activation h_last for PSSVF weight-space exploration."""
    off, q0, alpha = ref
    o = rn_apply(bufs["obs_norm"], obs_hist).reshape(obs_hist.shape[:-2] + (-1,))
    if z is None:
        z = pi_encode(params, bufs, goal)
    x = jnp.concatenate((z, o), -1)
    dec = params["dec"]
    h_last = mlp_apply(dec[:-1], x, PI_ACT)
    layer = dec[-1]
    w, nb = layer["w"], layer["b"].shape[0]
    hp = jnp.pad(h_last, [(0, 0)] * (h_last.ndim - 1) + [(0, w.shape[0] - h_last.shape[-1])]) if w.shape[0] > h_last.shape[-1] else h_last
    a = jnp.dot(hp.astype(BF16), w.astype(BF16), preferred_element_type=MM_OUT)
    if w.shape[1] > nb:
        a = a[..., :nb]
    a = a.astype(jnp.float32) + layer["b"]
    J = a.shape[-1]
    return a + (goal[..., off : off + J] - q0) / alpha, h_last


# ---------------------------------------------------------------- HL-Gauss distributional helpers (ref XOmnia cefb34a)
def hl_gauss_edges(v_min: float, v_max: float, num_atoms: int = 51):
    return jnp.linspace(jnp.float32(v_min), jnp.float32(v_max), int(num_atoms) + 1, dtype=jnp.float32)


def hl_gauss_support(v_min: float, v_max: float, num_atoms: int = 51):
    edges = hl_gauss_edges(v_min, v_max, num_atoms)
    return jnp.float32(0.5) * (edges[:-1] + edges[1:])


def hl_gauss_targets(scalar_targets, v_min: float, v_max: float, num_atoms: int = 51, sigma_ratio: float = 0.75):
    k = int(num_atoms)
    v0, v1 = jnp.float32(v_min), jnp.float32(v_max)
    sigma = jnp.float32(sigma_ratio) * (v1 - v0) / jnp.float32(k)
    edges = hl_gauss_edges(v_min, v_max, k)
    y = jnp.clip(jnp.asarray(scalar_targets, dtype=jnp.float32), v0, v1)
    inv_s_sqrt2 = jnp.float32(1.0) / (jnp.sqrt(jnp.float32(2.0)) * sigma)
    cdf = jax.scipy.special.erf((edges - y[..., None]) * inv_s_sqrt2)
    z = jnp.maximum(cdf[..., -1] - cdf[..., 0], jnp.float32(1e-12))
    probs = jnp.maximum((cdf[..., 1:] - cdf[..., :-1]) / z[..., None], jnp.float32(0.0))
    return probs / jnp.maximum(jnp.sum(probs, axis=-1, keepdims=True), jnp.float32(1e-12))


def hlg_logits_to_v(logits, v_min: float, v_max: float, num_atoms: int | None = None):
    k = int(logits.shape[-1]) if num_atoms is None else int(num_atoms)
    centers = hl_gauss_support(v_min, v_max, k)
    probs = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    return jnp.sum(probs * centers, axis=-1)


def hlg_prior_last_layer(w, b, target_v: float, v_min: float, v_max: float, num_atoms: int, sigma_ratio: float = 0.75):
    p0 = hl_gauss_targets(jnp.float32(target_v), v_min=v_min, v_max=v_max, num_atoms=num_atoms, sigma_ratio=sigma_ratio)
    b0 = jnp.log(p0 + jnp.float32(1e-6))
    b0 = (b0 - jnp.mean(b0)).astype(b.dtype)
    return jnp.zeros_like(w), b0


# ---------------------------------------------------------------- critic
def critic_init(key, in_dim: int, norm: str = "none", hidden=(256, 128), out_dim: int = 1,
                hlg_zero_init: bool = False, hlg_v_min: float = -10.0, hlg_v_max: float = 10.0, hlg_sigma: float = 0.75):  # fmt: skip
    layers = mlp_init(key, [in_dim, *hidden, out_dim], norm=norm)
    if out_dim > 1 and hlg_zero_init:
        w0, b0 = hlg_prior_last_layer(layers[-1]["w"], layers[-1]["b"], 0.0, hlg_v_min, hlg_v_max, out_dim, hlg_sigma)
        layers[-1]["w"], layers[-1]["b"] = w0, b0
    return {"net": layers}, {"norm": rn_init(in_dim)}


def critic_apply(params, bufs, x, hlg_v_lim: float | None = None):
    y = mlp_apply(params["net"], rn_apply(bufs["norm"], x), CRITIC_ACT)
    if hlg_v_lim is not None:
        return hlg_logits_to_v(y, -hlg_v_lim, hlg_v_lim)
    return y[..., 0]
