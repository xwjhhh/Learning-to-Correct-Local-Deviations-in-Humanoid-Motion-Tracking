"""MuonAdam and Adam as pure functions, matching blinkmimic/optim.py (torch.optim.Muon with match_rms_adamw, torch Adam).

Muon runs on the leaves where ``mask`` is True (hidden weight matrices), Adam on the rest. ``ok`` (0-dim bool) gates the whole
step: where it is False, parameters and every optimizer state are returned unchanged (BlinkMimic's --no_sync skip of a
non-finite policy update).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

NS_COEFFS = (3.4445, -4.775, 2.0315)
# Polar Express optimal quintic coefficients (Amsel et al. 2025) on [1e-2, 1] with safety divisor 1.01
POLAR_COEFFS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def _ns_coeffs(steps: int, polar: int):
    if polar:
        assert 1 <= steps <= len(POLAR_COEFFS), f"ns_polar=1 supports 1..{len(POLAR_COEFFS)} steps, got {steps}"
        return POLAR_COEFFS[:steps]
    return (NS_COEFFS,) * steps


def newton_schulz(G, steps: int = 5, eps: float = 1e-7, polar: int = 0):
    """torch.optim._muon._zeropower_via_newtonschulz: quintic iteration in bf16 on the wide orientation of G."""
    X = G.astype(jnp.bfloat16)
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    denom = jnp.maximum(jnp.linalg.norm(X.astype(jnp.float32)), eps)
    if polar:
        denom = denom * 1.02
    X = X / denom.astype(jnp.bfloat16)
    coeffs = _ns_coeffs(steps, polar)
    for idx_s, (a, b, c) in enumerate(coeffs):
        if polar and idx_s < len(coeffs) - 1:
            a, b, c = a / 1.01, b / (1.01**3), c / (1.01**5)
        A = jnp.dot(X, X.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        B = (b * A.astype(jnp.float32) + c * jnp.dot(A, A, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
        X = (a * X.astype(jnp.float32) + jnp.dot(B, X, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
    return X.T if tall else X


def init(params, mask):
    def leaf(p, m):
        return {"buf": jnp.zeros_like(p)} if m else {"m": jnp.zeros_like(p), "v": jnp.zeros_like(p)}

    return {"leaves": jax.tree.map(leaf, params, mask), "t": jnp.zeros((), jnp.int32)}


def clip_by_global_norm(grads, max_norm: float):
    """torch.nn.utils.clip_grad_norm_: returns the clipped grads and the total norm before clipping."""
    norm = jnp.sqrt(sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree.leaves(grads)))
    coef = jnp.minimum(max_norm / (norm + 1e-6), 1.0)
    return jax.tree.map(lambda g: g * coef, grads), norm


def _normuon(upd):
    """NorMuon: equalize per-output-neuron RMS while preserving matrix Frobenius norm."""
    rms_col = jnp.sqrt(jnp.mean(upd * upd, axis=0, keepdims=True) + 1e-12)
    rms_all = jnp.sqrt(jnp.mean(upd * upd) + 1e-12)
    return upd * (rms_all / rms_col)


def step(params, grads, state, mask, lr, betas=(0.9, 0.999), eps: float = 1e-8, momentum: float = 0.95, ok=None, unit: int = 0, ns_steps: int = 5, ns_polar: int = 0, normuon: bool = False, wd: float = 0.0):
    """One MuonAdam step (Adam only where mask is all False). lr may be a traced scalar. wd > 0 applies decoupled weight decay on 2D weights."""
    b1, b2 = betas
    t = state["t"] + 1
    bc1, bc2 = 1 - b1**t.astype(jnp.float32), 1 - b2**t.astype(jnp.float32)

    def leaf(p, g, s, m):
        p_dec = p * (1.0 - lr * wd) if (wd > 0.0 and p.ndim == 2) else p
        if m:
            buf = momentum * s["buf"] + (1 - momentum) * g
            upd = newton_schulz(g + momentum * (buf - g), steps=ns_steps, polar=ns_polar).astype(jnp.float32)
            if normuon:
                upd = _normuon(upd)
            ratio = 0.2 * max(p.shape[0], p.shape[1]) ** 0.5
            p1 = p_dec - lr * ratio * upd
            if unit:  # TRACK NN: back to the start norm of torch's default init, sqrt(out / 3)
                p1 = p1 * ((p.shape[1] / 3.0) ** 0.5 / jnp.linalg.norm(p1))
            return p1, {"buf": buf}
        mm = b1 * s["m"] + (1 - b1) * g
        vv = b2 * s["v"] + (1 - b2) * g * g
        return p_dec - (lr / bc1) * mm / (jnp.sqrt(vv) / jnp.sqrt(bc2) + eps), {"m": mm, "v": vv}

    flat_p, tdef = jax.tree.flatten(params)
    flat_g = tdef.flatten_up_to(grads)
    flat_s = tdef.flatten_up_to(state["leaves"])
    flat_m = tdef.flatten_up_to(mask)
    out = [leaf(p, g, s, m) for p, g, s, m in zip(flat_p, flat_g, flat_s, flat_m)]
    new_p = tdef.unflatten([o[0] for o in out])
    new_s = {"leaves": tdef.unflatten([o[1] for o in out]), "t": t}
    if ok is None:
        return new_p, new_s
    keep = lambda new, old: jax.tree.map(lambda a, b: jnp.where(ok, a, b), new, old)  # noqa: E731
    return keep(new_p, params), keep(new_s, state)


def ema(avg, live, decay: float, first):
    """AveragedModel EMA (get_ema_multi_avg_fn): the first update copies, later ones lerp toward the live weights."""
    return jax.tree.map(lambda a, l: jnp.where(first, l, a + (1 - decay) * (l - a)), avg, live)
