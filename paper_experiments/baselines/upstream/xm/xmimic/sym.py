"""TRACK NN (label ALGO): exact left-right equivariance of the policy and the world model by weight ties.

The robot, the physics, the reward and the observation are symmetric under the sagittal mirror M = diag(1, -1, 1)
(algorithm.Mirror). Upstream uses that only as data augmentation of the world model (half of each batch is mirrored), and
the policy has no symmetry at all. Here the networks themselves commute with the mirror:

    pi(P_obs o, P_goal g) = P_act pi(o, g)        (--pi_sym 1)
    wm(mirror(S), P_act a, P_xi xi) = mirror(wm(S, a, xi))   (--wm_sym 1, use it with --wm_mirror 0)

Every P is a signed permutation (an involution). The hidden layers use the swap of unit i with unit i + n/2, which commutes
with pointwise activations, RMSNorm and LayerNorm. A weight matrix W (in, out) commutes when
W[j, o] = s_in[j] s_out[o] W[p_in[j], p_out[o]]. The ties are kept without any change of the forward and backward kernels:
(1) the start weights are projected onto the tied set (scaled by sqrt(2), which keeps the variance of torch's default
init), (2) every gradient is projected before the optimizer step, G <- 0.5 (G + P G P^T). Adam is elementwise and Muon's
Newton-Schulz is a polynomial in the matrix, so both keep a tied gradient tied. (3) The running normalizers are projected
after every update by pooling the first and second moments of the data and its reflection.

``check`` proves the maps on the box against algorithm.Mirror, mdp.obs, nets.wm_inputs, nets.wm_targets and motion.goal,
and proves the equivariance of both networks with random tied weights. It prints SYMCHECK lines and raises on a failure.
"""

from __future__ import annotations

import dataclasses
import types

import jax
import jax.numpy as jnp
import numpy as np

from . import nets
from .motion import CONTROL_DT
from .rot import mm3, quat_to_mat, so3_exp

M3 = np.asarray([1.0, -1.0, 1.0], np.float32)


def infer_mirror_from_model(mj_model, joint_names, prefix: str = "robot/"):
    """Exact sagittal mirror (perm, sign) of hinge joints from MuJoCo world-frame anchors and axes at q=0.

    Under reflection M = diag(1, -1, 1), a point transforms as M p and a rotation axis (axial vector) as
    det(M) M a = -M a = (-ax, +ay, -az).
    """
    import mujoco

    d = mujoco.MjData(mj_model)
    d.qpos[:] = 0.0
    for j in range(mj_model.njnt):
        if mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            d.qpos[mj_model.jnt_qposadr[j] + 3] = 1.0
    mujoco.mj_forward(mj_model, d)
    names = list(joint_names)
    jids = []
    for n in names:
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{n}")
        if jid < 0:
            jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)
        assert jid >= 0, f"joint {n!r} not found in MjModel"
        jids.append(jid)
    M = np.asarray([1.0, -1.0, 1.0], dtype=np.float64)
    anchors = np.asarray([d.xanchor[jid] for jid in jids], dtype=np.float64)
    axes = np.asarray([d.xaxis[jid] for jid in jids], dtype=np.float64)
    J = len(names)
    perm, sign = np.empty(J, dtype=np.int64), np.empty(J, dtype=np.float32)
    for i in range(J):
        ref_p = anchors[i] * M
        ref_a = -(axes[i] * M)
        p_dist = np.linalg.norm(anchors - ref_p[None], axis=-1)
        a_dot = axes @ ref_a
        cands = [k for k in range(J) if p_dist[k] < 1e-2 and abs(a_dot[k]) > 0.99]
        if len(cands) > 1:
            partner = names[i].replace("left_", "@").replace("right_", "left_").replace("@", "right_")
            named = [k for k in cands if names[k] == partner]
            cands = named if named else [min(cands, key=lambda k: p_dist[k])]
        assert len(cands) == 1, f"could not uniquely infer mirror partner for joint {names[i]!r}: cands={[names[k] for k in cands]}"
        k = cands[0]
        perm[i] = k
        sign[i] = float(np.sign(a_dot[k]))
    assert np.array_equal(perm[perm], np.arange(J)) and np.array_equal(sign[perm], sign), "inferred mirror map is not an involution"
    return perm, sign


def _ident(n, sign=None):
    return np.arange(n), (np.ones(n, np.float32) if sign is None else np.asarray(sign, np.float32))


def swap(n):
    assert n % 2 == 0, f"--pi_sym / --wm_sym need even layer widths, got {n}"
    return (np.arange(n) + n // 2) % n, np.ones(n, np.float32)


def cat(*maps):
    perm, sign, off = [], [], 0
    for p, s in maps:
        perm.append(np.asarray(p) + off)
        sign.append(np.asarray(s, np.float32))
        off += len(p)
    return np.concatenate(perm), np.concatenate(sign)


def _widths(s):
    return tuple(int(x) for x in s.split(","))


def tracked_body_vec_map(tracked_bodies):
    """Exact sagittal mirror map (perm, sign) for flattened tracked-body 3D position errors (e_body)."""
    names = list(tracked_bodies)
    perm, sign = [], []
    M = (1.0, -1.0, 1.0)
    for n in names:
        partner = n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        pi = names.index(partner)
        for k in range(3):
            perm.append(3 * pi + k)
            sign.append(M[k])
    p, s = np.asarray(perm, dtype=np.int64), np.asarray(sign, dtype=np.float32)
    assert np.array_equal(p[p], np.arange(len(p))) and np.array_equal(s[p], s), "tracked_bodies mirror map is not an involution"
    return p, s


def build(xm):
    """The signed permutations of every network input and output, and the per-layer maps of the policy, world model and critic."""
    c, J, mir, L = xm.cfg, xm.J, xm.mirror, xm.layout
    PJ = (np.asarray(mir.perm), np.asarray(mir.sign, np.float32))
    V, W = _ident(3, M3), _ident(3, -M3)  # a vector and a pseudovector (angular velocity, rotation vector) in a mirrored frame
    R6 = _ident(6, (M3[:, None] * M3[None, :])[:, :2].reshape(6))  # rot.mat_to_6d of M A M
    xp, xs = np.arange(L.dim), np.ones(L.dim, np.float32)
    jo = np.arange(L.dim)[L.joint_offset]
    xp[jo] = jo[PJ[0]]
    xs[jo] = PJ[1]
    xs[L.com.start + 1] = -1.0
    XI = (xp, xs)
    inv = cat(_ident(1), R6, V, W, PJ, PJ)
    obs = cat(PJ, PJ, W, V, PJ, R6)  # mdp.obs: q, qd, body angular velocity, projected gravity, previous action, ref orientation
    goal = cat(*([cat(V, R6, V, W, PJ, PJ)] * c.goal_frames))  # motion.goal, per future frame
    wm_in = cat(inv, PJ, XI)  # nets.wm_inputs: invariant features, action, context
    wm_out = cat(V, W, V, W, PJ, PJ)  # nets.increments and nets.wm_targets
    ebody = tracked_body_vec_map(xm.meta["tracked_bodies"])
    crit_in = cat(inv, PJ, ebody, V, R6, XI, goal)
    crit_out = _ident(int(c.critic_hlg_atoms) if getattr(c, "critic_hlg", 0) else 1)
    z = swap(c.z_dim)
    dec_in = cat(z, *([obs] * c.hist))

    def chain(first, hidden, last):
        return [first] + [swap(h) for h in hidden] + [last]

    maps = {"obs": obs, "goal": goal, "wm_in": wm_in, "wm_out": wm_out, "critic_in": crit_in, "critic_body": ebody,
            "act": PJ, "xi": XI,
            "pi": {"enc": chain(goal, _widths(c.enc_hidden), z), "dec": chain(dec_in, _widths(c.dec_hidden), PJ)},
            "wm": {"net": chain(wm_in, _widths(c.wm_hidden), wm_out)},
            "critic": {"net": chain(crit_in, _widths(getattr(c, "critic_hidden", "256,128")), crit_out)}}  # fmt: skip
    assert len(obs[0]) == xm.obs_dim and len(goal[0]) == xm.goal_dim and len(wm_in[0]) == xm.wm_in and len(wm_out[0]) == xm.wm_out
    assert len(crit_in[0]) == xm.critic_in
    for k in ("obs", "goal", "wm_in", "wm_out", "critic_in", "act", "xi"):
        p, s = maps[k]
        assert np.array_equal(p[p], np.arange(len(p))) and np.array_equal(s[p], s), f"mirror map {k} is not an involution"
    return maps


def _ones(m):
    return bool(np.all(m[1] == 1.0))


def _take(x, m, axis):
    p = m[0]
    n = len(p)
    if n % 2 == 0 and np.array_equal(p, (np.arange(n) + n // 2) % n):
        return jnp.roll(x, n // 2, axis)
    return jnp.take(x, jnp.asarray(p), axis=axis)


def app(x, m):
    """P x on the last axis."""
    return jnp.take(x, jnp.asarray(m[0]), axis=-1) * jnp.asarray(m[1])


def proj_layer(layer, mi, mo, init=False):
    """One layer's leaves projected onto the tied set (init: weights and biases scaled by sqrt(2), gains stay)."""
    fw = float(np.sqrt(0.5)) if init else 0.5
    out = {}
    for k, x in layer.items():
        if k == "dyt_a":
            out[k] = x
        elif k == "w":
            y = _take(_take(x, mi, 0), mo, 1)
            if not _ones(mi):
                y = y * jnp.asarray(mi[1], x.dtype)[:, None]
            if not _ones(mo):
                y = y * jnp.asarray(mo[1], x.dtype)[None, :]
            out[k] = fw * (x + y)
        else:  # b, ln_g, ln_b, rms_g, dyt_g, dyt_b: one value per output unit
            y = _take(x, mo, 0)
            if not _ones(mo):
                y = y * jnp.asarray(mo[1], x.dtype)
            out[k] = (fw if k == "b" else 0.5) * (x + y)
    return out


def proj_tree(tree, maps, init=False):
    """{name: [layer, ...]} with maps {name: [in map, hidden swaps ..., out map]}."""
    return {name: [proj_layer(layer, maps[name][i], maps[name][i + 1], init) for i, layer in enumerate(layers)]
            for name, layers in tree.items()}  # fmt: skip


def rn(st, m):
    """Match moments of the original stream and its reflection, counting each real sample once."""
    p, s = jnp.asarray(m[0]), jnp.asarray(m[1])
    mu, mirrored = st["mean"], st["mean"][p] * s
    mean = 0.5 * (mu + mirrored)
    var = 0.5 * (st["var"] + st["var"][p]) + 0.25 * jnp.square(mu - mirrored)
    return {**st, "mean": mean, "var": var}


def _err(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max()), float(np.sqrt((b * b).mean()) + 1e-12)


def check(xm, maps, verbose=True):
    """Prove the maps and the equivariance on this machine. Raises AssertionError on a failure."""
    c, J, mir, L, mdp = xm.cfg, xm.J, xm.mirror, xm.layout, xm.mdp
    rng = np.random.default_rng(0)
    N = 192
    f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    Mm = f32(M3[:, None] * M3[None, :])

    def rstate():
        return (f32(rng.normal(size=(N, 3))), quat_to_mat(_unit(rng, N)), f32(rng.normal(size=(N, 3))), f32(rng.normal(size=(N, 3))),
                f32(0.5 * rng.normal(size=(N, J))), f32(rng.normal(size=(N, J))))  # fmt: skip

    S, D = rstate(), rstate()
    # the next state is near the first one, so that no rotation increment sits at the branch cut of so3_log
    S1 = (S[0] + 0.02 * D[0], mm3(S[1], so3_exp(0.1 * D[2])), S[2] + 0.1 * D[2], S[3] + 0.1 * D[3], S[4] + 0.05 * D[4], S[5] + 0.1 * D[5])
    Sm, S1m = mir.state(S), mir.state(S1)
    a = f32(rng.normal(size=(N, J)))
    am = mir.joints(a)
    xi = f32(L.center + L.scale * rng.uniform(-1, 1, size=(N, L.dim)))
    xim = mir.xi(xi)
    res = []
    # 1. the context and its normalization
    res.append(("xi", *_err(L.normalize(xim), app(L.normalize(xi), maps["xi"]))))
    # 2. the observation (a stand-in motion that holds only the reference orientation)
    Rref = quat_to_mat(_unit(rng, N))
    f = jnp.arange(N)
    o = mdp.obs(types.SimpleNamespace(root_R=Rref), S, a, xi, f)
    om = mdp.obs(types.SimpleNamespace(root_R=Rref * Mm), Sm, am, xim, f)
    res.append(("obs", *_err(om, app(o, maps["obs"]))))
    # 3. world-model inputs and targets
    sd = bool(getattr(c, "wm_strapdown", 0))
    xin, xinm = L.normalize(xi), L.normalize(xim)
    res.append(("wm_in", *_err(nets.wm_inputs(Sm, am, xinm, strapdown=sd), app(nets.wm_inputs(S, a, xin, strapdown=sd), maps["wm_in"]))))
    res.append(("wm_targets", *_err(nets.wm_targets(Sm, S1m, CONTROL_DT, strapdown=sd), app(nets.wm_targets(S, S1, CONTROL_DT, strapdown=sd), maps["wm_out"]))))
    res.append(("increments", *_err(nets.increments(Sm, S1m, strapdown=sd), app(nets.increments(S, S1, strapdown=sd), maps["wm_out"]))))
    # 4. the goal, on the real motion library and its mirror image
    mo = xm.motion
    tb = list(xm.meta["tracked_bodies"])
    bperm = np.asarray([tb.index(n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")) for n in tb], dtype=np.int64)
    mom = dataclasses.replace(mo, goal_tab=None, root_p=mo.root_p * M3, root_R=mo.root_R * Mm, root_v_local=mo.root_v_local * M3,
                              root_w_local=mo.root_w_local * (-M3), q=mir.joints(mo.q), qd=mir.joints(mo.qd),
                              body_p=mo.body_p[:, bperm, :] * M3)  # fmt: skip
    fr = jnp.arange(0, min(int(mo.num_frames), 6000), 31)
    g = mo.goal(fr, c.goal_frames)
    res.append(("goal", *_err(mom.goal(fr, c.goal_frames), app(g, maps["goal"]))))
    # 4b. critic input features (invariance under sagittal mirror)
    frN = fr[: min(N, len(fr))]
    SN, SNm, xiN, xiNm = (jax.tree.map(lambda x: x[: len(frN)], t) for t in (S, Sm, xin, xinm))
    cf1 = jnp.concatenate((mdp.critic_features(mo, SN, frN, xiN), mo.goal(frN, c.goal_frames)), -1)
    cf2 = jnp.concatenate((mdp.critic_features(mom, SNm, frN, xiNm), mom.goal(frN, c.goal_frames)), -1)
    res.append(("critic_in", *_err(cf2, app(cf1, maps["critic_in"]))))
    # 5. the default pose and the action scale must be mirror symmetric (the reference skip of the policy)
    q0, alpha = f32(xm.ref[1]), f32(xm.ref[2])
    res.append(("default_q", *_err(mir.joints(q0), q0)))
    res.append(("action_scale", *_err(alpha[jnp.asarray(mir.perm)] * jnp.ones_like(alpha), alpha)))
    bad = [r for r in res if r[1] > 1e-4 * max(1.0, r[2])]
    # 6. the networks with random tied weights and random symmetric normalizers, float32 accumulation
    mm_out, nets.MM_OUT = nets.MM_OUT, jnp.float32
    try:
        key = jax.random.PRNGKey(123)
        k1, k2, k3 = jax.random.split(key, 3)
        rstat = lambda n, m: rn({"mean": f32(0.3 * rng.normal(size=n)), "var": f32(rng.uniform(0.5, 2.0, size=n)), "count": f32(1.0)}, m)  # noqa: E731
        pi0, _ = nets.pi_init(k1, xm.obs_dim, xm.goal_dim, J, c.hist, z_dim=c.z_dim, enc_hidden=_widths(c.enc_hidden),
                              dec_hidden=_widths(c.dec_hidden), norm=c.pi_norm, out_gain=1.0)  # fmt: skip
        pib = {"obs_norm": rstat(xm.obs_dim, maps["obs"]), "goal_norm": rstat(xm.goal_dim, maps["goal"])}
        gN = jnp.tile(g, (N // g.shape[0] + 1, 1))[:N]
        oh = f32(rng.normal(size=(N, c.hist, xm.obs_dim)))
        ohm = app(oh, maps["obs"])
        gm = app(gN, maps["goal"])
        for name, p in (("pi untied (reference, must be large)", pi0), ("pi tied", proj_tree(pi0, maps["pi"], init=True))):
            a1 = nets.pi_apply(p, pib, oh, gN, xm.ref)
            a2 = nets.pi_apply(p, pib, ohm, gm, xm.ref)
            res.append((name, *_err(a2, mir.joints(a1))))
        wm0 = {"net": nets.mlp_init(k2, [xm.wm_in, *_widths(c.wm_hidden), xm.wm_out], norm=c.wm_norm)}
        wmb = {"in_norm": rstat(xm.wm_in, maps["wm_in"]), "out_norm": rstat(xm.wm_out, maps["wm_out"]), "inc_norm": rstat(xm.wm_out, maps["wm_out"])}
        wmb["out_norm"] = {**wmb["out_norm"], "var": wmb["out_norm"]["var"] * 1e-2, "mean": wmb["out_norm"]["mean"] * 1e-1}
        for name, p in (("wm untied (reference, must be large)", wm0), ("wm tied", proj_tree(wm0, maps["wm"], init=True))):
            T1 = nets.wm_step(p, wmb, S, a, xin, CONTROL_DT, strapdown=sd)
            T2 = nets.wm_step(p, wmb, Sm, am, xinm, CONTROL_DT, strapdown=sd)
            T1m = mir.state(T1)
            e = max(_err(x, y)[0] for x, y in zip(T2, T1m))
            res.append((name, e, 1.0))
        c_hlg = bool(getattr(c, "critic_hlg", 0))
        c_out = int(getattr(c, "critic_hlg_atoms", 51)) if c_hlg else 1
        c_vlim = 10.0 if c_hlg else None
        cr0, _ = nets.critic_init(k3, xm.critic_in, norm=c.critic_norm, hidden=_widths(getattr(c, "critic_hidden", "256,128")), out_dim=c_out)
        crb = {"norm": rstat(xm.critic_in, maps["critic_in"])}
        cx = f32(rng.normal(size=(N, xm.critic_in)))
        cxm = app(cx, maps["critic_in"])
        for name, p in (("critic untied (reference, must be large)", cr0), ("critic tied", proj_tree(cr0, maps["critic"], init=True))):
            v1 = nets.critic_apply(p, crb, cx, hlg_v_lim=c_vlim)
            v2 = nets.critic_apply(p, crb, cxm, hlg_v_lim=c_vlim)
            res.append((name, *_err(v2, v1)))
    finally:
        nets.MM_OUT = mm_out
    for name, e, scale in res:
        tied = "tied" in name and "untied" not in name
        if tied and e > 2e-3 * max(1.0, scale):
            bad.append((name, e, scale))
        if verbose:
            print(f"SYMCHECK {name}: max abs error {e:.3e} (rms of the reference {scale:.3e})", flush=True)
    n_fix = int((maps["act"][0] == np.arange(J)).sum())
    print(f"SYMCHECK joints {J} (self-mirrored {n_fix}), obs {xm.obs_dim}, goal {xm.goal_dim}, wm in {xm.wm_in}, wm out {xm.wm_out}: "
          + ("SYMCHECK_OK" if not bad else "SYMCHECK_FAIL " + ", ".join(b[0] for b in bad)), flush=True)  # fmt: skip
    assert not bad, f"mirror maps failed: {bad}"


def _unit(rng, n):
    q = rng.normal(size=(n, 4))
    return jnp.asarray(q / np.linalg.norm(q, axis=-1, keepdims=True), jnp.float32)
