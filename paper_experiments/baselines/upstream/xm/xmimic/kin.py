"""Differentiable forward kinematics of the G1, ported from blinkmimic/kinematics.py (tree and offsets from the export's meta)."""

import jax.numpy as jnp
import numpy as np

from .rot import axis_angle_to_mat, mm3, mv3


def _kc(c, x):
    """Constant times array. None stands for an exact zero, so products with the zeros of offsets and axes are never built."""
    c = float(c)
    if x is None or c == 0.0:
        return None
    if c == 1.0:
        return x
    if c == -1.0:
        return -x
    return np.float32(c) * x


def _add(a, b):
    return b if a is None else a if b is None else a + b


def _sub(a, b):
    return a if b is None else -b if a is None else a - b


def _mul(a, b):
    return None if a is None or b is None else a * b


def _sum3(a, b, c):
    return _add(_add(a, b), c)


def _z(x, like):
    return jnp.zeros_like(like) if x is None else x


class Kinematics:
    def __init__(self, meta: dict):
        self.parent = list(meta["kin_parent"])
        self.joint_idx = list(meta["kin_joint_idx"])
        self.axes = np.asarray(meta["kin_axes"], np.float32)
        self.off_p = np.asarray(meta["kin_off_p"], np.float32)
        self.off_R = np.asarray(meta["kin_off_R"], np.float32)
        self.tracked_idx = list(meta["kin_tracked_idx"])
        self.num_bodies = len(self.parent)
        self.q_lo = np.asarray(meta["q_lo"], np.float32)
        self.q_hi = np.asarray(meta["q_hi"], np.float32)

    def forward_soa(self, p, R, v, w, q, qd):
        """TRACK PHYSICS generation 14 (XMIMIC_KIN_SOA=1). forward() on one array per component: p, v, w are lists of 3 arrays,
        R a list of 9 (row-major), q and qd functions joint -> array, every array of the batch shape. Returns per BODY the
        lists P[i] (3), Rs[i] (9), V[i] (3), W[i] (3). The same formulas and the same order of the three-term sums as
        forward(). Every operation is elementwise at the same index, so XLA can keep the whole chain in one kernel."""
        nb = self.num_bodies
        P, Rs, V, W = [None] * nb, [None] * nb, [None] * nb, [None] * nb
        for i in range(nb):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = list(p), list(R), list(v), list(w)
                continue
            j = self.joint_idx[i]
            Rp, Pp, Vp, Wp = Rs[par], P[par], V[par], W[par]
            op, oR, ax = self.off_p[i], self.off_R[i], self.axes[i]
            pi = [_add(Pp[r], _sum3(_kc(op[0], Rp[3 * r]), _kc(op[1], Rp[3 * r + 1]), _kc(op[2], Rp[3 * r + 2]))) for r in range(3)]
            Ro = [_sum3(_kc(oR[0, c], Rp[3 * r]), _kc(oR[1, c], Rp[3 * r + 1]), _kc(oR[2, c], Rp[3 * r + 2])) for r in range(3) for c in range(3)]
            qj = q(j)
            co, si = jnp.cos(qj), jnp.sin(qj)
            C = 1 - co
            x, y, z = np.float32(ax[0]), np.float32(ax[1]), np.float32(ax[2])
            A = [_add(co, _kc(x * x, C)), _sub(_kc(x * y, C), _kc(z, si)), _add(_kc(x * z, C), _kc(y, si)),
                 _add(_kc(y * x, C), _kc(z, si)), _add(co, _kc(y * y, C)), _sub(_kc(y * z, C), _kc(x, si)),
                 _sub(_kc(z * x, C), _kc(y, si)), _add(_kc(z * y, C), _kc(x, si)), _add(co, _kc(z * z, C))]  # fmt: skip
            Ri = [_sum3(_mul(Ro[3 * r], A[c]), _mul(Ro[3 * r + 1], A[3 + c]), _mul(Ro[3 * r + 2], A[6 + c])) for r in range(3) for c in range(3)]
            qdj = qd(j)
            wi = [_add(Wp[r], _mul(_sum3(_kc(ax[0], Ro[3 * r]), _kc(ax[1], Ro[3 * r + 1]), _kc(ax[2], Ro[3 * r + 2])), qdj)) for r in range(3)]
            dp = [_sub(pi[r], Pp[r]) for r in range(3)]
            cr = [_sub(_mul(Wp[1], dp[2]), _mul(Wp[2], dp[1])), _sub(_mul(Wp[2], dp[0]), _mul(Wp[0], dp[2])), _sub(_mul(Wp[0], dp[1]), _mul(Wp[1], dp[0]))]
            vi = [_add(Vp[r], cr[r]) for r in range(3)]
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        like = p[0]
        fill = lambda L: [[_z(x, like) for x in row] for row in L]  # noqa: E731
        return fill(P), fill(Rs), fill(V), fill(W)

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False):
        """Tracked-body world positions (..., n, 3), rotations (..., n, 3, 3), link-origin linear and angular velocities."""
        P, Rs, V, W = [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies
        for i in range(self.num_bodies):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + mv3(Rp, self.off_p[i])
            R_off = mm3(Rp, self.off_R[i])
            Ri = mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., j]))
            wi = W[par] + mv3(R_off, self.axes[i]) * qd[..., j : j + 1]
            vi = V[par] + jnp.cross(W[par], pi - P[par])
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        idx = range(self.num_bodies) if all_bodies else self.tracked_idx
        return (jnp.stack([P[i] for i in idx], -2), jnp.stack([Rs[i] for i in idx], -3),
                jnp.stack([V[i] for i in idx], -2), jnp.stack([W[i] for i in idx], -2))  # fmt: skip
