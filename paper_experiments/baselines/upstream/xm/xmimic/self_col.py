"""Differentiable JAX FK sphere self-collision penalty, auto-extracted from any MuJoCo model.

Approximates every robot collision geom by 1-3 spheres in its nearest kinematic-tree link frame, keeping only
non-adjacent body pairs (tree distance >= 3) that have strictly positive clearance at the default standing pose.
Runs directly on the (..., nb, 3) and (..., nb, 3, 3) link poses already computed by Kinematics.forward(..., all_bodies=True).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import mujoco
import numpy as np


class SelfCollision:
    """Non-adjacent body-sphere pairs for differentiable self-collision avoidance and CAD clearance reporting."""

    def __init__(self, mj_model: mujoco.MjModel, meta: dict, min_tree_dist: int = 4, min_default_clear: float = 0.005):
        kin_names = meta["kin_body_names"]
        kin_parent = meta["kin_parent"]
        nb = len(kin_names)

        d = mujoco.MjData(mj_model)
        d.qpos[:] = 0.0
        for j in range(mj_model.njnt):
            if mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                d.qpos[mj_model.jnt_qposadr[j] + 3] = 1.0
        d.qpos[np.asarray(meta["qpos_adr"])] = np.asarray(meta["default_joint_pos"], dtype=np.float64)
        mujoco.mj_forward(mj_model, d)

        mj_to_kin = {}
        kin_to_mj = {}
        for k_idx, kname in enumerate(kin_names):
            bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"robot/{kname}")
            if bid < 0:
                bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, kname)
            if bid >= 0:
                mj_to_kin[bid] = k_idx
                kin_to_mj[k_idx] = bid

        def nearest_kin(bid: int) -> tuple[int, int]:
            b = bid
            while b > 0 and b not in mj_to_kin:
                b = int(mj_model.body_parentid[b])
            return mj_to_kin.get(b, -1), b

        dist_mat = np.full((nb, nb), 99, dtype=np.int32)
        for i in range(nb):
            dist_mat[i, i] = 0
            if kin_parent[i] >= 0:
                dist_mat[i, kin_parent[i]] = dist_mat[kin_parent[i], i] = 1
        for k in range(nb):
            dist_mat = np.minimum(dist_mat, dist_mat[:, k : k + 1] + dist_mat[k : k + 1, :])

        s_kin, s_loc, s_rad, pw_def = [], [], [], []
        for g in meta["robot_geom_ids"]:
            if mj_model.geom_contype[g] == 0 and mj_model.geom_conaffinity[g] == 0:
                continue
            b = int(mj_model.geom_bodyid[g])
            k_idx, k_bid = nearest_kin(b)
            if k_idx < 0:
                continue
            gtype = mj_model.geom_type[g]
            Rk = d.xmat[k_bid].reshape(3, 3)
            pk = d.xpos[k_bid]
            Rg = d.geom_xmat[g].reshape(3, 3)
            pg = d.geom_xpos[g]
            sz = mj_model.geom_size[g]
            if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
                r = max(float(sz[0]), 0.02)
                pts_w = [pg]
            elif gtype in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
                r, hl = float(sz[0]), float(sz[1])
                pts_w = [pg] if hl < 1.2 * r else [pg - Rg[:, 2] * (hl - r), pg + Rg[:, 2] * (hl - r)]
            else:
                s_sorted = np.sort(sz)
                # For thin flat rectangular boxes (e.g., humanoid foot soles), use lateral half-width s1 to avoid lateral blind spots
                if gtype == mujoco.mjtGeom.mjGEOM_BOX and s_sorted[0] < 0.5 * s_sorted[1]:
                    r = float(s_sorted[1])
                else:
                    r = float(s_sorted[0]) * 0.9
                if r < 0.015:
                    continue
                ax = int(np.argmax(sz))
                hl = float(sz[ax])
                if hl > 1.8 * r:
                    n_sp = 3 if hl > 3.0 * r else 2
                    pts_w = [pg + Rg[:, ax] * o for o in np.linspace(-(hl - r), hl - r, n_sp)]
                else:
                    pts_w = [pg]
            for pw in pts_w:
                s_kin.append(k_idx)
                s_loc.append(Rk.T @ (pw - pk))
                s_rad.append(r)
                pw_def.append(pw)

        self.sphere_kin = np.asarray(s_kin, dtype=np.int32)
        self.sphere_loc = np.asarray(s_loc, dtype=np.float32)
        self.sphere_rad = np.asarray(s_rad, dtype=np.float32)
        pw_def = np.asarray(pw_def, dtype=np.float64)
        pi, pj, pr = [], [], []
        S = len(s_kin)
        for i in range(S):
            for j in range(i + 1, S):
                if dist_mat[s_kin[i], s_kin[j]] < min_tree_dist:
                    continue
                if np.linalg.norm(pw_def[i] - pw_def[j]) - (s_rad[i] + s_rad[j]) > min_default_clear:
                    pi.append(i)
                    pj.append(j)
                    pr.append(s_rad[i] + s_rad[j])
        self.pair_i = np.asarray(pi, dtype=np.int32)
        self.pair_j = np.asarray(pj, dtype=np.int32)
        self.pair_r = np.asarray(pr, dtype=np.float32)

    def sphere_centers(self, bp_all, bR_all):
        """World centers (..., S, 3) of all spheres from full-tree link poses (..., nb, 3) and (..., nb, 3, 3)."""
        P = bp_all[..., self.sphere_kin, :]
        R = bR_all[..., self.sphere_kin, :, :]
        return P + jnp.einsum("...sij,sj->...si", R, self.sphere_loc)

    def penetration(self, bp_all, bR_all):
        """Per-pair penetration depth in meters (..., P), >= 0."""
        c = self.sphere_centers(bp_all, bR_all)
        d = c[..., self.pair_i, :] - c[..., self.pair_j, :]
        dist = jnp.sqrt((d * d).sum(-1) + 1e-12)
        return jax.nn.relu(self.pair_r - dist)

    def penalty(self, bp_all, bR_all):
        """Squared penetration sum per state (...,), smooth and differentiable."""
        pen = self.penetration(bp_all, bR_all)
        return (pen * pen).sum(-1)
