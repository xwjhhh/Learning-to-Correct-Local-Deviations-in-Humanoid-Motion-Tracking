"""Optional rewards for policy imagination. Simulator and evaluators use MDP unchanged."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .mdp import MAX_STEP_REWARD, unflatten_state
from .motion import CONTROL_DT
from .rotations import mat_to_6d, mm3, mv3, yaw_mat


class TrackHead(nn.Module):
    """Predict only the bounded, normalized tracking component of a transition."""

    def __init__(self, joints):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(15 + 2 * joints, 64), nn.Linear(64, 64), nn.Linear(64, 1)
        ])
        self.register_buffer("last_mse", torch.zeros(()))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    def forward(self, x, frozen=False):
        for i, layer in enumerate(self.layers):
            # During imagination the policy still needs d(reward)/d(state).
            x = F.linear(x, layer.weight.detach(), layer.bias.detach()) if frozen else layer(x)
            x = F.silu(x) if i < 2 else torch.sigmoid(x)
        return x.squeeze(-1)


class Reward3:
    def __init__(self, mode, robot, mdp, device, *, graph=False, fused=False):
        self.mode, self.mdp, self.head, self.opt = mode, mdp, None, None
        if mode == "learned":
            # Construction must not alter actor, simulator or replay random draws.
            with torch.random.fork_rng(devices=[]):
                self.head = TrackHead(robot.num_joints).to(device)
            self.opt = torch.optim.Adam(self.head.parameters(), lr=1e-3, fused=fused, capturable=graph)
        elif mode != "base":
            parts = {"ankle": ("ankle_roll",), "wrist": ("wrist_yaw",),
                     "limbs": ("ankle_roll", "wrist_yaw")}.get(mode, ("ankle_roll",))
            self.ids = [robot.tracked_bodies.index(f"{side}_{part}_link")
                        for part in parts for side in ("left", "right")]
            if mode in ("air","stance","air_vel"):
                no_contact = (mdp.motion.ref_contact.sum(-1)==0).float()
                # Match mean penalty weight on the fixed reference time grid.
                sign = -1. if mode=="stance" else 1.
                self.weight = 1. + sign * .8 * (no_contact-no_contact.mean())

    def local_z(self, S, f):
        """Current-frame proxy. Replay starts lack the clip-initial alignment of HumanTracker."""
        m = self.mdp.motion
        p, R = S[:2]
        bp, bR = self.mdp.kin.forward(*S)[:2]
        rp = m.root_p[f]
        # Map reference positions from its yaw frame into the robot's yaw frame,
        # removing horizontal pelvis translation but preserving absolute height.
        align = mm3(yaw_mat(R), yaw_mat(m.root_R[f]).transpose(-1, -2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        rel = m.body_p[f][..., self.ids, :] - rp.unsqueeze(-2)
        ref = anchor.unsqueeze(-2) + mv3(align.unsqueeze(-3), rel)
        return ((ref - bp[..., self.ids, :]) * bR[..., self.ids, :, 2]).sum(-1)

    def features(self, S, f):
        p, R, v, w, q, qd = S
        m = self.mdp.motion
        Rt = R.transpose(-1, -2)
        return torch.cat((mv3(Rt, m.root_p[f] - p) / 0.3,
                          mat_to_6d(mm3(Rt, m.root_R[f])),
                          mv3(Rt, m.root_v[f] - v), mv3(Rt, m.root_w[f] - w) / 3.14,
                          m.q[f] - q, 0.1 * (m.qd[f] - qd)), -1)

    @torch.no_grad()
    def replay_batch(self, buffer):
        # The newest complete simulator row includes terminal transitions before reset.
        # Use the live device head under CUDA graph replay. No extra random draws.
        if buffer.ptr_t is None:
            row = (buffer.ptr - 1) % buffer.T
            get = lambda k: buffer.data[k][row]
        else:
            row = ((buffer.ptr_t - 1) % buffer.T).view(1)
            get = lambda k: buffer.data[k].index_select(0, row).squeeze(0)
        S1, f1 = unflatten_state(get("s1")), get("f") + 1
        rate = (get("a") - get("a_prev")).square().sum(-1)
        q = S1[4]
        lim = (F.relu(q - self.mdp.soft_hi) + F.relu(self.mdp.soft_lo - q)).sum(-1)
        cfg = self.mdp.cfg
        penalty = CONTROL_DT * (cfg.w_action_rate * rate + cfg.w_joint_limit * lim)
        # The collector has no auxiliary contact bonus. Undo just the two penalties.
        y = (get("r") - penalty) / MAX_STEP_REWARD
        return self.features(S1, f1), y.clamp(0, 1)

    def fit(self, buffer):
        x, y = self.replay_batch(buffer)
        valid = x.isfinite().all(-1) & y.isfinite()
        x = torch.where(valid.unsqueeze(-1), x, 0.0)
        y = torch.where(valid, y, 0.0)
        mse = ((self.head(x) - y).square() * valid).sum() / valid.sum().clamp_min(1)
        self.opt.zero_grad(set_to_none=True)
        mse.backward()
        nn.utils.clip_grad_norm_(self.head.parameters(), 1.0)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.head.last_mse.copy_(mse.detach())
        self.head.steps.add_(1)

    def reward(self, S, f, a, a_prev, w_contact=0.0):
        if self.head is not None:
            r, terms = self.mdp.reward(S, f, a, a_prev, terms=True, w_contact=w_contact)
            predicted = self.head(self.features(S, f), frozen=True) * MAX_STEP_REWARD
            return r + 0.20 * (predicted - terms["track"])
        r = self.mdp.reward(S, f, a, a_prev, w_contact=w_contact)
        if self.mode == "base":
            return r
        if self.mode in ("vertical","vertical_ctrl","air_vel"):
            p,_,v,_=self.mdp.kin.forward(*S)
            motion=self.mdp.motion
            if self.mode=="vertical_ctrl":
                d=(p[...,self.ids,2]-motion.body_p[f][...,self.ids,2])/.15
            else:
                d=(v[...,self.ids,2]-motion.body_v[f][...,self.ids,2])/1.0
            d2=d.square()
            cost=(d2/(d2+1)).mean(-1)
        else:
            d2 = self.local_z(S, f).square()
            cost=(d2 / (d2 + 0.15**2)).mean(-1)
        if self.mode in ("air","stance","air_vel"):
            cost=cost*self.weight[f]
        return r - 0.25 * CONTROL_DT * cost
