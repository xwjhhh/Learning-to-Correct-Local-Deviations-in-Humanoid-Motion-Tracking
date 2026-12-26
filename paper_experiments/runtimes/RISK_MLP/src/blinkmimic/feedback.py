"""A bounded, joint-local correction with an exact zero start. No extra sensors."""
import torch
from torch import nn

class Feedback(nn.Module):
    def __init__(self, kind, joints):
        super().__init__()
        self.blend = kind in ("d_half","d_learn","d_global")
        if not self.blend and kind not in ("p","d","pd","ff","ff3","ff_split","ff_mix","ff_arm_d","ff_lower_d","pd_arm","pd_leg","pd_shared","p_leg","p_upper","p_bilateral"):
            raise ValueError("unknown feedback path")
        self.kind = kind
        self.joints = joints
        n = 1 if kind == "pd_shared" else (16 if kind == "p_bilateral" else joints)
        if kind in ("ff_split","ff_mix","ff_arm_d","ff_lower_d") and joints != 29:
            raise ValueError("joint timing is for G1 only")
        if kind == "ff_mix":
            self.timing = nn.Parameter(torch.zeros(joints))
        if kind in ("d_learn","d_global"):
            self.mix_logit = nn.Parameter(torch.zeros(joints if kind=="d_learn" else 1))
        if not self.blend and kind not in ("d","ff","ff3","ff_split","ff_mix","ff_arm_d","ff_lower_d"):
            self.kp = nn.Parameter(torch.zeros(n))
        self.use_velocity = kind not in ("p","p_leg","p_upper","p_bilateral")
        if self.use_velocity:
            self.kd = nn.Parameter(torch.zeros(n))
        if kind in ("pd_arm","pd_leg","p_leg","p_upper","p_bilateral"):
            if joints != 29:
                raise ValueError("mask for G1 only")
            mask = torch.arange(joints)
            if kind != "p_bilateral":
                keep = mask >= 15 if kind == "pd_arm" else (mask >= 12 if kind == "p_upper" else mask < 12)
                self.register_buffer("mask", keep.float())

    def forward(self, current, ref, q0, alpha):
        j = self.joints
        # Inputs are pre-normalization: q - default - offset, qd in rad/s,
        # goal contains q_next and 0.1 * qd_next. A 20 ms velocity error
        # corresponds to an angular error in radians. Limit large transients.
        correction = 0.
        if not self.blend and self.kind not in ("d","ff","ff3","ff_split","ff_mix","ff_arm_d","ff_lower_d"):
            e = ref[..., :j] - q0 - current[..., :j]
            gains = self.kp
            if self.kind == "p_bilateral":
                leg, waist, arm = gains.split((6,3,7))
                gains = torch.cat((leg,leg,waist,arm,arm))
            correction = gains * e
        if self.use_velocity:
            # The caller has skipped the first 15 root features. Subsequent
            # frames still have all 15 root features, q and 0.1*qd.
            start = j + (2 * (15 + 2*j) if self.kind == "ff3" else 0)
            dv = ref[..., start:start+j] * 10.
            if self.kind in ("ff_split","ff_mix"):
                ahead = j + 2 * (15 + 2*j)
                later = ref[..., ahead:ahead+j] * 10.
                if self.kind == "ff_split":
                    dv = torch.cat((dv[..., :12], later[..., 12:]), dim=-1)
                else:
                    dv = dv + self.timing.sigmoid() * (later - dv)
            elif self.blend:
                beta = 0.5 if self.kind == "d_half" else self.mix_logit.sigmoid()
                dv = dv - beta * current[..., j:2*j]
            elif self.kind == "ff_arm_d":
                dv = torch.cat((dv[..., :15], dv[..., 15:] - current[..., j+15:2*j]), dim=-1)
            elif self.kind == "ff_lower_d":
                dv = torch.cat((dv[..., :15] - current[..., j:j+15], dv[..., 15:]), dim=-1)
            elif self.kind not in ("ff","ff3"):
                dv = dv - current[..., j:2*j]
            correction = correction + self.kd * (0.02 * dv)
        out = torch.tanh(correction / alpha)
        if self.kind in ("pd_arm","pd_leg","p_leg","p_upper"):
            out = out * self.mask
        return out
