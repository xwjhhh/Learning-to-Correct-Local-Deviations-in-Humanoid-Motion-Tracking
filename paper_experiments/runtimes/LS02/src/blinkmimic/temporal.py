"""Residual temporal filters on the fixed BlinkMimic input windows.

Inspired by the causal, dilated TCN in Bai, Kolter & Koltun (2018),
https://arxiv.org/abs/1803.01271.  This is one small depthwise filter,
not the paper's full multi-layer architecture.  The identity initialization
and unit DC gain isolate learned changes to the response to transients.
"""

import torch
from torch import nn

from .networks import mlp


class TemporalInput(nn.Module):
    """Apply a three-tap causal filter to the sequence following a flat prefix."""

    def __init__(self, net, prefix, frames, channels, dilation):
        super().__init__()
        if frames <= 2 * dilation:
            raise ValueError("input sequence too short for a three-tap filter")
        self.net = net
        self.prefix = prefix
        self.frames = frames
        self.channels = channels
        self.dilation = dilation
        # Vectors use Adam. No extra Linear layers change Muon grouping.
        self.slope = nn.Parameter(torch.zeros(channels))
        self.curvature = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        seq = x[..., self.prefix:].unflatten(-1, (self.frames, self.channels))
        d = self.dilation
        # Replicate the oldest frame before the window. Never wrap at boundaries.
        pad = seq[..., :1, :].expand(*seq.shape[:-2], 2 * d, self.channels)
        padded = torch.cat((pad, seq), dim=-2)
        change = seq - padded[..., d:-d, :]
        prior = padded[..., d:-d, :] - padded[..., :-2 * d, :]
        out = seq + self.slope * change + self.curvature * (change - prior)
        flat = out.flatten(-2)
        if self.prefix:
            flat = torch.cat((x[..., :self.prefix], flat), dim=-1)
        return self.net(flat)


def build_temporal(spec, goal_dim, obs_dim, hist, act_dim, enc_hidden, dec_hidden, z_dim, z_activation):
    """stream=obs filters observation history, ref filters goals, both does both."""
    if spec.get("kind") != "temporal" or set(spec) - {"kind", "stream", "dilation", "z_dim", "z_activation"}:
        raise ValueError(f"invalid temporal policy specification {spec}")
    stream = spec.get("stream", "obs")
    dilation = spec.get("dilation", 1)
    dz = spec.get("z_dim", z_dim)
    za = spec.get("z_activation", z_activation)
    if stream not in ("obs", "ref", "both") or type(dilation) is not int or dilation < 1:
        raise ValueError("expected stream=obs|ref|both and a positive integer dilation")
    if type(dz) is not int or dz < 1 or za not in ("tanh", "linear"):
        raise ValueError("invalid reference latent settings")
    enc = mlp(goal_dim, list(enc_hidden), dz)
    dec = mlp(dz + obs_dim * hist, list(dec_hidden), act_dim)
    with torch.no_grad():
        dec[-1].weight.mul_(0.01)
        dec[-1].bias.zero_()
    if stream in ("ref", "both"):
        frame = 15 + 2 * act_dim
        future, extra = divmod(goal_dim, frame)
        if extra:
            raise ValueError("expected complete MotionLib reference frames")
        enc = TemporalInput(enc, 0, future, frame, dilation)
    if stream in ("obs", "both"):
        dec = TemporalInput(dec, dz, hist, obs_dim, dilation)
    return enc, dec, za
