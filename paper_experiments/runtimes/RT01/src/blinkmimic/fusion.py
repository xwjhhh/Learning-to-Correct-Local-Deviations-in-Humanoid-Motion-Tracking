"""Frame-level fusion for BlinkMimic, inspired by MetaCircleAI's SuperMimic example.

https://metacircleai.github.io/better-world-models/zh/
The encoder returns *linear*, flattened reference tokens. The caller handles
running normalization, AMP and the action skip from the raw reference.
"""

import torch
from torch import nn
from torch.nn import functional as F


class _Stream(nn.Module):
    """One modality's projections. Time is signed relative to the current observation."""

    def __init__(self, width, times):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qk = nn.Linear(width, 2 * width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        phase = times.float()[:, None] * (10000.0 ** (-torch.arange(0, width, 2).float() / width))
        self.register_buffer("time", torch.stack((phase.sin(), phase.cos()), -1).flatten(-2), persistent=False)

    def forward(self, x):
        h = self.norm(x)
        q, k = self.qk(h + self.time).chunk(2, dim=-1)
        return q, k, self.v(h)


class _Attention(nn.Module):
    def __init__(self, width, heads, future, hist, joint):
        super().__init__()
        self.ref = _Stream(width, torch.arange(1, future + 1))
        self.obs = _Stream(width, torch.arange(1 - hist, 1))
        self.heads, self.future, self.joint = heads, future, joint

    def _attend(self, q, k, v):
        # SDPA supports a plain math backend. No dependency on a FlashAttention extension.
        parts = [x.unflatten(-1, (self.heads, -1)).transpose(-3, -2) for x in (q, k, v)]
        mixed = F.scaled_dot_product_attention(*parts, dropout_p=0.0)
        return mixed.transpose(-3, -2).flatten(-2)

    def forward(self, ref, obs):
        a, b = self.ref(ref), self.obs(obs)
        if self.joint:
            mixed = self._attend(*(torch.cat(pair, dim=-2) for pair in zip(a, b)))
            r, o = mixed[..., :self.future, :], mixed[..., self.future:, :]
        else:
            # Same projections and parameter count, but no cross-stream access.
            r, o = self._attend(*a), self._attend(*b)
        return ref + self.ref.out(r), obs + self.obs.out(o)


class _SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, 2 * hidden)
        self.down = nn.Linear(hidden, width)

    def forward(self, x):
        gate, value = self.up(self.norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * value)


class _Decoder(nn.Module):
    def __init__(self, future, hist, obs_dim, act_dim, width, heads, hidden, readout, attention, ffn):
        super().__init__()
        self.ref_shape = (future, width)
        self.obs_shape = (hist, obs_dim)
        self.ref_size = future * width
        # Keep the history projection and action layer first/last for MuonAdam.
        self.obs = nn.Linear(obs_dim, width)
        self.mix = None if attention == "none" else _Attention(width, heads, future, hist, attention == "joint")
        self.ref_ffn = _SwiGLU(width, hidden) if ffn == "swiglu" else nn.Identity()
        self.obs_ffn = _SwiGLU(width, hidden) if ffn == "swiglu" else nn.Identity()
        self.read = nn.Linear((future + hist) * width, readout)
        self.action = nn.Linear(readout, act_dim)
        with torch.no_grad():
            self.action.weight.mul_(0.01)
            self.action.bias.zero_()

    def forward(self, x):
        ref = x[..., :self.ref_size].unflatten(-1, self.ref_shape)
        obs = self.obs(x[..., self.ref_size:].unflatten(-1, self.obs_shape))
        if self.mix is not None:
            ref, obs = self.mix(ref, obs)
        flat = torch.cat((self.obs_ffn(obs).flatten(-2), self.ref_ffn(ref).flatten(-2)), dim=-1)
        return self.action(F.silu(self.read(flat)))


def build_fusion(spec: dict, goal_dim: int, obs_dim: int, hist: int, act_dim: int) -> tuple[nn.Module, nn.Module]:
    """Build an encoder and correction decoder. Defaults target a 24 GB GPU.

    attention=self isolates per-modality attention without changing parameters.
    attention=none and/or ffn=none remove the corresponding residual blocks.
    Set width=192, heads=4, hidden=512, readout=192 for the paper-sized variant.
    """
    cfg = {"kind": "fusion", "attention": "joint", "ffn": "swiglu",
           "width": 64, "heads": 2, "hidden": 160, "readout": 512}
    unknown = set(spec) - set(cfg)
    if unknown:
        raise ValueError(f"Unknown fusion keys: {sorted(unknown)}")
    cfg.update(spec)
    if cfg.pop("kind") != "fusion" or cfg["attention"] not in ("none", "self", "joint") or cfg["ffn"] not in ("none", "swiglu"):
        raise ValueError(f"Invalid fusion config: {spec}")
    if any(type(cfg[k]) is not int or cfg[k] <= 0 for k in ("width", "heads", "hidden", "readout")):
        raise ValueError("width, heads, hidden and readout must be positive integers")
    if cfg["width"] % 2 or cfg["width"] % cfg["heads"]:
        raise ValueError("width must be even and divisible by heads")
    # MotionLib.goal: dp[3], rot[6], v[3], w[3], q[J], qd[J].
    frame = 15 + 2 * act_dim
    future, extra = divmod(goal_dim, frame)
    if extra or future < 1 or hist < 1:
        raise ValueError("Expected a whole number of reference frames and positive history length")
    enc = nn.Sequential(nn.Unflatten(-1, (future, frame)), nn.Linear(frame, cfg["width"]), nn.Flatten(-2))
    return enc, _Decoder(future, hist, obs_dim, act_dim, **cfg)
