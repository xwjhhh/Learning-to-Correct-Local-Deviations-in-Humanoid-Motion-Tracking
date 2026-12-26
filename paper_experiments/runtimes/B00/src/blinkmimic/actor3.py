"""Fixed-window temporal policies. Only the readout spans the entire sequence densely."""
import torch
from torch import nn
from torch.nn import functional as F


MODES = ("tcn", "tcn_local", "tcn_split", "tcn_reverse", "ssm", "ssm_fixed")


class DilatedTCN(nn.Module):
    """All 10 pairs are available at action time, so symmetric padding is valid."""
    def __init__(self, width, dilations):
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv1d(width, width, 3, dilation=d, padding=d) for d in dilations
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        for conv in self.convs:
            x = x + F.elu(conv(x))
        return x.transpose(1, 2)


class DiagonalScan(nn.Module):
    """Eight independent time scales with zero initial state for each window.

    Unroll h[t] = a h[t-1] + (1-a) x[t] into one tiny causal matrix per group.
    Its size is independent of batch size. No persistent state crosses rollouts.
    """
    def __init__(self, length, learnable):
        super().__init__()
        # BlinkMimic applies foreach_lerp_ to all parameters AND buffers for EMA.
        t = torch.arange(length, dtype=torch.float32)
        lag = t[:, None] - t[None, :]
        self.register_buffer("lags", lag.clamp_min(0), persistent=False)
        self.register_buffer("causal", (lag >= 0).float(), persistent=False)
        logits = torch.logit(torch.linspace(.2, .9, 8))
        if learnable:
            self.logits = nn.Parameter(logits)
        else:
            self.register_buffer("logits", logits)

    def forward(self, x):
        b, t, c = x.shape
        g = self.logits.numel()
        a = self.logits.sigmoid()[:, None, None]
        kernel = (1. - a) * a.pow(self.lags) * self.causal
        u = x.reshape(b, t, g, c // g).permute(2, 1, 0, 3).reshape(g, t, -1)
        h = torch.bmm(kernel.to(x.dtype), u)
        return h.reshape(g, t, b, c // g).permute(2, 1, 0, 3).reshape(b, t, c)


class TemporalDecoder(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unsupported actor3 mode {mode!r}")
        self.mode = mode
        if mode == "tcn_split":
            self.ref = nn.Linear(73, 48)
            self.obs = nn.Linear(99, 48)
        else:
            self.project = nn.Linear(172, 96)
        if mode.startswith("tcn"):
            self.core = DilatedTCN(96, (1, 1, 1) if mode == "tcn_local" else (1, 2, 4))
        else:
            self.core = nn.Sequential(
                DiagonalScan(10, mode == "ssm"), nn.Linear(96, 96), nn.ELU()
            )
        self.readout = nn.Sequential(nn.Linear(960, 1024), nn.ELU(), nn.Linear(1024, 29))
        with torch.no_grad():
            self.readout[-1].weight.mul_(.01)
            self.readout[-1].bias.zero_()

    def forward(self, x):
        ref = x[..., :730].reshape(-1, 10, 73)
        obs = x[..., 730:].reshape(-1, 10, 99)
        # The final pair normally contains the next target and current observation.
        if self.mode != "tcn_reverse":
            ref = ref.flip(1)
        if self.mode == "tcn_split":
            h = torch.cat((self.ref(ref), self.obs(obs)), -1)
        else:
            h = self.project(torch.cat((ref, obs), -1))
        y = self.core(F.elu(h))
        return self.readout(y.flatten(1)).reshape(*x.shape[:-1], 29)


def build_actor(mode, goal_dim, obs_dim, hist, act_dim):
    if (goal_dim, obs_dim, hist, act_dim) != (730, 99, 10, 29):
        raise ValueError("actor3 expects 10x73 reference, 10x99 observations and 29 actions")
    return nn.Identity(), TemporalDecoder(mode), "linear"
