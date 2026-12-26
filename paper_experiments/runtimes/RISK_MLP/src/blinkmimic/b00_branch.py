"""One 0.1-scaled correction in parallel with the unmodified B00 action path."""
import torch
from torch import nn

from .networks import mlp


MODES = {
    "AR01": "tcn", "AR02": "tcn_local", "AR03": "tcn_split",
    "AR04": "tcn_reverse", "AR05": "ssm", "AR06": "ssm_fixed",
    "PH01": "shared", "PH02": "local", "PH03": "swap",
    "PH04": "no_vel", "PH05": "global", "AT01": "pool", "AT02": "cross",
}


def make_branch(name):
    mode = MODES[name]
    if name.startswith("AR"):
        from .actor3 import TemporalDecoder
        return TemporalDecoder(mode)
    if name.startswith("PH"):
        from .phase3 import PhaseDecoder
        return PhaseDecoder(mode)
    from .block_attention import _BlockReadout
    branch = _BlockReadout(mode, 29)
    # Like AR and PH, initialize the branch output in B00 action units.
    with torch.no_grad():
        branch.read.weight.mul_(.01)
    return branch


class PackedEncoder(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, goal):
        # Match run_mlp(...).float() followed by tanh even inside BF16 autocast.
        z = torch.tanh(self.net(goal).float())
        return torch.cat((z, goal), -1)


class ParallelDecoder(nn.Module):
    def __init__(self, dec, name):
        super().__init__()
        # Preserve the first and last B00 Linear for MuonAdam's traversal.
        self.trunk = dec[:-1]
        # Extra parameters must not shift the following critic initialization.
        with torch.random.fork_rng(devices=[]):
            self.branch = make_branch(name)
        self.action = dec[-1]

    def forward(self, x):
        # The raw normalized reference is visible only to the parallel branch.
        z = x[..., :32]
        history = x[..., 762:]
        main = self.action(self.trunk(torch.cat((z, history), -1)))
        correction = self.branch(x[..., 32:])
        return main.float() + .1 * correction.float()


def build_branch(name, goal_dim, obs_dim, hist, act_dim, enc_hidden, dec_hidden,
                 z_dim, z_activation):
    if name not in MODES:
        raise ValueError(f"Unknown B00 branch: {name!r}")
    if (goal_dim, obs_dim, hist, act_dim, z_dim, z_activation) != (730, 99, 10, 29, 32, "tanh"):
        raise ValueError("B00 requires 10x73 goals, 10x99 history, 29 actions and a 32-D tanh code")
    # Build *both* original networks before drawing any random branch weights.
    enc = mlp(goal_dim, list(enc_hidden), z_dim)
    dec = mlp(z_dim + obs_dim * hist, list(dec_hidden), act_dim)
    with torch.no_grad():
        dec[-1].weight.mul_(.01)
        dec[-1].bias.zero_()
    return PackedEncoder(enc), ParallelDecoder(dec, name), "linear"
