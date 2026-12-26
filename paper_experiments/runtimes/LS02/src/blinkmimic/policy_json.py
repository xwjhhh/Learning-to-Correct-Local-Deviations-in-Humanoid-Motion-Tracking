"""Declarative policy variants. No dynamic Python targets are accepted."""
import torch
from torch import nn
from .networks import mlp


class BroadTanh(nn.Module):
    """Unit slope at the origin with wider limits."""
    def forward(self, x):
        return 8. * torch.tanh(x * .125)


class ReferenceBypass(nn.Module):
    """A normalized preview in parallel with the linear motion code."""
    def __init__(self, encoder, n):
        super().__init__()
        self.encoder, self.n = encoder, n

    def forward(self, x):
        return torch.cat((self.encoder(x), x[..., :self.n]), dim=-1)


class History(nn.Module):
    """One anchor and the adjacent increments retain all ten observations."""
    def __init__(self, net, z_dim, hist, obs_dim, delta, readout):
        super().__init__()
        self.z_dim, self.hist, self.obs_dim = z_dim, hist, obs_dim
        self.delta, self.readout = delta, readout
        self.net = net

    def forward(self, x):
        z = x[..., :self.z_dim]
        obs = x[..., self.z_dim:].unflatten(-1, (self.hist, self.obs_dim))
        now = obs[..., -1, :]
        if self.delta:
            obs = torch.cat((obs[..., 1:, :] - obs[..., :-1, :], obs[..., -1:, :]), -2)
            x = torch.cat((z, obs.flatten(-2)), -1)
        if self.readout == "none":
            return self.net(x)
        for layer in self.net[:-1]:
            x = layer(x)
        if self.readout == "now":
            extra = now
        elif self.readout == "ref":
            extra = z
        else:
            extra = torch.cat((now, z), -1)
        return self.net[-1](torch.cat((x, extra), -1))


class Reference(nn.Module):
    """Preserve the first reference frame, encode other frames as increments."""
    def __init__(self, net, frame):
        super().__init__()
        self.net, self.frame = net, frame

    def forward(self, x):
        y = x.unflatten(-1, (-1, self.frame))
        return self.net(torch.cat((y[..., :1, :], y[..., 1:, :] - y[..., :-1, :]), -2).flatten(-2))


def build_policy(spec, goal_dim, obs_dim, hist, act_dim, enc_hidden, dec_hidden, z_dim, z_activation):
    spec = dict(spec)
    if "branch" in spec:
        if set(spec) != {"kind", "branch"} or spec["kind"] != "mlp":
            raise ValueError("B00 branches accept only kind=mlp and one branch ID")
        from .b00_branch import build_branch
        return build_branch(spec["branch"], goal_dim, obs_dim, hist, act_dim,
                            enc_hidden, dec_hidden, z_dim, z_activation)
    spec.pop("feedback", None)
    kind = spec.get("kind")
    if kind in ("actor3", "phase3"):
        if kind == "actor3":
            from .actor3 import build_actor
        else:
            from .phase3 import build_actor
        return build_actor(spec["mode"],goal_dim,obs_dim,hist,act_dim)
    if kind == "replacement":
        if spec != {'kind': 'replacement', 'actor': 'LS02', 'z_dim': 730, 'z_activation': 'linear', 'ref_skip': True} or (goal_dim,obs_dim,hist,act_dim) != (730,99,10,29):
            raise ValueError("Wrong actor or input layout for this runtime")
        if (z_dim,z_activation) != (spec["z_dim"],"linear"):
            raise ValueError("Replacement transport shape mismatch")
        # Keep the downstream Critic's RNG state equal to B00, while the
        # replacement itself gets a paired deterministic initialization.
        # Draw the same CPU weight and bias counts; no B00 layers are built.
        for widths in ((730,2048,1024,512,256,32),(1022,2048,1024,512,256,29)):
            for a,b in zip(widths,widths[1:]):
                torch.empty(b,a).uniform_()
                torch.empty(b).uniform_()
        with torch.random.fork_rng(devices=[]):
            from .replacement_actor import build
            actor = build()
        return actor
    attn = spec.pop("blocks", None)
    if kind == "temporal":
        from .temporal import build_temporal
        return build_temporal(spec,goal_dim,obs_dim,hist,act_dim,enc_hidden,dec_hidden,z_dim,z_activation)
    if kind == "fusion":
        from .fusion import build_fusion
        return (*build_fusion(spec, goal_dim, obs_dim, hist, act_dim), "linear")
    if kind not in ("mlp", "early"):
        raise ValueError("kind must be mlp, early or fusion")
    dz = spec.get("z_dim", z_dim)
    za = spec.get("z_activation", z_activation)
    late = spec.get("readout", "none")
    delta, preview = spec.get("delta", False), spec.get("ref_delta", False)
    activations = {"elu": nn.ELU, "silu": nn.SiLU}
    act = activations[spec.get("act", "elu")]
    allowed = {"kind", "delta", "ref_delta", "act", "readout", "decoder", "preview"}
    if kind == "mlp":
        allowed.update(("z_dim", "z_activation", "encoder", "z_transform", "bypass"))
    if set(spec) - allowed or late not in ("none", "now", "ref", "both"):
        raise ValueError(f"unknown policy options {spec}")
    if type(delta) is not bool or type(preview) is not bool or type(dz) is not int or dz < 1 or za not in ("tanh","linear"):
        raise ValueError("invalid history or latent configuration")
    enc_hidden = spec.get("encoder", enc_hidden)
    dec_hidden = spec.get("decoder", dec_hidden)
    for widths in (enc_hidden, dec_hidden):
        if not isinstance(widths, (list, tuple)) or len(widths) < 2 or not all(type(v) is int and 0 < v <= 8192 for v in widths):
            raise ValueError("expected at least two positive hidden widths")
    if kind == "early":
        enc, dz, za = nn.Identity(), goal_dim, "linear"
    else:
        enc = mlp(goal_dim, list(enc_hidden), dz, act=act)
        if "z_transform" in spec:
            if za != "linear":
                raise ValueError("latent transform requires linear z_activation")
            if spec["z_transform"] == "tanh8":
                enc.append(BroadTanh())
            elif spec["z_transform"] == "rms":
                enc.append(nn.RMSNorm(dz, eps=1e-6, elementwise_affine=False))
            else:
                raise ValueError("unknown latent transform")
    if preview:
        enc = Reference(enc, 15 + 2 * act_dim)
    if "preview" in spec:
        from .preview import build_preview
        enc, dz = build_preview(enc, dz, goal_dim, act_dim, spec, za)
    if "bypass" in spec:
        if za != "linear" or spec["bypass"] not in ("first", "all"):
            raise ValueError("bypass needs a linear code and first or all frames")
        n = 15 + 2 * act_dim if spec["bypass"] == "first" else goal_dim
        enc = ReferenceBypass(enc, n)
        dz += n
    dec = mlp(dz + obs_dim * hist, list(dec_hidden), act_dim, act=act)
    if late != "none":
        width = (obs_dim if late in ("now", "both") else 0) + (dz if late in ("ref","both") else 0)
        dec[-1] = nn.Linear(dec_hidden[-1] + width, act_dim)
    with torch.no_grad():
        dec[-1].weight.mul_(0.01)
        dec[-1].bias.zero_()
    if delta or late != "none":
        dec = History(dec, dz, hist, obs_dim, delta, late)
    if attn:
        assert kind=="early"
        from .block_attention import E06Blocks
        dec = E06Blocks(dec,attn)
    return enc, dec, za
