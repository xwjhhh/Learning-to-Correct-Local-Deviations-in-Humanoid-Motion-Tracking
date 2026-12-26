"""Actor-only long-reference ablation. See review_future_preview_proposal.md."""
from functools import partial

import torch
from torch import nn

from .networks import mlp


def layout(spec):
    """Extra offsets are 1-based, all in the same clip; construct just once."""
    if not spec or spec.get("kind") != "future":
        return (), 0
    extra = set(spec) - {"kind", "feedback", "source", "count", "channels", "end"}
    if extra or spec.get("feedback") != "ff":
        raise ValueError("future requires the E06 velocity feed-forward and a valid layout")
    n, c, end = spec.get("count", 40), spec.get("channels", 1), spec.get("end", 50)
    if any(type(x) is not int for x in (n, c, end)):
        raise ValueError("count, channels and end must be integers")
    if spec.get("source") == "near4" and (n, c, end) == (40, 1, 50):
        return tuple(i for i in range(1, 11) for _ in range(4)), 1
    if spec.get("source") == "far" and 2 <= n <= end - 10 and 11 < end <= 100 and 1 <= c <= 8:
        return tuple(11 + round(i * (end - 11) / (n - 1)) for i in range(n)), c
    raise ValueError(f"unsupported future-frame configuration: {spec}")


def actor_goal(motion, args):
    """Raw extended references for the policy. Keep MotionLib.goal_dim and the critic unchanged."""
    extra, _ = layout(args.get("pi_spec"))
    if not extra:
        return motion.goal
    if args["goal_frames"] != 10 or args["hist"] != 10:
        raise ValueError("expected 10 recent observations and 10 near references")
    offsets = torch.tensor((*range(1, 11), *extra), device=motion.device, dtype=torch.long)
    return partial(motion.goal, offsets=offsets)


class FutureCodes(nn.Module):
    """Keep the standardized near goals as-is; share one encoder across all extra frames."""
    def __init__(self, count, channels):
        super().__init__()
        self.count = count
        self.net = nn.Sequential(nn.Linear(73, 32), nn.SiLU(), nn.Linear(32, channels))

    def forward(self, goals):
        extra = goals[..., 730:].unflatten(-1, (self.count, 73))
        return torch.cat((goals[..., :730], self.net(extra).flatten(-2)), dim=-1)


def build(spec, goal_dim, obs_dim, hist, act_dim, dec_hidden):
    offsets, channels = layout(spec)
    if (goal_dim, obs_dim, hist, act_dim) != (730, 99, 10, 29):
        raise ValueError("future is defined only for 10+10 G1 windows")
    n = len(offsets)
    enc = FutureCodes(n, channels)
    dec = mlp(730 + n * channels + hist * obs_dim, list(dec_hidden), act_dim)
    with torch.no_grad():
        dec[-1].weight.mul_(0.01)
        dec[-1].bias.zero_()
    return enc, dec, "linear", goal_dim + 73 * n
