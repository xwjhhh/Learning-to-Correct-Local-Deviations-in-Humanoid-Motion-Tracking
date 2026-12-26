"""Joint-conditioned dynamics for G1. Same trainable weights as the raw WM."""
from __future__ import annotations

import random

import torch
from torch import nn

from .networks import WorldModel


MODES = ("pair_sum", "pair_gate", "cross_gate", "late_gate", "shuffle_gate")


def joint_graph(shuffle=False):
    """Undirected links between immediately successive driven joints in G1.

    The free pelvis is not a joint token. No direct edge between the hips.
    The global trunk remains available for interaction across branches.
    """
    adjacency = torch.zeros(29, 29)
    edges = [(14, 15), (14, 22)]
    for start, end in ((0, 5), (6, 11), (12, 14), (15, 21), (22, 28)):
        edges.extend((i, i+1) for i in range(start, end))
    for i, j in edges:
        adjacency[i, j] = adjacency[j, i] = 1
    degree = adjacency.sum(1)
    if shuffle:
        # Relabel only within a degree class so even each receiving joint's
        # local weight and number of messages are held fixed. No global RNG.
        rng = random.Random(20261215)
        permutation = torch.arange(29)
        for d in (1, 2):
            nodes = torch.where(degree == d)[0].tolist()
            permutation[nodes] = torch.tensor(rng.sample(nodes, len(nodes)))
        adjacency = adjacency[permutation][:, permutation]
    return 0.5 * (torch.eye(29) + adjacency / degree[:, None])


class JointNet(nn.Sequential):
    """Intervene once before a SiLU using a bounded joint-local signal.

    A joint gets four banks of eight channels. q, qdot, action, and offset
    each have a bank, in the same order in every mode. Their projected
    hidden values still depend on all inputs, not just that joint.
    """
    def __init__(self, trunk, mode):
        super().__init__(*trunk.children())
        self.mode = mode
        self.layer = 7 if mode == "late_gate" else 1
        if mode in ("cross_gate", "shuffle_gate"):
            self.register_buffer("graph", joint_graph(mode == "shuffle_gate"))
        else:
            self.register_buffer("graph", None)

    def signal(self, x):
        # Normalized 133-D raw input: root13 | q29 | qd29 | a29 |
        # friction1 | encoder_offset29 | CoM3.
        local = torch.stack((x[..., 13:42], x[..., 42:71],
                             x[..., 71:100], x[..., 101:130]), -1)
        if self.graph is not None:
            # Fold batch and four fields together for a single small GEMM.
            flat = local.transpose(-2, -1).reshape(-1, 29)
            local = (flat @ self.graph.T).reshape(*x.shape[:-1], 4, 29).transpose(-2, -1)
        return torch.tanh(0.5 * local).unsqueeze(-1)

    def forward(self, x):
        h = x
        for i, module in enumerate(self):
            h = module(h)
            if i == self.layer:
                grouped = h[..., :928].unflatten(-1, (29, 4, 8))
                z = self.signal(x).to(h.dtype)
                if self.mode == "pair_sum":
                    grouped = grouped + z
                else:
                    grouped = grouped * (1 + z)
                h = torch.cat((grouped.flatten(-3), h[..., 928:]), -1)
        return h


def build_wm(mode, robot, layout, **options):
    """Use the ordinary 133-D input, training normalization and integrator."""
    wm = WorldModel(robot.num_joints, layout.dim, use_prev_action=robot.has_action_delay, **options)
    if mode == "raw":
        return wm
    if mode not in MODES:
        raise ValueError(f"Unknown G1 WM intervention: {mode}")
    if (robot.name != "g1" or robot.num_joints != 29 or robot.has_action_delay
            or layout.slices["joint_offset"] != slice(1, 30) or wm.in_dim != 133):
        raise ValueError("JointNet expects raw undelayed G1 inputs and 33-D xi")
    if (len(wm.net) != 10 or any(wm.net[i].out_features != 1024 for i in (0, 3, 6))
            or any(not isinstance(wm.net[i], nn.LayerNorm) for i in (1, 4, 7))):
        raise ValueError("JointNet requires the H06 three 1024-wide normalized layers")
    wm.net = JointNet(wm.net, mode)
    return wm
