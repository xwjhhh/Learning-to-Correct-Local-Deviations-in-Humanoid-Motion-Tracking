"""G1 actuator input ablation for the learned dynamics only."""
from __future__ import annotations

import math

import torch
from torch import nn

from .mdp import invariant_features
from .networks import RunningNorm, WorldModel


class TargetWorldModel(WorldModel):
    """Merge equivalent action / offset pairs before fitting the input normalizer."""

    def __init__(self, mode, robot, layout, **options):
        j = robot.num_joints
        if mode not in ("target", "error"):
            raise ValueError(f"Unknown actuator feature {mode!r}")
        if robot.name != "g1" or j != 29 or robot.has_action_delay:
            raise ValueError("This actuator representation assumes an undelayed 29-joint G1")
        offset = layout.slices["joint_offset"]
        if offset != slice(1, 1 + j) or layout.dim != 33:
            raise ValueError("Expected G1 friction, 29 joint offsets, and 3 CoM coordinates")
        super().__init__(j, layout.dim, use_prev_action=False, **options)
        self.mode = mode
        # Initialize as usual, then drop the offset columns. This consumes exactly
        # the same RNG draws as the control, including for subsequent policy and
        # critic initialization. Restore Linear's default bound for fan_in=104.
        first = self.net[0]
        start = self.in_dim - layout.dim + offset.start
        self.in_dim -= j
        bound_ratio = math.sqrt(first.in_features / self.in_dim)
        with torch.no_grad():
            first.in_features = self.in_dim
            first.weight = nn.Parameter(torch.cat((first.weight[:, :start], first.weight[:, start+j:]), 1) * bound_ratio)
            first.bias.mul_(bound_ratio)
        self.in_norm = RunningNorm(self.in_dim)
        self.register_buffer("offset_scale", layout.scale[offset].detach().clone())
        self.register_buffer("offset_center", layout.center[offset].detach().clone())
        self.register_buffer("default_q", torch.tensor(robot.default_joint_pos_list(), dtype=torch.float32))
        self.register_buffer("action_scale", torch.tensor(robot.action_scale_list(), dtype=torch.float32))

    def inputs(self, S, a, a_prev, xi_n):
        # XiLayout.normalize was applied to xi before this call. Restore radians
        # only for the target, retaining normalized friction and CoM.
        end = self.num_j + 1
        offset = xi_n[..., 1:end] * self.offset_scale + self.offset_center
        command = self.default_q + offset + self.action_scale * a
        if self.mode == "error":
            command = command - S[4]
        return torch.cat((invariant_features(S), command, xi_n[..., :1], xi_n[..., end:]), -1)


def build_wm(mode, robot, layout, **options):
    """Use the training checkpoint's wm_input mode also when reconstructing the model."""
    if mode == "raw":
        return WorldModel(robot.num_joints, layout.dim, use_prev_action=robot.has_action_delay, **options)
    return TargetWorldModel(mode, robot, layout, **options)
