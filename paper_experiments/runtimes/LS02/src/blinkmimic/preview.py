"""Compress the standardized ten-frame reference for the decoder only.

Keep the first goal. For each of frames 2-4, 5-7 and 8-10, return either the
middle sample or a symmetric average. At 50 Hz these bins have centers at
60, 120 and 180 ms. Both summaries agree on any affine feature trajectory.
Their difference isolates discrete curvature within each three-frame bin.
The original raw first-frame skip and velocity feedback live outside this module.
"""
from torch import nn
import torch


class SegmentPreview(nn.Module):
    def __init__(self, code, frame, mode):
        super().__init__()
        self.code = code
        self.frame = frame
        self.mode = mode
        if mode in ("adaptive","grouped"):
            # All bins share one gain per feature. Starts exactly at centers.
            # Non-Linear parameters stay on Adam under the MuonAdam recipe.
            self.gain = nn.Parameter(torch.zeros(frame if mode=="adaptive" else 3))
        if mode in ("velocity", "pose"):
            mask=torch.arange(frame) >= 15+(frame-15)//2
            self.register_buffer("smooth", (mask if mode=="velocity" else ~mask).float())

    def forward(self, x):
        first = x[..., :self.frame]
        groups = x[..., self.frame:].unflatten(-1, (3, 3, self.frame))
        if self.mode == "means":
            summary = groups.mean(dim=-2)
        else:
            summary = groups[..., 1, :]
            if self.mode == "adaptive":
                # Positive gains smooth a transient, negative gains sharpen it.
                summary = summary + self.gain.tanh() * (groups.mean(dim=-2) - summary)
            elif self.mode in ("grouped","velocity","pose"):
                if self.mode=="grouped":
                    joints=(self.frame-15)//2
                    a,b,c=self.gain.tanh().unbind()
                    blend=torch.cat((a.expand(15),b.expand(joints),c.expand(joints)))
                else:
                    blend=self.smooth
                summary = summary + blend * (groups.mean(dim=-2) - summary)
        parts = (first, summary.flatten(-2))
        if self.code is not None:
            # H01 retains its entire, separate full-window reference encoder.
            parts = (self.code(x), *parts)
        return torch.cat(parts, dim=-1)


def build_preview(enc, dz, goal_dim, act_dim, spec, za):
    """Return the replacement encoder and decoder reference width before MLP construction."""
    mode = spec["preview"]
    if mode not in ("centers", "means", "adaptive","grouped","velocity","pose"):
        raise ValueError("unknown preview mode")
    if za != "linear" or "bypass" in spec or spec.get("ref_delta", False):
        raise ValueError("preview requires a linear code without bypass or reference differencing")
    frame = 15 + 2 * act_dim
    if goal_dim != 10 * frame:
        raise ValueError("preview expects ten complete MotionLib goal frames")
    if spec["kind"] == "early" and isinstance(enc, nn.Identity):
        code, width = None, 0
    elif spec["kind"] == "mlp":
        code, width = enc, dz
    else:
        raise ValueError("preview expects a raw early-fusion or an MLP reference encoder")
    return SegmentPreview(code, frame, mode), width + 4 * frame
