"""E06 value-only ablation with exactly the stock Critic parameterization.

The actor receives the original E06 inputs and skips. The critic sees the
unchanged concatenation of MDP.critic_features and MotionLib.goal. Its first
nonlinearity now precedes fusion. This tests whether a strong contribution
from a long reference can suppress state-error gradients in the first ELU.
"""

from torch import nn
from torch.nn import functional as F

from .networks import Critic


class _SeparateELU(nn.Sequential):
    def __init__(self, original, goal_dim):
        super().__init__(*original)
        self.prefix = self[0].in_features - goal_dim

    def forward(self, x):
        # Share the first bias equally. Each element of the original weight
        # participates exactly once. Batches can include a leading time axis.
        weight = self[0].weight
        bias = self[0].bias * 0.5
        h = F.linear(x[..., :self.prefix], weight[:, :self.prefix], bias)
        g = F.linear(x[..., self.prefix:], weight[:, self.prefix:], bias)
        merged = self[1](h) + self[1](g)
        return self[4](self[3](self[2](merged)))


class SplitCritic(Critic):
    """Preserve RunningNorm, run_mlp autocast, optimizer layout and RNG consumption."""

    def __init__(self, in_dim: int, goal_dim: int):
        if not 0 < goal_dim < in_dim:
            raise ValueError("Expected both critic features and a nonempty reference suffix")
        super().__init__(in_dim)
        self.net = _SeparateELU(self.net, goal_dim)
