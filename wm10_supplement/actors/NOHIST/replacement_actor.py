"""G1 control by fitting a line to each limb's weighted reference trajectory."""
import torch
from torch import nn


class LimbServo(nn.Module):
    def __init__(self, shared):
        super().__init__()
        self.shared = shared
        self.register_buffer("time", torch.linspace(-1., 1., 10))
        self.history = nn.Sequential(nn.Linear(210, 160), nn.ELU())
        self.vote = nn.Sequential(nn.Linear(160 + 140, 128), nn.ELU(), nn.Linear(128, 10))
        self.local = nn.Sequential(nn.Linear(160 + 30, 192), nn.ELU())
        self.root = nn.Sequential(nn.Linear(270, 192), nn.ELU())
        self.coordinate = nn.Sequential(
            nn.Linear(6 * 192, 1536), nn.ELU(), nn.Linear(1536, 768), nn.ELU(),
            nn.Linear(768, 5 * 128), nn.ELU(),
        )
        self.servo = nn.Sequential(nn.Linear(192 + 128, 192), nn.ELU())
        self.action = nn.Linear(192, 7)
        with torch.no_grad():
            self.action.weight.mul_(.01)
            self.action.bias.zero_()

    @staticmethod
    def parts(x):
        # [B, 10, features, 29] -> [B, 5, 10, features*7]. Keep G1 joint order.
        pad = x.new_zeros(*x.shape[:-1], 4)
        padded = torch.cat((x[..., :6], pad[..., :1], x[..., 6:12], pad[..., :1],
                            x[..., 12:15], pad, x[..., 15:]), -1)
        return padded.unflatten(-1, (5, 7)).movedim(-2, 1).flatten(-2)

    def fit(self, scores, target):
        # Average votes before softmax for a common time, never joint values.
        if self.shared:
            scores = scores.mean(1, keepdim=True)
        p = torch.softmax(scores.float() - 0.5 * self.time, -1)
        center = (p * self.time).sum(-1, keepdim=True)
        dt = self.time - center
        spread = (p * dt.square()).sum(-1, keepdim=True)
        # Intercept at the probability centroid and ridge-stabilized slope.
        slope_filter = p * dt / (spread + .05)
        kernels = torch.stack((p, slope_filter), -2)
        trend = (kernels @ target).flatten(-2)
        moments = torch.cat((center, spread), -1).expand(-1, 5, -1)
        return torch.cat((trend, moments.to(trend.dtype)), -1)

    def forward(self, x):
        goal = x[..., :730].reshape(-1, 10, 73)
        obs = x[..., 730:].reshape(-1, 10, 99)
        past = self.parts(torch.cat((obs[..., :58], obs[..., 64:93]), -1).unflatten(-1, (3, 29)))
        target = self.parts(goal[..., 15:].unflatten(-1, (2, 29)))
        state = self.history(past.flatten(2))
        scores = self.vote(torch.cat((torch.zeros_like(state), target.flatten(2)), -1))
        # Only the fitted trajectories, not the original joint goals, reach control.
        local = self.local(torch.cat((state, self.fit(scores, target)), -1))
        root = self.root(torch.cat((obs[..., 58:64], obs[..., 93:], goal[..., :15]), -1).flatten(1))
        global_in = torch.cat((local.flatten(1), root), -1)
        messages = self.coordinate(global_in).reshape(-1, 5, 128)
        y = self.action(self.servo(torch.cat((local, messages), -1)))
        action = torch.cat((y[:, :2, :6].flatten(1), y[:, 2, :3], y[:, 3:].flatten(1)), -1)
        return action.reshape(*x.shape[:-1], 29)


def build():
    return nn.Identity(), LimbServo(shared=False), "linear"
