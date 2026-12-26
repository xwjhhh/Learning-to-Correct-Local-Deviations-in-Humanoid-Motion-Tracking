"""Small E06 side paths differing only in uniform vs query-dependent mixing."""

import torch
from torch import nn
from torch.nn import functional as F


class _BlockReadout(nn.Module):
    width = 96
    heads = 3

    def __init__(self, mode, output_size):
        super().__init__()
        self.mode = mode
        d = self.width
        self.obs = nn.Linear(5 * 99, d)
        self.ref = nn.Linear(5 * 73, d)
        # Four ordered slots encode signed block centers and modality.
        # The two streams already use different projections; retain slot identity
        # through the memory nonlinearity in both arms of the experiment.
        self.slots = nn.Parameter(torch.randn(4, d) * 0.02)
        self.context = nn.LayerNorm(d)
        self.queries = nn.Linear(99 + 73, 4 * d)
        self.query_norm = nn.LayerNorm(d)
        self.pre = nn.LayerNorm(d)
        self.up = nn.Linear(d, 2 * 192)
        self.down = nn.Linear(192, d)
        self.read = nn.Linear(4 * d, output_size, bias=False)

    def forward(self, x):
        # Input is the same normalized E06 vector used by the MLP. Chunks are
        # H[-9:-5], H[-4:0], R[1:5], R[6:10], ranges inclusive.
        h = self.obs(x[..., 730:].unflatten(-1, (2, 5 * 99)))
        g = self.ref(x[..., :730].unflatten(-1, (2, 5 * 73)))
        blocks = torch.cat((h, g), dim=-2)
        memory = self.context(blocks + self.slots.to(blocks.dtype))
        local = torch.cat((x[..., -99:], x[..., :73]), dim=-1)
        query = self.query_norm(self.queries(local).unflatten(-1, (4, self.width)))
        if self.mode == "pool":
            mixed = memory.mean(dim=-2, keepdim=True)
        else:
            # The same projected blocks supply keys and values. This keeps the
            # uniform control parameter-matched with no unused projections.
            q = query.unflatten(-1, (self.heads, -1)).transpose(-3, -2)
            kv = memory.unflatten(-1, (self.heads, -1)).transpose(-3, -2)
            mixed = F.scaled_dot_product_attention(q, kv, kv, dropout_p=0.)
            mixed = mixed.transpose(-3, -2).flatten(-2)
        features = query + mixed
        gate, value = self.up(self.pre(features)).chunk(2, dim=-1)
        y = features + self.down(F.silu(gate) * value)
        return self.read(y.flatten(-2))


class E06Blocks(nn.Module):
    """Keep the original first/last Linear in place for the MuonAdam split."""

    def __init__(self, dec, mode):
        super().__init__()
        if mode not in ("pool", "cross"):
            raise ValueError("Use BM_ATTN=pool or BM_ATTN=cross")
        self.trunk = dec[:-1]
        # A distinct checkpoint namespace prevents loading a matched control
        # with the wrong mixing rule, even though every tensor shape matches.
        self.branch = nn.ModuleDict({mode: _BlockReadout(mode, dec[-1].in_features)})
        self.mode = mode
        self.action = dec[-1]

    def forward(self, x):
        return self.action(self.trunk(x) + 0.1 * self.branch[self.mode](x))
