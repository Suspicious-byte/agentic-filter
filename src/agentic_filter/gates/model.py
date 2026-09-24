"""The GCN shared by G2 and G3 (BUILD_SPEC §7.2)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv, global_max_pool, global_mean_pool


class GateGCN(nn.Module):
    """Returns logits, one per graph. G3 trains them under BCEWithLogitsLoss and
    takes the sigmoid to score; G2 scales them itself, since a sigmoid saturates
    to 1.0 in float32 above about 17 and would tie the riskiest graphs."""

    def __init__(self, in_dim: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.convs = nn.ModuleList(
            GCNConv(in_dim if i == 0 else hidden, hidden) for i in range(layers)
        )
        self.dropout = dropout
        self.hidden = hidden
        self.head = nn.Linear(2 * hidden, hidden // 2)
        self.out = nn.Linear(hidden // 2, 1)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor
    ) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index).relu()
            if i < len(self.convs) - 1:
                x = F.dropout(x, self.dropout, self.training)
        # Mean-pool channels come first, max-pool channels from `hidden` on.
        h = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)
        return self.out(self.head(h).relu()).squeeze(-1)
