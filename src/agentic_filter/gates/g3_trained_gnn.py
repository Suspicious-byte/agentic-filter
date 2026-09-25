"""G3: the shared GCN with learned weights, one gate per training seed (§7.4)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from agentic_filter.config import G3Config, GnnConfig
from agentic_filter.gates import train as tr
from agentic_filter.gates.base import Sample
from agentic_filter.gates.model import GateGCN


def sigmoid(z: float) -> float:
    # In float64 and split by sign, so no logit overflows exp and a logit of
    # 20 does not round to 1.0 as it would in float32.
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class TrainedGNN:
    def __init__(self, dim: int, gnn: GnnConfig, g3: G3Config, seed: int, out: Path):
        self.name = f"g3_s{seed}"
        self.dim, self.gnn, self.g3, self.seed, self.out = dim, gnn, g3, seed, out
        self.model: GateGCN | None = None
        self.info: dict[str, Any] = {}

    def trained(self) -> bool:
        return (self.out / tr.DONE).exists()

    def fit(self, train: list[Sample], val: list[Sample]) -> None:
        """Train, resume or load this seed; the best val epoch's weights are kept."""
        self.info = tr.train_seed(train, val, self.dim, self.gnn, self.g3, self.seed, self.out)
        self.model = GateGCN(self.dim, self.gnn.hidden, self.gnn.layers, self.gnn.dropout)
        self.model.load_state_dict(torch.load(self.out / tr.BEST, weights_only=True))
        self.model.eval()

    @torch.no_grad()
    def logit(self, sample: Sample) -> float:
        if self.model is None:
            raise RuntimeError(f"{self.name}: score before fit")
        g = sample.graph
        if g is None:
            raise ValueError(f"{sample.record.fid} has no graph; g3 does not score it")
        batch = torch.zeros(g.num_nodes, dtype=torch.long)
        return float(self.model(g.x, g.edge_index, batch))

    def score(self, sample: Sample) -> float:
        return sigmoid(self.logit(sample))
