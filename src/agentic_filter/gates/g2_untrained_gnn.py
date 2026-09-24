"""G2: hand-weighted risk propagation over the PDG, in G3's architecture (§7.3)."""

from __future__ import annotations

import torch

from agentic_filter.gates.base import Sample
from agentic_filter.gates.model import GateGCN
from agentic_filter.graphs.features import Vocab


class UntrainedGNN:
    """GateGCN with every weight set by hand and none learned.

    Every parameter is zero except these, all biases included:

    - first conv: hidden channel 0 takes each node's configured flags (risky,
      alloc and deref by default) at their configured weights, so channel 0
      holds a node's own risk;
    - every later conv: channel 0 to channel 0 with weight 1, so each layer
      carries the risk one more hop. GCNConv adds self-loops and normalises by
      degree, so after two layers a node holds its own risk and that of nodes
      up to two PDG edges away, in either direction;
    - head: the max-pooled channel 0 passes through both linear layers with
      weight 1. ReLU changes nothing: everything upstream is non-negative.

    The logit is therefore the largest two-hop risk at any node of the graph,
    and is 0 for a graph with no flagged node. No random number is drawn: the
    weights are the same on every run and every machine. Scores are the logit
    min-max scaled with the minimum and maximum over the train split, then
    clipped into [0, 1]; val and test never move the scale.
    """

    name = "g2"

    def __init__(self, vocab: Vocab, channels: dict[str, float], hidden: int, layers: int):
        self.model = GateGCN(vocab.dim, hidden, layers, dropout=0.0)
        with torch.no_grad():
            for p in self.model.parameters():
                p.zero_()
            for flag, w in channels.items():
                self.model.convs[0].lin.weight[0, vocab.column(flag)] = w
            for conv in self.model.convs[1:]:
                conv.lin.weight[0, 0] = 1.0
            self.model.head.weight[0, hidden] = 1.0
            self.model.out.weight[0, 0] = 1.0
        self.model.eval()
        self.lo: float | None = None
        self.hi: float | None = None
        self.n_fit = 0

    @torch.no_grad()
    def raw(self, sample: Sample) -> float:
        g = sample.graph
        if g is None:
            raise ValueError(f"{sample.record.fid} has no graph; g2 does not score it")
        batch = torch.zeros(g.num_nodes, dtype=torch.long)
        return float(self.model(g.x, g.edge_index, batch))

    def fit(self, train: list[Sample], val: list[Sample]) -> None:
        raws = [self.raw(s) for s in train if s.graph is not None]
        if not raws:
            raise ValueError("g2: no train graph to fit the scale on")
        self.lo, self.hi, self.n_fit = min(raws), max(raws), len(raws)
        if self.hi <= self.lo:
            raise ValueError(f"g2: every train graph has the logit {self.lo}; no scale")

    def scale(self, raw: float) -> float:
        if self.lo is None or self.hi is None:
            raise RuntimeError("g2: score before fit")
        return min(1.0, max(0.0, (raw - self.lo) / (self.hi - self.lo)))

    def score(self, sample: Sample) -> float:
        return self.scale(self.raw(sample))
