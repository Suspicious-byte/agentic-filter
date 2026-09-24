"""The gate contract (BUILD_SPEC §7) and what a gate is given to score."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch_geometric.data import Data

from agentic_filter.data.records import Record
from agentic_filter.graphs import dot_to_pyg as dp


@dataclass(slots=True)
class Sample:
    record: Record
    # None when the function has no graph in the build; a graph gate must not
    # score it, and the eval reports it outside the common cohort.
    graph: Data | None


class Gate(Protocol):
    name: str

    def fit(self, train: list[Sample], val: list[Sample]) -> None: ...

    def score(self, sample: Sample) -> float:
        """In [0, 1], higher is riskier."""
        ...


def samples(records: list[Record], in_build: set[str], graphs: bool) -> list[Sample]:
    """One sample per record; the graph is loaded only when asked for."""
    return [
        Sample(
            r,
            torch.load(dp.PT_DIR / f"{r.fid}.pt", weights_only=False)
            if graphs and r.fid in in_build
            else None,
        )
        for r in records
    ]
