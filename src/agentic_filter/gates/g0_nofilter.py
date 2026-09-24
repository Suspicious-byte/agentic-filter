"""G0: no filter. Every function goes to the auditor."""

from __future__ import annotations

from agentic_filter.gates.base import Sample


class NoFilter:
    name = "g0"

    def fit(self, train: list[Sample], val: list[Sample]) -> None:
        pass

    def score(self, sample: Sample) -> float:
        return 1.0
