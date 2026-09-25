"""Every metric the experiment reports is defined here and nowhere else (BUILD_SPEC §9.2)."""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.metrics import average_precision_score


def auc_pr(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the precision-recall curve, as average precision: the
    step-wise sum over thresholds, never interpolated. A constant score gets
    the prevalence, which is the majority baseline."""
    if not any(labels):
        raise ValueError("auc_pr: no positive label")
    return float(average_precision_score(labels, scores))
