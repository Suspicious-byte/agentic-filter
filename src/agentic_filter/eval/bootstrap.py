"""95% bootstrap intervals over functions at a fixed threshold (BUILD_SPEC §9.2).

The threshold is the one chosen on val; only the test functions are resampled.
Recall retained is recomputed within each resample, against G0 on the same
resample. A resample where a quantity is undefined (no vulnerable function
drawn, say) is counted, not dropped silently.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from agentic_filter.eval.metrics import Outcome, metrics

if TYPE_CHECKING:
    from agentic_filter.eval.simulate import Split

KEYS = ("functions_saved", "requests_saved", "recall_retained", "recall", "precision", "f1")


def resamples(n: int, b: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def intervals(
    s: Split, admitted: np.ndarray, vuln: np.ndarray, idx: np.ndarray
) -> dict[str, dict[str, float | int | None]]:
    """For each quantity: the 2.5th and 97.5th percentiles over the resamples
    where it is defined, and how many resamples left it undefined."""
    label, said = s.label[idx], (admitted & vuln)[idx]
    adm = admitted[idx]
    sums = {
        "positives": label.sum(1),
        "admitted": adm.sum(1),
        "admitted_positives": (adm & label).sum(1),
        "tp": (said & label).sum(1),
        "fp": (said & ~label).sum(1),
        "g0_tp": (vuln[idx] & label).sum(1),
        "requests": s.requests[idx].sum(1),
        "requests_admitted": (s.requests[idx] * adm).sum(1),
        "confirmed_usd": s.confirmed_usd[idx].sum(1),
        "confirmed_admitted": (s.confirmed_usd[idx] * adm).sum(1),
        "unknown_usd": s.unknown_usd[idx].sum(1),
        "unknown_admitted": (s.unknown_usd[idx] * adm).sum(1),
    }
    values: dict[str, list[float]] = {k: [] for k in KEYS}
    undefined = dict.fromkeys(KEYS, 0)
    n = idx.shape[1]
    for r in range(idx.shape[0]):
        o = Outcome(
            n=n,
            **{
                k: int(sums[k][r])
                for k in ("positives", "admitted", "admitted_positives", "tp", "fp")
            },
            **{
                k: float(sums[k][r])
                for k in (
                    "requests",
                    "requests_admitted",
                    "confirmed_usd",
                    "confirmed_admitted",
                    "unknown_usd",
                    "unknown_admitted",
                )
            },
        )
        g0 = sums["g0_tp"][r] / sums["positives"][r] if sums["positives"][r] else None
        m = metrics(o, g0)
        for k in KEYS:
            if m[k] is None:
                undefined[k] += 1
            else:
                values[k].append(m[k])
    out = {}
    for k in KEYS:
        lo, hi = np.percentile(values[k], [2.5, 97.5]) if values[k] else (None, None)
        out[k] = {
            "lo": None if lo is None else float(lo),
            "hi": None if hi is None else float(hi),
            "undefined": undefined[k],
        }
    return out
