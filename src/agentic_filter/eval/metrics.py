"""Every metric the experiment reports is defined here and nowhere else (BUILD_SPEC §9.2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sklearn.metrics import average_precision_score


def auc_pr(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the precision-recall curve, as average precision: the
    step-wise sum over thresholds, never interpolated. A constant score gets
    the prevalence, which is the majority baseline."""
    if not any(labels):
        raise ValueError("auc_pr: no positive label")
    return float(average_precision_score(labels, scores))


def ratio(num: float, den: float) -> float | None:
    """num / den, or None when den is 0: undefined is reported as N/A, never as 0."""
    return None if den == 0 else num / den


@dataclass(frozen=True)
class Outcome:
    """What one gate at one threshold did to a set of functions."""

    n: int
    positives: int
    admitted: int
    admitted_positives: int
    # Admitted functions the auditor called vulnerable, by true label.
    tp: int
    fp: int
    # From the ledger: every request, repairs and re-sends included.
    requests: float
    requests_admitted: float
    confirmed_usd: float
    confirmed_admitted: float
    unknown_usd: float
    unknown_admitted: float


def metrics(o: Outcome, g0_tp: int) -> dict[str, float | None]:
    """Every per-(gate, threshold) quantity of BUILD_SPEC §9.2.

    functions_saved is llm_calls_saved_pct as a fraction: functions not sent.
    requests_saved counts API requests, which a repair or a re-send makes
    differ. cost_saved is over confirmed charges; the reservations of requests
    with an unknown outcome are reported beside it, not folded in.

    recall_retained is recall(g) / recall(G0) over the same vulnerable
    functions, so it is tp / g0_tp: two already-rounded recalls divided gave
    19/20 as 0.9499999999999998, just short of a 0.95 target.

    fpr is the share of safe functions predicted vulnerable end to end:
    admitted, and called vulnerable.
    """
    fn = o.positives - o.tp
    recall = ratio(o.tp, o.positives)
    return {
        "admitted": o.admitted,
        "functions_saved": ratio(o.n - o.admitted, o.n),
        "requests_saved": ratio(o.requests - o.requests_admitted, o.requests),
        "cost_saved": ratio(o.confirmed_usd - o.confirmed_admitted, o.confirmed_usd),
        "confirmed_usd": o.confirmed_admitted,
        "unknown_usd": o.unknown_admitted,
        "gate_recall": ratio(o.admitted_positives, o.positives),
        "tp": o.tp,
        "fp": o.fp,
        "fn": fn,
        "tn": o.n - o.positives - o.fp,
        "precision": ratio(o.tp, o.tp + o.fp),
        "recall": recall,
        "fpr": ratio(o.fp, o.n - o.positives),
        "f1": ratio(2 * o.tp, 2 * o.tp + o.fp + fn),
        "recall_retained": None if recall is None else ratio(o.tp, g0_tp),
        "g0_tp": g0_tp,
    }


def detection_rates(label: Sequence[bool], vulnerable: Sequence[bool]) -> dict[str, float | None]:
    """The auditor alone: the share of vulnerable functions it calls vulnerable
    (TPR) and of safe ones it calls vulnerable (FPR). Neither depends on how
    many of each a sample holds, so a balanced sample measures both."""
    pairs = list(zip(label, vulnerable, strict=True))
    positives = sum(y for y, _ in pairs)
    tp = sum(y and v for y, v in pairs)
    fp = sum(v and not y for y, v in pairs)
    return {
        "positives": positives,
        "negatives": len(pairs) - positives,
        "tpr": ratio(tp, positives),
        "fpr": ratio(fp, len(pairs) - positives),
    }


def at_prevalence(tpr: float | None, fpr: float | None, prevalence: float) -> dict:
    """What TPR and FPR imply where a share `prevalence` of functions is
    vulnerable: how often the auditor says vulnerable, and how often it is right."""
    if tpr is None or fpr is None:
        return {"flag_rate": None, "precision": None}
    flagged = tpr * prevalence + fpr * (1 - prevalence)
    return {"flag_rate": flagged, "precision": ratio(tpr * prevalence, flagged)}


def expected_mix(groups: list[tuple[float, float, float, float]]) -> dict[str, float | None]:
    """Flag rate, precision, recall and F1 expected on a mix of groups, each
    (share of functions, prevalence, TPR, FPR): the auditor's rates per group,
    weighted by how much of the mix each group is."""
    tp = sum(w * p * tpr for w, p, tpr, _ in groups)
    fp = sum(w * (1 - p) * fpr for w, p, _, fpr in groups)
    fn = sum(w * p * (1 - tpr) for w, p, tpr, _ in groups)
    return {
        "flag_rate": tp + fp,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def expected_cost(groups: list[tuple[int, float, float, float]]) -> float:
    """What auditing a mix of groups would cost, each (functions, prevalence,
    mean cost of a vulnerable function, mean cost of a safe one): vulnerable
    functions draw longer answers, so the prevalence matters."""
    return sum(n * (p * vulnerable + (1 - p) * safe) for n, p, vulnerable, safe in groups)
