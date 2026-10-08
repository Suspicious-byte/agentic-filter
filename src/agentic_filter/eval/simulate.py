"""Gate x threshold -> pipeline predictions on the cached verdicts (BUILD_SPEC §9.1).

A function is admitted when its score is at least the threshold, so tied
functions are admitted or rejected together. An admitted function is predicted
vulnerable when the auditor said so; a rejected one is predicted safe, which is
the cost of the gate. An unparseable verdict counts as safe (policy "safe"), or
as vulnerable in the sensitivity check. A function without a verdict is an
error, never a safe prediction.

Operating points are chosen on val and held fixed on test: for each recall-
retained target, the threshold that saves the most functions on val while
keeping val's recall retained at or above the target. Test is only measured.

One analysis was added after the first results were seen, and is written and
reported apart from the planned ones: each dataset on its own, with thresholds
chosen on its own val functions (`own_thresholds`).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentic_filter.auditor import prompt
from agentic_filter.auditor.cache import Cache, Ledger, namespace
from agentic_filter.auditor.prompt import UNPARSEABLE, VULNERABLE
from agentic_filter.auditor.run_audit import render, settings
from agentic_filter.config import Config
from agentic_filter.data.records import Record
from agentic_filter.eval.bootstrap import intervals, resamples
from agentic_filter.eval.metrics import Outcome, metrics, ratio

log = logging.getLogger(__name__)

# Above every score in [0, 1]: `score >= threshold` then admits nothing, which
# threshold 1 does not guarantee when a score is exactly 1.
REJECT_ALL = math.inf
POLICIES = ("safe", "vulnerable")


@dataclass(frozen=True)
class Split:
    """One split's evaluated functions, in one fixed order."""

    fids: np.ndarray
    label: np.ndarray
    verdict: np.ndarray
    dataset: np.ndarray
    cwe: np.ndarray
    requests: np.ndarray
    confirmed_usd: np.ndarray
    unknown_usd: np.ndarray

    def __len__(self) -> int:
        return len(self.fids)

    def subset(self, mask: np.ndarray) -> Split:
        return Split(*(getattr(self, f)[mask] for f in self.__dataclass_fields__))

    def vulnerable(self, policy: str) -> np.ndarray:
        v = self.verdict == VULNERABLE
        return v | (self.verdict == UNPARSEABLE) if policy == "vulnerable" else v


def outcome(s: Split, admitted: np.ndarray, vuln: np.ndarray) -> Outcome:
    said = admitted & vuln
    return Outcome(
        n=len(s),
        positives=int(s.label.sum()),
        admitted=int(admitted.sum()),
        admitted_positives=int((admitted & s.label).sum()),
        tp=int((said & s.label).sum()),
        fp=int((said & ~s.label).sum()),
        requests=float(s.requests.sum()),
        requests_admitted=float(s.requests[admitted].sum()),
        confirmed_usd=float(s.confirmed_usd.sum()),
        confirmed_admitted=float(s.confirmed_usd[admitted].sum()),
        unknown_usd=float(s.unknown_usd.sum()),
        unknown_admitted=float(s.unknown_usd[admitted].sum()),
    )


def g0_tp(s: Split, vuln: np.ndarray) -> int:
    """Vulnerable functions the auditor finds with every function admitted."""
    return int((s.label & vuln).sum())


def at(s: Split, scores: np.ndarray, threshold: float, vuln: np.ndarray) -> dict:
    return {
        "threshold": threshold,
        **metrics(outcome(s, scores >= threshold, vuln), g0_tp(s, vuln)),
    }


def sweep(s: Split, scores: np.ndarray, vuln: np.ndarray) -> pd.DataFrame:
    """Every achievable operating point: each distinct score, 0, 1, and REJECT_ALL."""
    thresholds = np.unique(np.concatenate([scores, [0.0, 1.0, REJECT_ALL]]))
    order = np.argsort(-scores, kind="stable")
    ascending = np.sort(scores)

    def cum(values: np.ndarray) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(values[order])])

    pos, tp = cum(s.label), cum(s.label & vuln)
    fp = cum(~s.label & vuln)
    req, conf, unk = cum(s.requests), cum(s.confirmed_usd), cum(s.unknown_usd)
    n, g0 = len(s), g0_tp(s, vuln)
    rows = []
    for t in thresholds:
        # The k highest scores are exactly those at or above t, ties included.
        k = n - int(np.searchsorted(ascending, t, side="left"))
        o = Outcome(
            n=n,
            positives=int(pos[-1]),
            admitted=k,
            admitted_positives=int(pos[k]),
            tp=int(tp[k]),
            fp=int(fp[k]),
            requests=float(req[-1]),
            requests_admitted=float(req[k]),
            confirmed_usd=float(conf[-1]),
            confirmed_admitted=float(conf[k]),
            unknown_usd=float(unk[-1]),
            unknown_admitted=float(unk[k]),
        )
        rows.append({"threshold": float(t), **metrics(o, g0)})
    return pd.DataFrame(rows)


def choose(val: pd.DataFrame, target: float) -> float | None:
    """The val threshold saving the most functions with recall retained at or
    above `target`; of equal savings, the most permissive one. None when val's
    recall retained is undefined (the auditor found no vulnerable function)."""
    # In integers: tp / g0_tp >= target, the target taken as the exact decimal
    # it is written as, so a point meeting it exactly is never lost to rounding.
    goal = Fraction(str(target))
    defined = val.recall_retained.notna()
    ok = val[defined & (val.tp * goal.denominator >= goal.numerator * val.g0_tp)]
    if ok.empty:
        return None
    best = ok[ok.functions_saved == ok.functions_saved.max()]
    return float(best.threshold.min())


EVAL_DIR = "eval"
OWN_THRESHOLDS = "posthoc_own_thresholds.json"


def load(cfg: Config, records: list[Record], splits: list[str]) -> dict[str, Split]:
    """Every function of `splits` with its verdict and its ledger totals.

    Verdicts are read for the request each function would be sent now, so a
    verdict made from another request is refused, as in the audit itself.
    """
    a = cfg.auditor
    ns = namespace(a.provider, a.model, a.prompt_version)
    cache, st, spend = Cache(ns), settings(a), Ledger(ns).by_fid()
    out, missing = {}, []
    for split in splits:
        rs = [r for r in records if r.split == split]
        verdict = []
        for r in rs:
            rec = cache.get(r.fid, prompt.digest(render(r, a.prompt_version), st))
            if rec is None:
                missing.append(r.fid)
            verdict.append(None if rec is None else rec["verdict"])
        zero = {"requests": 0, "confirmed_usd": 0.0, "unknown_usd": 0.0}
        out[split] = Split(
            fids=np.array([r.fid for r in rs]),
            label=np.array([bool(r.label) for r in rs]),
            verdict=np.array(verdict, dtype=object),
            dataset=np.array([r.dataset for r in rs]),
            cwe=np.array([r.cwe or "none" for r in rs]),
            requests=np.array([spend.get(r.fid, zero)["requests"] for r in rs], dtype=float),
            confirmed_usd=np.array([spend.get(r.fid, zero)["confirmed_usd"] for r in rs]),
            unknown_usd=np.array([spend.get(r.fid, zero)["unknown_usd"] for r in rs]),
        )
    if missing:
        raise ValueError(
            f"{len(missing)} evaluated functions have no verdict (first {missing[0]}) in {ns}; "
            "a missing verdict is never counted safe: audit them first"
        )
    return out


def _scores(run_dir: Path) -> dict[str, dict[str, float]]:
    out = {}
    for p in sorted((run_dir / "gate_scores").glob("*.parquet")):
        df = pd.read_parquet(p)
        out[p.stem] = dict(zip(df.fid, df.score, strict=True))
    return out


def _aligned(s: Split, scores: dict[str, float], gate: str) -> np.ndarray:
    lost = [f for f in s.fids if f not in scores]
    if lost:
        raise ValueError(f"{gate}: {len(lost)} cohort functions have no score, first {lost[0]}")
    return np.array([scores[f] for f in s.fids], dtype=float)


def _in(s: Split, fids: set[str]) -> Split:
    return s.subset(np.array([f in fids for f in s.fids], dtype=bool))


def _groups(s: Split, min_positives: int) -> dict[str, np.ndarray]:
    groups = {f"dataset={d}": s.dataset == d for d in sorted(set(s.dataset))}
    counts = pd.Series(s.cwe[s.label]).value_counts()
    big = sorted(c for c, k in counts.items() if k >= min_positives)
    for c in big:
        groups[f"cwe={c}"] = s.cwe == c
    groups["cwe=other"] = ~np.isin(s.cwe, big)
    return groups


def own_thresholds(
    val: Split,
    test: Split,
    scores: dict[tuple[str, str], np.ndarray],
    gates: list[str],
    targets: list[float],
    bootstrap_n: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Each dataset on its own: a gate's threshold chosen on that dataset's
    val functions alone, against the auditor alone on them, and applied
    unchanged to its test functions.

    Not one of the planned comparisons. The planned operating points are
    chosen on all of val, where one dataset can carry the recall retained
    while the other loses it; this asks what a gate does when it is tuned for
    one dataset. It was added after the first results were seen.
    """
    out = []
    for ds in sorted(set(test.dataset)):
        in_val, in_test = val.dataset == ds, test.dataset == ds
        v, s = val.subset(in_val), test.subset(in_test)
        idx = resamples(len(s), bootstrap_n, seed)
        for target in targets:
            for g in gates:
                sv, st = scores[(g, "val")][in_val], scores[(g, "test")][in_test]
                t = choose(sweep(v, sv, v.vulnerable("safe")), target)
                point: dict[str, Any] = {
                    "gate": g,
                    "policy": "safe",
                    "dataset": ds,
                    "target": target,
                    "threshold": t,
                }
                if t is not None:
                    vuln = s.vulnerable("safe")
                    point["val"] = at(v, sv, t, v.vulnerable("safe"))
                    point["test"] = at(s, st, t, vuln)
                    point["ci"] = intervals(s, st >= t, vuln, idx)
                    point["test_gate_only"] = at(s, st, t, np.ones(len(s), dtype=bool))
                out.append(point)
    return out


def evaluate(cfg: Config, run_dir: Path, records: list[Record]) -> dict[str, Any]:
    """Sweeps, val-chosen operating points measured on test with bootstrap
    intervals, breakdowns, and the functions no graph gate can score."""
    cohort = json.loads((run_dir / "cohort.json").read_text())
    splits = ["val", "test"]
    everything = load(cfg, records, splits)
    main = {sp: _in(everything[sp], set(cohort["members"][sp])) for sp in splits}
    outside = {
        sp: _in(everything[sp], set(everything[sp].fids) - set(cohort["members"][sp]))
        for sp in splits
    }
    scores = _scores(run_dir)
    gates = sorted(scores)
    aligned = {(g, sp): _aligned(main[sp], scores[g], g) for g in gates for sp in splits}

    sweeps = []
    for g in gates:
        for sp in splits:
            for policy in POLICIES:
                df = sweep(main[sp], aligned[(g, sp)], main[sp].vulnerable(policy))
                sweeps.append(df.assign(gate=g, split=sp, policy=policy))
    table = pd.concat(sweeps, ignore_index=True)

    test = main["test"]
    idx = resamples(len(test), cfg.eval.bootstrap_n, cfg.seed)
    points, breakdown = [], []
    for policy in POLICIES:
        for target in cfg.eval.recall_retained_targets:
            for g in gates:
                val_rows = table[
                    (table.gate == g) & (table.split == "val") & (table.policy == policy)
                ]
                t = choose(val_rows, target)
                point: dict[str, Any] = {
                    "gate": g,
                    "policy": policy,
                    "target": target,
                    "threshold": t,
                }
                if t is not None:
                    vuln = test.vulnerable(policy)
                    point["val"] = at(
                        main["val"], aligned[(g, "val")], t, main["val"].vulnerable(policy)
                    )
                    point["test"] = at(test, aligned[(g, "test")], t, vuln)
                    if policy == "safe":
                        point["ci"] = intervals(test, aligned[(g, "test")] >= t, vuln, idx)
                        # The gate alone, its admitted functions taken as its
                        # predictions: what the auditor adds is the difference.
                        everyone = np.ones(len(test), dtype=bool)
                        point["test_gate_only"] = at(test, aligned[(g, "test")], t, everyone)
                        point["by_dataset"] = {}
                        for ds in sorted(set(test.dataset)):
                            mask = test.dataset == ds
                            sub, sc = test.subset(mask), aligned[(g, "test")][mask]
                            point["by_dataset"][ds] = {
                                "test": at(sub, sc, t, sub.vulnerable(policy)),
                                "ci": intervals(
                                    sub,
                                    sc >= t,
                                    sub.vulnerable(policy),
                                    resamples(len(sub), cfg.eval.bootstrap_n, cfg.seed),
                                ),
                                "gate_only": at(sub, sc, t, np.ones(len(sub), dtype=bool)),
                            }
                        for name, mask in _groups(test, cfg.eval.cwe_min_positives).items():
                            sub = test.subset(mask)
                            breakdown.append(
                                {
                                    "gate": g,
                                    "target": target,
                                    "group": name,
                                    "n": len(sub),
                                    "positives": int(sub.label.sum()),
                                    **at(
                                        sub, aligned[(g, "test")][mask], t, sub.vulnerable(policy)
                                    ),
                                }
                            )
                points.append(point)

    # Functions with no graph: only G0 and G1 can score them. G1 keeps the
    # threshold it was given on the cohort.
    no_graph = []
    for sp in splits:
        o = outside[sp]
        if not len(o):
            continue
        for target in cfg.eval.recall_retained_targets:
            for g in (g for g in ("g0", "g1") if g in gates):
                t = next(
                    p["threshold"]
                    for p in points
                    if p["gate"] == g and p["policy"] == "safe" and p["target"] == target
                )
                if t is None:
                    continue
                s_o = _aligned(o, scores[g], g)
                no_graph.append(
                    {
                        "split": sp,
                        "gate": g,
                        "target": target,
                        "n": len(o),
                        "positives": int(o.label.sum()),
                        **at(o, s_o, t, o.vulnerable("safe")),
                    }
                )

    own = own_thresholds(
        main["val"],
        test,
        aligned,
        gates,
        cfg.eval.recall_retained_targets,
        cfg.eval.bootstrap_n,
        cfg.seed,
    )

    out = run_dir / EVAL_DIR
    out.mkdir(exist_ok=True)
    table.to_parquet(out / "sweeps.parquet", index=False)
    (out / "points.json").write_text(json.dumps(points, indent=1))
    (out / OWN_THRESHOLDS).write_text(json.dumps(own, indent=1))
    pd.DataFrame(breakdown).to_csv(out / "breakdown.csv", index=False)
    pd.DataFrame(no_graph).to_csv(out / "no_graph.csv", index=False)
    verdicts = pd.Series(np.concatenate([everything[sp].verdict for sp in splits])).value_counts()
    return {
        "gates": gates,
        "cohort": {sp: len(main[sp]) for sp in splits},
        "no_graph": {sp: len(outside[sp]) for sp in splits},
        "verdicts": {str(k): int(v) for k, v in verdicts.items()},
        "unparseable_rate": ratio(int(verdicts.get(UNPARSEABLE, 0)), int(verdicts.sum())),
        "bootstrap": {"n": cfg.eval.bootstrap_n, "seed": cfg.seed},
        "outputs": [str(p.relative_to(run_dir)) for p in sorted(out.iterdir())],
    }
