import numpy as np
import pandas as pd
import pytest

from agentic_filter.auditor.cache import Ledger
from agentic_filter.auditor.prompt import SAFE, UNPARSEABLE, VULNERABLE
from agentic_filter.eval import bootstrap, simulate
from agentic_filter.eval.metrics import ratio
from agentic_filter.eval.simulate import REJECT_ALL, Split, at, choose, sweep


def split(labels, verdicts, requests=None, confirmed=None, dataset=None):
    n = len(labels)
    return Split(
        fids=np.array([f"f{i}" for i in range(n)]),
        label=np.array(labels, dtype=bool),
        verdict=np.array(verdicts, dtype=object),
        dataset=np.array(dataset or ["juliet"] * n),
        cwe=np.array(["CWE-121"] * n),
        requests=np.array(requests or [1.0] * n),
        confirmed_usd=np.array(confirmed or [0.0] * n),
        unknown_usd=np.zeros(n),
    )


RNG = np.random.default_rng(0)
LABELS = list(RNG.random(200) < 0.3)
VERDICTS = [
    VULNERABLE if (y and RNG.random() < 0.8) or RNG.random() < 0.1 else SAFE for y in LABELS
]
S = split(LABELS, VERDICTS)
V = S.vulnerable("safe")


def test_metrics_edges():
    """Threshold 0 sends everything and keeps G0's recall; above every score
    nothing is sent and nothing is found."""
    scores = RNG.random(len(S))
    df = sweep(S, scores, V)
    g0 = simulate.g0_tp(S, V) / S.label.sum()
    first, last = df.iloc[0], df.iloc[-1]
    assert (first.threshold, first.functions_saved, first.recall) == (0.0, 0.0, g0)
    assert first.recall_retained == 1.0
    assert (last.threshold, last.functions_saved, last.recall) == (REJECT_ALL, 1.0, 0.0)


@pytest.mark.parametrize("seed", range(5))
def test_recall_monotonicity(seed):
    scores = np.round(np.random.default_rng(seed).random(len(S)), 2)
    df = sweep(S, scores, V)
    assert (np.diff(df.recall) <= 1e-12).all()
    assert (np.diff(df.functions_saved) >= -1e-12).all()
    assert (np.diff(df.threshold) > 0).all()


def test_tied_functions_move_together():
    scores = np.array([0.2, 0.5, 0.5, 0.5, 0.9, 0.9])
    s = split([1, 0, 1, 0, 1, 0], [VULNERABLE] * 6)
    # Only whole tie groups: 0.9 twice, 0.5 three times, 0.2 once.
    assert set(sweep(s, scores, s.vulnerable("safe")).admitted) == {0, 2, 5, 6}


def test_a_score_of_one_is_rejected_only_above_one():
    s = split([1, 0], [VULNERABLE, VULNERABLE])
    df = sweep(s, np.array([1.0, 1.0]), s.vulnerable("safe")).set_index("threshold")
    assert df.loc[1.0].admitted == 2
    assert df.loc[REJECT_ALL].admitted == 0


def test_undefined_ratios_are_none_never_zero():
    s = split([1, 0, 1], [SAFE, SAFE, SAFE])
    row = at(s, np.array([0.1, 0.5, 0.9]), 0.0, s.vulnerable("safe"))
    assert row["recall"] == 0.0
    # G0 finds nothing, so recall retained is undefined; nothing was spent.
    assert row["recall_retained"] is None
    assert row["cost_saved"] is None
    assert row["precision"] is None
    assert ratio(1, 0) is None


def test_the_val_threshold_saves_most_while_meeting_the_target():
    s = split([1, 1, 0, 0, 0], [VULNERABLE] * 5)
    df = sweep(s, np.array([0.9, 0.6, 0.5, 0.3, 0.1]), s.vulnerable("safe"))
    assert choose(df, 1.0) == 0.6
    assert choose(df, 0.5) == 0.9


def test_when_only_admitting_everything_meets_the_target_nothing_is_saved():
    s = split([1, 1, 0], [VULNERABLE] * 3)
    df = sweep(s, np.array([0.1, 0.9, 0.9]), s.vulnerable("safe"))
    t = choose(df, 0.95)
    assert t == 0.0
    assert at(s, np.array([0.1, 0.9, 0.9]), t, s.vulnerable("safe"))["functions_saved"] == 0.0


def test_no_threshold_is_chosen_when_recall_retained_is_undefined():
    s = split([1, 0], [SAFE, SAFE])
    assert choose(sweep(s, np.array([0.3, 0.7]), s.vulnerable("safe")), 0.9) is None


def test_unparseable_counts_safe_or_vulnerable_by_policy():
    s = split([1, 1], [UNPARSEABLE, VULNERABLE])
    assert list(s.vulnerable("safe")) == [False, True]
    assert list(s.vulnerable("vulnerable")) == [True, True]


def test_requests_and_spend_follow_the_admitted_functions():
    s = split([1, 0, 0], [VULNERABLE] * 3, requests=[2, 1, 4], confirmed=[0.2, 0.1, 0.4])
    row = at(s, np.array([0.9, 0.5, 0.1]), 0.5, s.vulnerable("safe"))
    assert row["functions_saved"] == pytest.approx(1 / 3)
    assert row["requests_saved"] == pytest.approx(4 / 7)
    assert row["cost_saved"] == pytest.approx(0.4 / 0.7)


def test_ledger_totals_per_function_split_confirmed_from_unknown(tmp_path):
    ledger = Ledger(tmp_path)
    for attempt, (usd, outcome) in enumerate([(0.3, "transport: timeout"), (0.1, "ok")], 1):
        rid = ledger.reserve("a", attempt, 0.3, "d")
        ledger.settle(rid, usd, outcome, {"text": "x"} if outcome == "ok" else None)
    rid = ledger.reserve("a", 2, 0.3, "d")
    ledger.settle(rid, 0.05, "ok", {"text": "VERDICT: SAFE"})
    ledger.settle(ledger.reserve("b", 1, 0.3, "d"), 0.0, "refused: 400")
    ledger.reserve("c", 1, 0.3, "d")
    got = Ledger(tmp_path).by_fid()
    assert got["a"] == {"requests": 3, "confirmed_usd": pytest.approx(0.15), "unknown_usd": 0.3}
    assert got["b"] == {"requests": 1, "confirmed_usd": 0.0, "unknown_usd": 0.0}
    assert got["c"] == {"requests": 1, "confirmed_usd": 0.0, "unknown_usd": 0.3}


def test_bootstrap_is_seeded_and_counts_undefined_resamples():
    scores = RNG.random(len(S))
    idx = bootstrap.resamples(len(S), 200, seed=7)
    a = bootstrap.intervals(S, scores >= 0.5, V, idx)
    b = bootstrap.intervals(S, scores >= 0.5, V, bootstrap.resamples(len(S), 200, seed=7))
    assert a == b
    lone = split([1] + [0] * 49, [VULNERABLE] * 50)
    ci = bootstrap.intervals(
        lone, np.ones(50, dtype=bool), lone.vulnerable("safe"), bootstrap.resamples(50, 200, 1)
    )
    assert ci["recall"]["undefined"] > 0


def test_intervals_bracket_the_point_estimate():
    scores = RNG.random(len(S))
    point = at(S, scores, 0.5, V)
    ci = bootstrap.intervals(S, scores >= 0.5, V, bootstrap.resamples(len(S), 500, seed=3))
    for key in ("recall", "precision", "functions_saved"):
        assert ci[key]["lo"] <= point[key] <= ci[key]["hi"]


def test_the_sweep_table_holds_every_metric():
    df = sweep(S, RNG.random(len(S)), V)
    assert isinstance(df, pd.DataFrame)
    for col in (
        "threshold",
        "functions_saved",
        "requests_saved",
        "recall_retained",
        "f1",
        "tp",
        "tn",
    ):
        assert col in df.columns


@pytest.mark.parametrize(
    ("kept", "found", "positives", "target"),
    [(19, 20, 26, 0.95), (9, 10, 12, 0.90), (18, 20, 24, 0.90)],
)
def test_a_threshold_meeting_the_target_exactly_is_eligible(kept, found, positives, target):
    """G0 finds `found` of `positives`; the gate keeps `kept` of those, exactly
    the target. Dividing the two rounded recalls gave, e.g., 0.9499999999999998."""
    missed, negatives = positives - found, 7 * positives
    labels = [1] * positives + [0] * negatives
    verdicts = [VULNERABLE] * found + [SAFE] * missed + [SAFE] * negatives
    # Kept finds and most negatives on either side of 0.5: saving is possible.
    scores = (
        [0.9] * kept
        + [0.1] * (found - kept)
        + [0.9] * missed
        + [0.9] * positives
        + [0.1] * (negatives - positives)
    )
    s = split(labels, verdicts)
    t = choose(sweep(s, np.array(scores), s.vulnerable("safe")), target)
    assert t == 0.9
    row = at(s, np.array(scores), t, s.vulnerable("safe"))
    assert row["recall_retained"] == kept / found
    assert row["functions_saved"] > 0


def test_gate_only_rows_set_the_gate_alone_beside_the_gate_with_the_auditor():
    from agentic_filter.eval import report

    s = split([1, 1, 0, 0], [VULNERABLE, SAFE, VULNERABLE, SAFE])
    scores = np.array([0.9, 0.9, 0.9, 0.1])
    everyone = np.ones(4, dtype=bool)
    point = {
        "gate": "g1",
        "policy": "safe",
        "target": 0.95,
        "threshold": 0.5,
        "test": at(s, scores, 0.5, s.vulnerable("safe")),
        "test_gate_only": at(s, scores, 0.5, everyone),
    }
    (row,) = report._gate_only_rows([point], 0.95)
    # Alone: admits 3, two vulnerable. With the auditor: one found, one false alarm.
    assert row["gate_only_precision"] == "0.667" and row["gate_only_recall"] == "1.000"
    assert row["with_auditor_precision"] == "0.500" and row["with_auditor_recall"] == "0.500"


def _figure(tmp_path, g0_recall_retained):
    """The test figure of a run whose G0 has this recall retained."""
    from agentic_filter.eval import report

    rows = [
        {"gate": "g0", "threshold": 0.0, "functions_saved": 0.0},
        {"gate": "g0", "threshold": 1.0, "functions_saved": 0.0},
        {"gate": "g1", "threshold": 0.0, "functions_saved": 0.0},
        {"gate": "g1", "threshold": 0.5, "functions_saved": 0.4},
    ]
    sweeps = pd.DataFrame(rows).assign(
        split="test", policy="safe", recall_retained=g0_recall_retained
    )
    out = tmp_path / "eval"
    out.mkdir(parents=True)
    sweeps.to_parquet(out / "sweeps.parquet", index=False)
    (out / "points.json").write_text("[]")
    ax = report._pareto(tmp_path, "run", False).axes[0]
    marked = [
        (line.get_xdata()[0], line.get_ydata()[0]) for line in ax.lines if line.get_marker() == "D"
    ]
    return marked, " ".join(t.get_text() for t in ax.texts)


def test_the_figure_marks_g0_only_where_recall_retained_is_defined(tmp_path):
    marked, note = _figure(tmp_path / "found", 1.0)
    assert marked == [(0.0, 1.0)] and "undefined" not in note
    # The auditor found no vulnerable function: N/A in the tables, and no
    # point at (0, 1) in the figure either.
    marked, note = _figure(tmp_path / "none", float("nan"))
    assert marked == [] and "recall retained is undefined" in note
