import json
import random

import pytest

from agentic_filter.data import split as split_mod
from agentic_filter.data.records import Record
from agentic_filter.data.split import apply_caps, assign, subsample, summarise, write_splits

FRACS = {"train": 0.7, "val": 0.15, "test": 0.15}


def corpus(n_projects=60, seed=0):
    rng = random.Random(seed)
    out = []
    for p in range(n_projects):
        proj = f"proj{p:02d}"
        for i in range(5 + p % 20):
            out.append(
                Record(
                    source=f"int f{p}_{i}(void) {{ return {p} * {i}; }}",
                    label=int(rng.random() < 0.2),
                    dataset="primevul",
                    project=proj,
                    group=proj,
                )
            )
    return out


@pytest.fixture
def assigned():
    records = corpus()
    assign(records, FRACS, "project", seed=42)
    return records


def test_no_leakage(assigned):
    by_split = {s: {r.fid for r in assigned if r.split == s} for s in FRACS}
    assert by_split["train"] & by_split["val"] == set()
    assert by_split["train"] & by_split["test"] == set()
    assert by_split["val"] & by_split["test"] == set()

    for group in {r.group for r in assigned}:
        assert len({r.split for r in assigned if r.group == group}) == 1


def test_every_record_is_assigned(assigned):
    assert all(r.split in FRACS for r in assigned)


def test_fractions_are_close_to_target(assigned):
    n = len(assigned)
    for name, want in FRACS.items():
        got = sum(r.split == name for r in assigned) / n
        assert abs(got - want) < 0.05, f"{name} got {got:.3f}, want {want}"


def test_stratified_on_label(assigned):
    overall = sum(r.label for r in assigned) / len(assigned)
    for name in FRACS:
        rs = [r for r in assigned if r.split == name]
        assert abs(sum(r.label for r in rs) / len(rs) - overall) < 0.05


def test_assignment_is_seed_deterministic():
    a, b = corpus(), corpus()
    assign(a, FRACS, "project", seed=42)
    assign(b, FRACS, "project", seed=42)
    assert [r.split for r in a] == [r.split for r in b]

    c = corpus()
    assign(c, FRACS, "project", seed=7)
    assert [r.split for r in a] != [r.split for r in c]


def test_group_by_none_ignores_projects():
    records = corpus(n_projects=10)
    assign(records, FRACS, "none", seed=42)
    splits_per_group = [
        len({r.split for r in records if r.group == g}) for g in {r.group for r in records}
    ]
    assert max(splits_per_group) > 1


def test_subsample_preserves_prevalence():
    records = corpus()
    before = sum(r.label for r in records) / len(records)
    taken = subsample(records, 200, random.Random(1))
    assert len(taken) == 200
    assert abs(sum(r.label for r in taken) / 200 - before) < 0.02


def test_subsample_is_a_noop_below_target():
    records = corpus(n_projects=2)
    assert subsample(records, 10_000, random.Random(1)) is records


def test_caps_apply_per_source():
    records = corpus(n_projects=10)
    for i, r in enumerate(records):
        r.dataset = "juliet" if i % 2 else "primevul"
    kept, dropped = apply_caps(records, {"primevul": 20, "juliet": None}, random.Random(1))
    assert sum(r.dataset == "primevul" for r in kept) == 20
    assert sum(r.dataset == "juliet" for r in kept) == sum(r.dataset == "juliet" for r in records)
    assert dropped["primevul_over_cap"] > 0


def test_write_splits_records_the_assignment(assigned, tmp_path, monkeypatch):
    monkeypatch.setattr(split_mod, "SPLITS_JSON", tmp_path / "splits.json")
    summary = write_splits(assigned, FRACS, "project", seed=42)
    payload = json.loads((tmp_path / "splits.json").read_text())

    assert payload["seed"] == 42
    assert payload["group_by"] == "project"
    assert set(payload["assignments"]) == set(FRACS)
    for name in FRACS:
        assert len(payload["assignments"][name]) == summary[name]["n"]


def test_summary_reports_class_balance_per_dataset(assigned):
    for i, r in enumerate(assigned):
        r.dataset = "juliet" if i % 3 else "primevul"
    summary = summarise(assigned)
    for s in summary.values():
        assert set(s["by_dataset"]) == {"juliet", "primevul"}
        assert 0.0 <= s["pos_rate"] <= 1.0
        assert sum(d["n"] for d in s["by_dataset"].values()) == s["n"]
