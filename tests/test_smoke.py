from agentic_filter.data.records import Record
from agentic_filter.smoke import sample


def test_the_smoke_sample_covers_every_cell_and_keeps_splits():
    recs = [
        Record(
            source=f"int f{i}(void) {{ return {i}; }}",
            label=int(i % 10 == 0),
            dataset="juliet" if i % 3 else "primevul",
            split=["train", "val", "test"][i % 3],
        )
        for i in range(600)
    ]
    picked = sample(recs, 40, seed=42)
    assert len(picked) == 40
    cells = {(r.split, r.dataset, r.label) for r in recs}
    assert {(r.split, r.dataset, r.label) for r in picked} == cells
    assert [r.fid for r in picked] == [r.fid for r in sample(recs, 40, seed=42)]
    split = {r.fid: r.split for r in recs}
    assert all(split[r.fid] == r.split for r in picked)
