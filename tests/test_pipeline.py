import json
from pathlib import Path

import pytest

from agentic_filter import cli
from agentic_filter.config import ROOT, load_config
from agentic_filter.data import ingest_juliet, ingest_primevul
from agentic_filter.data import split as split_mod
from agentic_filter.data.records import Record, read_jsonl

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """Run `af data ingest` then `af data split` over the fixtures, off in tmp_path."""
    monkeypatch.setattr(ingest_juliet, "RAW", FIXTURES)
    monkeypatch.setattr(ingest_primevul, "RAW", FIXTURES)
    monkeypatch.setattr(cli, "FUNCTIONS_ALL_JSONL", tmp_path / "functions_all.jsonl")
    monkeypatch.setattr(cli, "FUNCTIONS_JSONL", tmp_path / "functions.jsonl")
    monkeypatch.setattr(cli, "SPLITS_JSON", tmp_path / "splits.json")
    monkeypatch.setattr(split_mod, "SPLITS_JSON", tmp_path / "splits.json")

    cfg = load_config(ROOT / "configs" / "default.yaml")
    args = None
    cli.cmd_data_ingest(cfg, args)
    cli.cmd_data_split(cfg, args)
    return tmp_path


def test_ingest_writes_both_sources(pipeline):
    records = list(read_jsonl(pipeline / "functions_all.jsonl"))
    assert {r.dataset for r in records} == {"juliet", "primevul"}
    assert all(r.fid and r.group and r.loc > 0 for r in records)


def test_split_drops_duplicates_from_the_corpus(pipeline):
    before = list(read_jsonl(pipeline / "functions_all.jsonl"))
    after = list(read_jsonl(pipeline / "functions.jsonl"))
    assert len(after) < len(before)
    assert len({r.fid for r in after}) == len(after)


def test_corpus_and_splits_agree(pipeline):
    records = list(read_jsonl(pipeline / "functions.jsonl"))
    payload = json.loads((pipeline / "splits.json").read_text())
    for name, fids in payload["assignments"].items():
        assert sorted(fids) == sorted(r.fid for r in records if r.split == name)
    assert sum(len(v) for v in payload["assignments"].values()) == len(records)


def test_every_split_is_populated(pipeline):
    payload = json.loads((pipeline / "splits.json").read_text())
    assert set(payload["assignments"]) == {"train", "val", "test"}
    assert all(v for v in payload["assignments"].values())


def test_pipeline_is_reproducible(pipeline, tmp_path_factory, monkeypatch):
    first = {r.fid: r.split for r in read_jsonl(pipeline / "functions.jsonl")}

    second_dir = tmp_path_factory.mktemp("rerun")
    monkeypatch.setattr(ingest_juliet, "RAW", FIXTURES)
    monkeypatch.setattr(ingest_primevul, "RAW", FIXTURES)
    monkeypatch.setattr(cli, "FUNCTIONS_ALL_JSONL", second_dir / "functions_all.jsonl")
    monkeypatch.setattr(cli, "FUNCTIONS_JSONL", second_dir / "functions.jsonl")
    monkeypatch.setattr(cli, "SPLITS_JSON", second_dir / "splits.json")
    monkeypatch.setattr(split_mod, "SPLITS_JSON", second_dir / "splits.json")
    cfg = load_config(ROOT / "configs" / "default.yaml")
    cli.cmd_data_ingest(cfg, None)
    cli.cmd_data_split(cfg, None)

    assert {r.fid: r.split for r in read_jsonl(second_dir / "functions.jsonl")} == first


def test_empty_split_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "FUNCTIONS_ALL_JSONL", tmp_path / "functions_all.jsonl")
    monkeypatch.setattr(cli, "FUNCTIONS_JSONL", tmp_path / "functions.jsonl")
    monkeypatch.setattr(split_mod, "SPLITS_JSON", tmp_path / "splits.json")
    monkeypatch.setattr(cli, "SPLITS_JSON", tmp_path / "splits.json")
    lonely = [Record(source="int f(void) { return 0; }", dataset="primevul", group="only")]
    cli.write_jsonl(tmp_path / "functions_all.jsonl", lonely)

    cfg = load_config(ROOT / "configs" / "default.yaml")
    with pytest.raises(ValueError, match="empty"):
        cli.cmd_data_split(cfg, None)
