import json
import shutil

import pytest

from agentic_filter.config import load_config
from agentic_filter.data.records import Record
from agentic_filter.graphs import joern_export as je

DEFAULT_CONFIG = "configs/default.yaml"


@pytest.fixture
def paths(tmp_path, monkeypatch):
    for name, sub in (
        ("SRC_DIR", "work/src"),
        ("SCRATCH_DIR", "work/joern"),
        ("DOT_DIR", "graphs/dot"),
        ("NODES_DIR", "graphs/nodes"),
    ):
        monkeypatch.setattr(je, name, tmp_path / sub)
    monkeypatch.setattr(je, "STATUS_JSONL", tmp_path / "graphs/export_status.jsonl")
    return tmp_path


def test_shards_partition_without_loss():
    fids = [f"f{i:03d}" for i in range(1050)]
    got = list(je.shards(fids, 500))
    assert [len(s) for s in got] == [500, 500, 50]
    assert [f for s in got for f in s] == fids


def test_status_roundtrip(paths):
    assert je.read_status() == {}
    je.append_status({"a": (je.OK, "c"), "b": (je.PARSE_ERROR, "c")})
    je.append_status({"c": (je.TIMEOUT, "c")})
    assert je.read_status() == {"a": je.OK, "b": je.PARSE_ERROR, "c": je.TIMEOUT}


def test_status_records_the_language(paths):
    je.append_status({"a": (je.OK, "c++")})
    row = json.loads(je.STATUS_JSONL.read_text().strip())
    assert row == {"fid": "a", "status": je.OK, "lang": "c++"}


def test_status_reread_keeps_last_attempt(paths):
    je.append_status({"a": (je.TIMEOUT, "c")})
    je.append_status({"a": (je.OK, "c")})
    assert je.read_status()["a"] == je.OK


def test_classify_reads_the_dot(paths):
    je.DOT_DIR.mkdir(parents=True)
    (je.DOT_DIR / "withedges.dot").write_text('digraph "f" {\n"1" -> "2"\n}')
    (je.DOT_DIR / "noedges.dot").write_text('digraph "f" {\n"1" [label = <M>]\n}')
    assert je._classify("withedges") == je.OK
    assert je._classify("noedges") == je.EMPTY_GRAPH
    assert je._classify("absent") == je.PARSE_ERROR


def test_resolve_joern_prefers_config(tmp_path):
    cfg = load_config(DEFAULT_CONFIG)
    fake = tmp_path / "joern"
    fake.write_text("#!/bin/sh\n")
    cfg.graphs.joern_bin = fake
    assert je.resolve_joern(cfg) == fake


def test_resolve_joern_rejects_a_bad_config_path(tmp_path):
    cfg = load_config(DEFAULT_CONFIG)
    cfg.graphs.joern_bin = tmp_path / "nope"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        je.resolve_joern(cfg)


def test_export_skips_recorded_fids(paths, monkeypatch):
    cfg = load_config(DEFAULT_CONFIG)
    monkeypatch.setattr(je, "resolve_joern", lambda _cfg: paths / "joern")
    records = [Record(source=f"int f{i}(void) {{ return {i}; }}", dataset="t") for i in range(3)]
    je.append_status({records[0].fid: (je.OK, "c")})

    seen = []

    def fake_shard(joern, fids, sources, cfg, tag):
        seen.append(list(fids))
        return dict.fromkeys(fids, (je.OK, "c"))

    monkeypatch.setattr(je, "_export_shard", fake_shard)
    totals = je.export(cfg, records)
    assert seen == [[records[1].fid, records[2].fid]]
    assert totals[je.OK] == 3


def test_timeout_bisects_down_to_the_offender(paths, monkeypatch):
    cfg = load_config(DEFAULT_CONFIG)
    records = [Record(source=f"int f{i}(void) {{ return {i}; }}", dataset="t") for i in range(4)]
    sources = {r.fid: r.source for r in records}
    fids = [r.fid for r in records]
    slow = fids[2]

    def fake_run(joern, src, scratch, timeout_s):
        present = sorted(p.stem for p in src.glob("*.c"))
        if slow in present:
            return False
        je.DOT_DIR.mkdir(parents=True, exist_ok=True)
        for fid in present:
            (je.DOT_DIR / f"{fid}.dot").write_text('digraph "f" {\n"1" -> "2"\n}')
        return True

    monkeypatch.setattr(je, "_run_joern", fake_run)
    got = je._export_shard(paths / "joern", fids, sources, cfg, "s0")
    assert got[slow] == (je.TIMEOUT, "c")
    assert all(got[f] == (je.OK, "c") for f in fids if f != slow)


def test_sources_are_written_verbatim(paths):
    src = paths / "shard"
    body = 'int f(void) { char *s = "}"; return 0; }'
    je._write_sources(["abc"], {"abc": body}, src)
    assert (src / "abc.c").read_text() == body
    je._write_sources(["abc"], {"abc": body}, src, ".cpp")
    assert (src / "abc.cpp").read_text() == body


def test_cpp_retry_recovers_an_out_of_class_definition(paths, monkeypatch):
    cfg = load_config(DEFAULT_CONFIG)
    sources = {"plain": "int f(void) { return 1; }", "scoped": "void W::draw() { g(); }"}
    fids = ["plain", "scoped"]

    def fake_run(joern, src, scratch, timeout_s):
        je.DOT_DIR.mkdir(parents=True, exist_ok=True)
        for path in src.glob("*"):
            # Stands in for c2cpg: a scoped definition yields a method only when
            # the file is handed over as C++.
            if path.stem == "scoped" and path.suffix != ".cpp":
                continue
            (je.DOT_DIR / f"{path.stem}.dot").write_text('digraph "f" {\n"1" -> "2"\n}')
        return True

    monkeypatch.setattr(je, "_run_joern", fake_run)
    got = je._export_shard(paths / "joern", fids, sources, cfg, "s0")
    assert got["plain"] == (je.OK, "c")
    assert got["scoped"] == (je.OK, "c++")


def test_cpp_retry_leaves_a_genuine_failure_alone(paths, monkeypatch):
    cfg = load_config(DEFAULT_CONFIG)
    monkeypatch.setattr(je, "_run_joern", lambda *a, **k: True)
    got = je._export_shard(paths / "joern", ["nope"], {"nope": "not c at all"}, cfg, "s0")
    assert got["nope"] == (je.PARSE_ERROR, "c")


@pytest.mark.skipif(shutil.which("joern") is None, reason="joern not on PATH")
def test_end_to_end_against_joern(paths, tmp_path):
    cfg = load_config(DEFAULT_CONFIG)
    records = [
        Record(
            source=(
                "#include <string.h>\nvoid bad(char *in) {\n  char buf[10];\n"
                "  strcpy(buf, in);\n}\n"
            ),
            dataset="t",
        )
    ]
    totals = je.export(cfg, records)
    assert totals[je.OK] == 1

    fid = records[0].fid
    dot = (je.DOT_DIR / f"{fid}.dot").read_text()
    sidecar = json.loads((je.NODES_DIR / f"{fid}.json").read_text())
    assert "->" in dot
    assert sidecar["name"] == "bad"
    # The dot labels a call by callee, not node type; the sidecar is what carries
    # the type, and only shared ids let M3 join them.
    ids = {n["id"] for n in sidecar["nodes"]}
    assert any(f'"{i}"' in dot for i in ids)
    assert {"CALL", "IDENTIFIER"} <= {n["label"] for n in sidecar["nodes"]}
