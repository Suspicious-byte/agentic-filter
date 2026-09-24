import json
import random

import pytest
import torch

from agentic_filter.config import ROOT
from agentic_filter.data.records import Record
from agentic_filter.graphs import dot_to_pyg as dp
from agentic_filter.graphs import joern_export as je
from agentic_filter.graphs.features import load_vocab

NODE_LABELS = ROOT / "configs" / "node_labels.yaml"
RISKY = ROOT / "configs" / "risky_tokens.yaml"
VOCAB = load_vocab(NODE_LABELS, RISKY)

DOT = """digraph "f" {
node [shape="rect"];
"10" [label = <METHOD, 1<BR/>f> ]
"11" [label = <strcpy, 2<BR/>strcpy(a, b)> ]
"12" [label = <RETURN, 3<BR/>return> ]
  "10" -> "11"  [ label = "DDG: a"]
  "10" -> "11"  [ label = "DDG: b"]
  "11" -> "12"  [ label = "CDG: "]
  "12" -> "12"  [ label = "CDG: "]
}
"""


def node(nid, label, parent, name=""):
    return {
        "id": nid,
        "label": label,
        "line": 1,
        "name": name,
        "code": "",
        "parent": parent,
        "ctype": "",
        "order": 0,
        "argIndex": -1,
    }


SIDECAR = {
    "name": "f",
    "nodes": [
        node("10", "METHOD", "0", "f"),
        node("11", "CALL", "10", "strcpy"),
        node("12", "RETURN", "10"),
    ],
}


@pytest.fixture
def exported(tmp_path, monkeypatch):
    """A fake export: dot, sidecar and status for each record handed to add()."""
    monkeypatch.setattr(je, "DOT_DIR", tmp_path / "dot")
    monkeypatch.setattr(je, "NODES_DIR", tmp_path / "nodes")
    monkeypatch.setattr(je, "STATUS_JSONL", tmp_path / "export_status.jsonl")
    monkeypatch.setattr(dp, "PT_DIR", tmp_path / "pt")
    je.DOT_DIR.mkdir()
    je.NODES_DIR.mkdir()

    def add(rec, status=je.OK):
        (je.DOT_DIR / f"{rec.fid}.dot").write_text(DOT)
        (je.NODES_DIR / f"{rec.fid}.json").write_text(json.dumps(SIDECAR))
        je.append_status({rec.fid: (status, "c", 1.0)})
        return rec

    return add


def rec(i, label=0):
    return Record(source=f"int f{i}(void) {{ return {i}; }}", label=label, dataset="t")


def test_parse_collects_nodes_in_file_order():
    ids, _ = dp.parse_dot(DOT)
    assert ids == ["10", "11", "12"]


def test_duplicate_edges_are_collapsed():
    _, edges = dp.parse_dot(DOT)
    # The two DDG edges 10->11 differ only in which variable they carry.
    assert edges.count(("10", "11", dp.DDG)) == 1


def test_self_loops_are_dropped():
    _, edges = dp.parse_dot(DOT)
    assert all(src != dst for src, dst, _ in edges)


def test_reverse_edges_get_a_distinct_type(exported):
    r = exported(rec(0))
    data = dp.build_graph(r.fid, 1, VOCAB)
    n = len(dp.parse_dot(DOT)[1])
    assert data.edge_index.shape[1] == 2 * n
    assert set(data.edge_attr[:n].tolist()) <= {dp.DDG, dp.CDG}
    assert set(data.edge_attr[n:].tolist()) <= {dp.DDG_REV, dp.CDG_REV}
    # Every forward edge has its reverse present with the endpoints mirrored.
    fwd, rev = data.edge_index[:, :n], data.edge_index[:, n:]
    assert torch.equal(fwd[0], rev[1])
    assert torch.equal(fwd[1], rev[0])


def test_graph_carries_label_and_fid(exported):
    r = exported(rec(0))
    data = dp.build_graph(r.fid, 1, VOCAB)
    assert data.y.tolist() == [1]
    assert data.fid == r.fid
    assert data.x.shape == (3, VOCAB.dim)


def load(fid):
    return torch.load(dp.PT_DIR / f"{fid}.pt", weights_only=False)


def test_build_writes_a_manifest_of_what_it_built(exported):
    a, b = exported(rec(0, label=1)), exported(rec(1), status=je.PARSE_ERROR)
    counts = dp.build([a, b], VOCAB)
    assert counts == {"built": 1, je.PARSE_ERROR: 1}
    manifest = json.loads((dp.PT_DIR / dp.MANIFEST).read_text())
    assert manifest["dim"] == VOCAB.dim
    assert manifest["build_key"] == dp.build_key(VOCAB)
    assert manifest["labels"] == {a.fid: 1}
    assert manifest["content_digest"] == dp.content_digest({a.fid: dp.graph_digest(load(a.fid))})


def test_the_content_digest_moves_with_content_the_build_key_does_not_see(exported):
    r = exported(rec(0, label=0))
    dp.build([r], VOCAB)
    before = json.loads((dp.PT_DIR / dp.MANIFEST).read_text())
    r.label = 1
    dp.build([r], VOCAB)
    after = json.loads((dp.PT_DIR / dp.MANIFEST).read_text())
    assert after["build_key"] == before["build_key"]
    assert after["content_digest"] != before["content_digest"]


def test_a_vocabulary_change_rebuilds_every_graph(exported, tmp_path):
    """Reusing cached graphs left 26- and 27-dimensional ones side by side."""
    recs = [exported(rec(i)) for i in range(3)]
    dp.build(recs, VOCAB)
    wider = tmp_path / "node_labels.yaml"
    wider.write_text(NODE_LABELS.read_text() + "  - NAMESPACE_BLOCK\n")
    vocab = load_vocab(wider, RISKY)
    assert vocab.dim == VOCAB.dim + 1
    dp.build(recs, vocab)
    assert {load(r.fid).x.shape[1] for r in recs} == {vocab.dim}
    assert json.loads((dp.PT_DIR / dp.MANIFEST).read_text())["build_key"] == dp.build_key(vocab)


def test_a_label_change_is_not_served_stale(exported):
    r = exported(rec(0, label=0))
    dp.build([r], VOCAB)
    r.label = 1
    dp.build([r], VOCAB)
    assert load(r.fid).y.tolist() == [1]


def test_an_unreadable_file_does_not_survive_a_build(exported):
    r = exported(rec(0))
    dp.PT_DIR.mkdir()
    (dp.PT_DIR / f"{r.fid}.pt").write_bytes(b"not a torch file")
    dp.build([r], VOCAB)
    assert load(r.fid).x.shape[1] == VOCAB.dim


def test_a_graph_no_longer_usable_is_dropped(exported):
    r = exported(rec(0))
    dp.build([r], VOCAB)
    je.append_status({r.fid: (je.PARSE_ERROR, "c", None)})
    dp.build([r], VOCAB)
    assert not (dp.PT_DIR / f"{r.fid}.pt").exists()


def served():
    """The manifest of whatever build a reader gets through PT_DIR right now."""
    return json.loads((dp.PT_DIR / dp.MANIFEST).read_text())


def dies_on_call(n, real):
    calls = {"n": 0}

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == n:
            raise RuntimeError("killed")
        return real(*args, **kwargs)

    return wrapped


def test_a_build_killed_while_converting_leaves_the_previous_one_served(exported, monkeypatch):
    recs = [exported(rec(i)) for i in range(3)]
    dp.build(recs, VOCAB)
    before = served()
    real = dp.build_graph
    monkeypatch.setattr(dp, "build_graph", dies_on_call(2, real))
    with pytest.raises(RuntimeError, match="killed"):
        dp.build(recs, VOCAB)
    assert served() == before
    monkeypatch.setattr(dp, "build_graph", real)
    dp.build(recs, VOCAB)
    assert len(dp._builds()) == 1


def test_a_build_killed_before_its_commit_leaves_the_previous_one_served(exported, monkeypatch):
    """The old swap renamed pt/ away first: killed there, readers had no build,
    and the next build began by deleting the finished one."""
    r = exported(rec(0, label=0))
    dp.build([r], VOCAB)
    before = served()
    r.label = 1
    real = dp._commit
    monkeypatch.setattr(dp, "_commit", dies_on_call(1, real))
    with pytest.raises(RuntimeError, match="killed"):
        dp.build([r], VOCAB)
    assert served() == before
    monkeypatch.setattr(dp, "_commit", real)
    dp.build([r], VOCAB)
    assert served()["labels"] == {r.fid: 1}
    assert len(dp._builds()) == 1


def test_a_build_killed_after_its_commit_serves_the_new_one(exported, monkeypatch):
    r = exported(rec(0, label=0))
    dp.build([r], VOCAB)
    r.label = 1
    real = dp._recover
    # _recover runs once before the build and once after the commit.
    monkeypatch.setattr(dp, "_recover", dies_on_call(2, real))
    with pytest.raises(RuntimeError, match="killed"):
        dp.build([r], VOCAB)
    assert served()["labels"] == {r.fid: 1}
    assert len(dp._builds()) == 2
    monkeypatch.setattr(dp, "_recover", real)
    dp.build([r], VOCAB)
    assert len(dp._builds()) == 1


def test_a_reader_always_finds_a_whole_build(exported, monkeypatch):
    """Nothing is ever deleted while PT_DIR points at nothing or at a partial build."""
    recs = [exported(rec(i)) for i in range(2)]
    dp.build(recs, VOCAB)
    real_rmtree = dp.shutil.rmtree

    def checked(path, *a, **k):
        assert served()["dim"] == VOCAB.dim
        return real_rmtree(path, *a, **k)

    monkeypatch.setattr(dp.shutil, "rmtree", checked)
    dp.build(recs, VOCAB)
    assert served()["dim"] == VOCAB.dim


def test_a_directory_from_before_link_commits_is_taken_over(exported):
    r = exported(rec(0))
    dp.PT_DIR.mkdir()
    (dp.PT_DIR / "old.pt").write_bytes(b"kept")
    dp._recover()
    assert dp.PT_DIR.is_symlink()
    assert (dp.PT_DIR / "old.pt").read_bytes() == b"kept"
    dp.build([r], VOCAB)
    assert not (dp.PT_DIR / "old.pt").exists()
    assert len(dp._builds()) == 1


def test_a_link_to_a_vanished_build_is_pointed_at_the_newest_whole_one(exported):
    r = exported(rec(0))
    dp.build([r], VOCAB)
    whole = dp.PT_DIR.resolve()
    dp.PT_DIR.unlink()
    dp.PT_DIR.symlink_to("pt.build-gone")
    dp._recover()
    assert dp.PT_DIR.resolve() == whole


def test_a_second_build_is_refused_while_one_holds_the_lock(exported):
    with (
        je.exclusive(dp.PT_DIR.with_name(".build.lock"), "graph build"),
        pytest.raises(RuntimeError, match="another graph build is running"),
    ):
        dp.build([], VOCAB)


@pytest.mark.skipif(not je.STATUS_JSONL.exists(), reason="corpus not exported")
def test_regex_parser_agrees_with_pydot():
    """pydot is the oracle: correct but 1000x slower, so it guards format drift."""
    pydot = pytest.importorskip("pydot")
    fids = [
        json.loads(line)["fid"]
        for line in je.STATUS_JSONL.open()
        if json.loads(line)["status"] == je.OK
    ]
    fids = [f for f in fids if (je.DOT_DIR / f"{f}.dot").exists()]
    if not fids:
        pytest.skip("no usable graphs on disk")
    for fid in random.Random(0).sample(fids, min(25, len(fids))):
        text = (je.DOT_DIR / f"{fid}.dot").read_text(errors="replace")
        ours, our_edges = dp.parse_dot(text)
        graph = pydot.graph_from_dot_file(je.DOT_DIR / f"{fid}.dot")[0]
        theirs = [
            n.get_name().strip('"') for n in graph.get_nodes() if n.get_name().strip('"').isdigit()
        ]
        assert ours == theirs, fid
        expected = set()
        for e in graph.get_edges():
            src, dst = e.get_source().strip('"'), e.get_destination().strip('"')
            kind = e.get_label().strip('"').split(":")[0]
            if src != dst and kind in dp._KIND:
                expected.add((src, dst, dp._KIND[kind]))
        # Same endpoints and the same types, not just the same count.
        assert len(our_edges) == len(set(our_edges)), fid
        assert set(our_edges) == expected, fid


RICH_SIDECAR = [
    node("10", "METHOD", "0", "f"),
    node("11", "CALL", "10", "strcpy"),
    node("12", "RETURN", "10"),
    node("13", "CALL", "11", "<operator>.indirectIndexAccess"),
]
RICH_DOT = [
    '"10" [label = <METHOD, 1<BR/>f> ]',
    '"11" [label = <strcpy, 2<BR/>strcpy(a, b)> ]',
    '"12" [label = <RETURN, 3<BR/>return> ]',
    '"13" [label = <x, 2<BR/>a[0]> ]',
    '  "10" -> "11"  [ label = "DDG: a"]',
    '  "11" -> "12"  [ label = "CDG: "]',
    '  "13" -> "12"  [ label = "DDG: a"]',
    '  "10" -> "13"  [ label = "DDG: b"]',
]


def exported_as(tmp_path, name, lines, sidecar, offset):
    """Write one function's dot and sidecar with every Joern id shifted by
    `offset`, as a different shard would have allocated them."""

    def shift(text):
        for old in ("13", "12", "11", "10"):
            text = text.replace(f'"{old}"', f'"{int(old) + offset}"')
        return text

    d = tmp_path / name
    (d / "dot").mkdir(parents=True)
    (d / "nodes").mkdir(parents=True)
    body = "\n".join(shift(line) for line in lines)
    (d / "dot" / "f.dot").write_text(f'digraph "f" {{\n{body}\n}}\n')
    nodes = []
    for n in sidecar:
        n = dict(n)
        n["id"] = str(int(n["id"]) + offset)
        n["parent"] = str(int(n["parent"]) + offset) if n["parent"] != "0" else "0"
        nodes.append(n)
    (d / "nodes" / "f.json").write_text(json.dumps({"name": "f", "nodes": nodes}))
    return d


def test_the_same_function_builds_the_same_graph_whatever_its_ids_and_line_order(
    tmp_path, monkeypatch
):
    """Joern ids depend on what else shared the shard, and dot line order is not
    fixed, so neither may leak into the tensors."""
    first = exported_as(tmp_path, "a", RICH_DOT, RICH_SIDECAR, 0)
    shuffled = RICH_DOT[:4][::-1] + RICH_DOT[4:][::-1]
    second = exported_as(tmp_path, "b", shuffled, RICH_SIDECAR[::-1], 5_000_000)
    graphs = []
    for d in (first, second):
        monkeypatch.setattr(je, "DOT_DIR", d / "dot")
        monkeypatch.setattr(je, "NODES_DIR", d / "nodes")
        graphs.append(dp.build_graph("f", 1, VOCAB))
    a, b = graphs
    # Four nodes and four dependences, each also reversed: a parse that lost
    # lines would compare equal to itself and prove nothing.
    assert a.x.shape[0] == 4
    assert a.edge_index.shape[1] == 8
    assert torch.equal(a.x, b.x)
    assert torch.equal(a.edge_index, b.edge_index)
    assert torch.equal(a.edge_attr, b.edge_attr)


def test_canonical_rank_is_ast_preorder_with_siblings_in_order():
    nodes = [
        node("1", "METHOD", "0", "f"),
        {**node("3", "CALL", "1", "second"), "order": 2},
        {**node("2", "CALL", "1", "first"), "order": 1},
        {**node("4", "IDENTIFIER", "3", "x"), "order": 1},
    ]
    rank = dp.canonical_rank(nodes)
    assert sorted(rank, key=rank.get) == ["1", "2", "3", "4"]
