import json
import random

import pytest
import torch

from agentic_filter.config import ROOT
from agentic_filter.graphs import dot_to_pyg as dp
from agentic_filter.graphs import joern_export as je
from agentic_filter.graphs.features import load_vocab

VOCAB = load_vocab(ROOT / "configs" / "node_labels.yaml", ROOT / "configs" / "risky_tokens.yaml")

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


def test_reverse_edges_get_a_distinct_type(tmp_path, monkeypatch):
    monkeypatch.setattr(je, "DOT_DIR", tmp_path)
    monkeypatch.setattr(je, "NODES_DIR", tmp_path)
    (tmp_path / "x.dot").write_text(DOT)
    (tmp_path / "x.json").write_text(
        json.dumps(
            {
                "name": "f",
                "nodes": [
                    {"id": i, "label": lbl, "line": 1, "name": nm, "code": "",
                     "parent": "0" if i == "10" else "10", "ctype": "", "order": 0, "argIndex": -1}
                    for i, lbl, nm in (("10", "METHOD", "f"), ("11", "CALL", "strcpy"),
                                       ("12", "RETURN", ""))
                ],
            }
        )
    )
    data = dp.build_graph("x", 1, VOCAB)
    n = len(dp.parse_dot(DOT)[1])
    assert data.edge_index.shape[1] == 2 * n
    assert set(data.edge_attr[:n].tolist()) <= {dp.DDG, dp.CDG}
    assert set(data.edge_attr[n:].tolist()) <= {dp.DDG_REV, dp.CDG_REV}
    # Every forward edge has its reverse present with the endpoints mirrored.
    fwd, rev = data.edge_index[:, :n], data.edge_index[:, n:]
    assert torch.equal(fwd[0], rev[1])
    assert torch.equal(fwd[1], rev[0])


def test_graph_carries_label_and_fid(tmp_path, monkeypatch):
    monkeypatch.setattr(je, "DOT_DIR", tmp_path)
    monkeypatch.setattr(je, "NODES_DIR", tmp_path)
    (tmp_path / "x.dot").write_text(DOT)
    (tmp_path / "x.json").write_text(
        json.dumps({"name": "f", "nodes": [
            {"id": i, "label": "CALL", "line": 1, "name": "", "code": "",
             "parent": "0", "ctype": "", "order": 0, "argIndex": -1}
            for i in ("10", "11", "12")]})
    )
    data = dp.build_graph("x", 1, VOCAB)
    assert data.y.tolist() == [1]
    assert data.fid == "x"
    assert data.x.shape == (3, VOCAB.dim)


@pytest.mark.skipif(not je.STATUS_JSONL.exists(), reason="corpus not exported")
def test_regex_parser_agrees_with_pydot():
    """pydot is the oracle: it is correct but 1000x slower, so it guards format drift."""
    pydot = pytest.importorskip("pydot")
    fids = [
        json.loads(line)["fid"]
        for line in je.STATUS_JSONL.open()
        if json.loads(line)["status"] == je.OK
    ]
    if not fids:
        pytest.skip("no usable graphs")
    for fid in random.Random(0).sample(fids, min(25, len(fids))):
        text = (je.DOT_DIR / f"{fid}.dot").read_text(errors="replace")
        ours, our_edges = dp.parse_dot(text)
        graph = pydot.graph_from_dot_file(je.DOT_DIR / f"{fid}.dot")[0]
        theirs = [
            n.get_name().strip('"')
            for n in graph.get_nodes()
            if n.get_name().strip('"').isdigit()
        ]
        assert ours == theirs, fid
        deduped = {
            (e.get_source().strip('"'), e.get_destination().strip('"'),
             e.get_label().strip('"').split(":")[0])
            for e in graph.get_edges()
        }
        deduped = {(s, d, k) for s, d, k in deduped if s != d}
        assert len(our_edges) == len(deduped), fid
