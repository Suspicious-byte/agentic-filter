"""PDG .dot plus node sidecar -> torch_geometric Data (BUILD_SPEC §6.2)."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter

import torch
from torch_geometric.data import Data

from agentic_filter.config import ROOT
from agentic_filter.data.records import Record
from agentic_filter.graphs import joern_export as je
from agentic_filter.graphs.features import Vocab, node_features

log = logging.getLogger(__name__)

PT_DIR = ROOT / "data" / "graphs" / "pt"

# Joern's dot output is generated and uniform. pydot parses it correctly but at
# 223ms a graph, which is three hours over this corpus against twelve seconds
# here; test_dot_to_pyg keeps pydot as the oracle so format drift still fails.
_NODE = re.compile(r'^\s*"(\d+)" \[label', re.M)
_EDGE = re.compile(r'^\s*"(\d+)" -> "(\d+)"\s+\[ label = "([A-Z]+):', re.M)

DDG, CDG, DDG_REV, CDG_REV = 0, 1, 2, 3
_KIND = {"DDG": DDG, "CDG": CDG}
_REVERSE = {DDG: DDG_REV, CDG: CDG_REV}


def parse_dot(text: str) -> tuple[list[str], list[tuple[str, str, int]]]:
    """Node ids in file order, and deduplicated typed edges."""
    nodes = _NODE.findall(text)
    seen: set[tuple[str, str, int]] = set()
    edges = []
    for src, dst, kind in _EDGE.findall(text):
        # Joern emits an edge per data-dependence variable, so the same pair
        # recurs; left in, node degree counts variables rather than dependences.
        if src == dst or kind not in _KIND:
            continue
        triple = (src, dst, _KIND[kind])
        if triple in seen:
            continue
        seen.add(triple)
        edges.append(triple)
    return nodes, edges


def build_graph(fid: str, label: int, vocab: Vocab) -> Data:
    text = (je.DOT_DIR / f"{fid}.dot").read_text(errors="replace")
    sidecar = json.loads((je.NODES_DIR / f"{fid}.json").read_text())
    ids, edges = parse_dot(text)

    x = torch.tensor(node_features(ids, sidecar["nodes"], vocab), dtype=torch.float)
    pos = {nid: i for i, nid in enumerate(ids)}
    pairs = [(pos[s], pos[d]) for s, d, _ in edges]
    kinds = [k for _, _, k in edges]
    # A GCN only propagates along edge direction, so risk reaching a sink never
    # reaches the statements that produced it without the reverse pass.
    src = [a for a, _ in pairs] + [b for _, b in pairs]
    dst = [b for _, b in pairs] + [a for a, _ in pairs]
    attr = kinds + [_REVERSE[k] for k in kinds]

    return Data(
        x=x,
        edge_index=torch.tensor([src, dst], dtype=torch.long).reshape(2, -1),
        edge_attr=torch.tensor(attr, dtype=torch.long),
        y=torch.tensor([label], dtype=torch.long),
        fid=fid,
    )


def build(records: list[Record], vocab: Vocab) -> Counter[str]:
    """Convert every function with a usable PDG. Resumable: existing .pt stay."""
    status = je.read_status()
    PT_DIR.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    dims: set[int] = set()
    sizes = []

    for r in records:
        if status.get(r.fid) != je.OK:
            counts[status.get(r.fid, "not_exported")] += 1
            continue
        out = PT_DIR / f"{r.fid}.pt"
        if out.exists():
            counts["cached"] += 1
            continue
        data = build_graph(r.fid, r.label, vocab)
        dims.add(int(data.x.shape[1]))
        sizes.append(int(data.x.shape[0]))
        torch.save(data, out)
        counts["built"] += 1

    if len(dims) > 1:
        raise ValueError(f"feature dim is not constant across the corpus: {sorted(dims)}")
    if dims and next(iter(dims)) != vocab.dim:
        raise ValueError(f"feature dim {next(iter(dims))} does not match vocab dim {vocab.dim}")
    if sizes:
        sizes.sort()
        log.info(
            "graph size: min %d, median %d, p95 %d, max %d nodes",
            sizes[0],
            sizes[len(sizes) // 2],
            sizes[int(0.95 * (len(sizes) - 1))],
            sizes[-1],
        )
    return counts
