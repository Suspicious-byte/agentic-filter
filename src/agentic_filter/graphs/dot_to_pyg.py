"""PDG .dot plus node sidecar -> torch_geometric Data (BUILD_SPEC §6.2)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch_geometric.data import Data

from agentic_filter.config import WORKDIR
from agentic_filter.data.records import Record
from agentic_filter.graphs import joern_export as je
from agentic_filter.graphs.features import FEATURE_VERSION, Vocab, node_features

log = logging.getLogger(__name__)

# A symlink to the current build, a sibling directory pt.build-*.
PT_DIR = WORKDIR / "data" / "graphs" / "pt"
MANIFEST = "manifest.json"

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


def _sibling_key(node: dict) -> tuple:
    # ORDER alone ties between siblings -- a parameter's IN and OUT nodes share
    # one -- so content breaks the tie. Over 825 PHP graphs the whole key never
    # did.
    return (
        node["order"],
        node["label"],
        node["name"],
        node["code"],
        node["line"],
        node["argIndex"],
    )


def canonical_rank(nodes: list[dict]) -> dict[str, int]:
    """Position of each AST node in a pre-order walk with siblings in ORDER.

    Neither Joern ids nor dot line order can order a graph: ids depend on what
    else was parsed in the same shard, and the dot lists nodes and edges in no
    fixed order. The AST gives the same function the same order however it
    was exported, so its graph comes out the same whenever Joern's content does.
    """
    ids = {n["id"] for n in nodes}
    children: dict[str, list[dict]] = defaultdict(list)
    for n in nodes:
        children[n["parent"]].append(n)
    rank: dict[str, int] = {}
    roots = sorted((n for n in nodes if n["parent"] not in ids), key=_sibling_key)
    stack = roots[::-1]
    while stack:
        node = stack.pop()
        rank[node["id"]] = len(rank)
        stack.extend(sorted(children[node["id"]], key=_sibling_key, reverse=True))
    return rank


def build_graph(fid: str, label: int, vocab: Vocab) -> Data:
    text = (je.DOT_DIR / f"{fid}.dot").read_text(errors="replace")
    sidecar = json.loads((je.NODES_DIR / f"{fid}.json").read_text())
    ids, edges = parse_dot(text)
    rank = canonical_rank(sidecar["nodes"])
    ids = sorted(ids, key=rank.__getitem__)

    x = torch.tensor(node_features(ids, sidecar["nodes"], vocab), dtype=torch.float)
    pos = {nid: i for i, nid in enumerate(ids)}
    forward = sorted((pos[s], pos[d], k) for s, d, k in edges)
    heads = [a for a, _, _ in forward]
    tails = [b for _, b, _ in forward]
    kinds = [k for _, _, k in forward]
    # A GCN only propagates along edge direction, so risk reaching a sink never
    # reaches the statements that produced it without the reverse pass.
    src, dst = heads + tails, tails + heads
    attr = kinds + [_REVERSE[k] for k in kinds]

    return Data(
        x=x,
        edge_index=torch.tensor([src, dst], dtype=torch.long).reshape(2, -1),
        edge_attr=torch.tensor(attr, dtype=torch.long),
        y=torch.tensor([label], dtype=torch.long),
        fid=fid,
    )


def graph_digest(data: Data) -> str:
    h = hashlib.sha256()
    for t in (data.x, data.edge_index, data.edge_attr, data.y):
        h.update(f"{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def content_digest(digests: dict[str, str]) -> str:
    """What a build holds, as opposed to build_key, which is what made it: two
    builds under one key differ if the export under them differs."""
    h = hashlib.sha256()
    for fid in sorted(digests):
        h.update(f"{fid}:{digests[fid]}\n".encode())
    return h.hexdigest()[:16]


def build_key(vocab: Vocab) -> str:
    """What every graph in a build depends on besides its own inputs."""
    h = hashlib.sha256(vocab.fingerprint.encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()[:16]


def _builds() -> list[Path]:
    return sorted(p for p in PT_DIR.parent.glob(f"{PT_DIR.name}.build-*") if p.is_dir())


def _whole(build: Path) -> bool:
    # A pre-link build has no manifest but was the build readers had.
    return (build / MANIFEST).exists() or build.name.startswith(f"{PT_DIR.name}.build-legacy")


def _commit(build: Path) -> None:
    """Point PT_DIR at `build`. rename(2) replaces the link in one step, so a
    reader resolves the old build or the new one and never neither."""
    link = PT_DIR.with_name(f"{PT_DIR.name}.link")
    link.unlink(missing_ok=True)
    link.symlink_to(build.name)
    link.replace(PT_DIR)


def _recover() -> None:
    """Bring PT_DIR back to a whole build and clear what interrupted builds left.

    A build killed before its commit leaves an unreferenced directory, whole or
    not, and never touches PT_DIR. One killed after it leaves the old build
    unreferenced. Both are swept here. A real directory at PT_DIR predates
    commit-by-link and becomes a build of its own.
    """
    PT_DIR.with_name(f"{PT_DIR.name}.link").unlink(missing_ok=True)
    if PT_DIR.is_dir() and not PT_DIR.is_symlink():
        legacy = Path(tempfile.mkdtemp(prefix=f"{PT_DIR.name}.build-legacy-", dir=PT_DIR.parent))
        PT_DIR.rename(legacy)
        _commit(legacy)
    if not PT_DIR.exists():
        # Missing, or a link to a build that is gone: the newest whole build
        # is the best there is.
        whole = [b for b in _builds() if _whole(b)]
        if whole:
            log.warning("graphs: %s pointed at no build; restored the newest whole one", PT_DIR)
            _commit(max(whole, key=lambda b: b.stat().st_mtime_ns))
    current = PT_DIR.resolve() if PT_DIR.exists() else None
    for b in _builds():
        if b.resolve() != current:
            shutil.rmtree(b)


def build(records: list[Record], vocab: Vocab) -> Counter[str]:
    """Convert every function with a usable PDG into a new build, then commit it.

    Nothing is reused. Checking a cached graph -- loading it and hashing its dot
    and sidecar -- measured 68s over this corpus against 58s to rebuild all of
    them, and a cheaper check (file times, a manifest alone) is exactly what let
    a vocabulary change leave 26- and 27-dimensional graphs side by side and an
    unreadable file count as done. So every build is written whole into a
    directory of its own and PT_DIR is only moved to it once every graph exists
    and passed the dimension check.
    """
    PT_DIR.parent.mkdir(parents=True, exist_ok=True)
    with je.exclusive(PT_DIR.with_name(".build.lock"), "graph build"):
        _recover()
        status = je.read_status()
        target = Path(tempfile.mkdtemp(prefix=f"{PT_DIR.name}.build-", dir=PT_DIR.parent))

        counts: Counter[str] = Counter()
        dims: set[int] = set()
        sizes = []
        labels = {}
        digests = {}
        for r in records:
            st = status.get(r.fid, "not_exported")
            if st != je.OK:
                counts[st] += 1
                continue
            data = build_graph(r.fid, r.label, vocab)
            dims.add(int(data.x.shape[1]))
            sizes.append(int(data.x.shape[0]))
            torch.save(data, target / f"{r.fid}.pt")
            labels[r.fid] = r.label
            digests[r.fid] = graph_digest(data)
            counts["built"] += 1

        if len(dims) > 1:
            raise ValueError(f"feature dim is not constant across the corpus: {sorted(dims)}")
        if dims and dims != {vocab.dim}:
            raise ValueError(f"feature dim {sorted(dims)} does not match vocab dim {vocab.dim}")
        (target / MANIFEST).write_text(
            json.dumps(
                {
                    "feature_version": FEATURE_VERSION,
                    "build_key": build_key(vocab),
                    "content_digest": content_digest(digests),
                    "dim": vocab.dim,
                    "labels": labels,
                }
            ),
            encoding="utf-8",
        )
        _commit(target)
        _recover()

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
