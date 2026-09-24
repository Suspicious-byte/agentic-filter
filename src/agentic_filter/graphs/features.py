"""feat_v1 node features (BUILD_SPEC §6.2).

The PDG is statement-level: a median graph holds 24 nodes where the AST holds
60, and CONTROL_STRUCTURE never appears in it at all. Every feature below a
node's own type is therefore an AST fact projected onto the PDG node that owns
it -- a dereference sits in children that are not themselves PDG nodes, and loop
membership only exists in an ancestor.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml

# In column order, after the type one-hot's len(labels) + 1 columns (UNK last).
FLAGS = ("risky", "alloc", "free", "in_loop", "deref", "const_index", "depth")
FLAG_DIMS = len(FLAGS)
FEATURE_VERSION = "feat_v1"


@dataclass(frozen=True)
class Vocab:
    labels: tuple[str, ...]
    risky: frozenset[str]
    alloc: frozenset[str]
    free: frozenset[str]
    deref_ops: frozenset[str]
    index_op: str
    loop_types: frozenset[str]
    # Hash of both vocabulary files, this module's source and FEATURE_VERSION:
    # anything that changes a feature row without changing the graph inputs.
    fingerprint: str

    @property
    def label_index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.labels)}

    @property
    def unk_index(self) -> int:
        return len(self.labels)

    @property
    def dim(self) -> int:
        return len(self.labels) + 1 + FLAG_DIMS

    def column(self, flag: str) -> int:
        return len(self.labels) + 1 + FLAGS.index(flag)


def load_vocab(node_labels: Path, risky_tokens: Path) -> Vocab:
    """The two versioned vocabulary files that fix the feature dimension."""
    labels = yaml.safe_load(node_labels.read_text())["labels"]
    risky = yaml.safe_load(risky_tokens.read_text())
    h = hashlib.sha256(FEATURE_VERSION.encode())
    for part in (node_labels.read_bytes(), risky_tokens.read_bytes(), Path(__file__).read_bytes()):
        h.update(part)
    return Vocab(
        labels=tuple(labels),
        risky=frozenset(risky["operators"].get(t, t) for t in risky["tokens"]),
        alloc=frozenset(risky["alloc"]),
        free=frozenset(risky["free"]),
        deref_ops=frozenset(risky["deref_operators"]),
        index_op=risky["index_operator"],
        loop_types=frozenset(risky["loop_types"]),
        fingerprint=h.hexdigest()[:16],
    )


def _children(nodes: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for n in nodes:
        out[n["parent"]].append(n)
    return out


def _roots(nodes: list[dict], by_id: dict[str, dict]) -> list[dict]:
    # A method's own AST parent is the enclosing TYPE_DECL, which is not exported
    # with it, so the root is whatever points outside the file.
    return [n for n in nodes if n["parent"] not in by_id]


def _depths(
    nodes: list[dict], children: dict[str, list[dict]], roots: list[dict]
) -> dict[str, int]:
    depth = {}
    stack = [(r, 0) for r in roots]
    while stack:
        node, d = stack.pop()
        depth[node["id"]] = d
        stack.extend((c, d + 1) for c in children[node["id"]])
    return depth


def _in_loop(
    children: dict[str, list[dict]], roots: list[dict], loop_types: frozenset[str]
) -> dict[str, bool]:
    """True for every strict descendant of a loop control structure."""
    out: dict[str, bool] = {}
    stack = [(r, False) for r in roots]
    while stack:
        node, inside = stack.pop()
        out[node["id"]] = inside
        below = inside or (node["label"] == "CONTROL_STRUCTURE" and node["ctype"] in loop_types)
        stack.extend((c, below) for c in children[node["id"]])
    return out


def _region_flags(
    pdg_ids: list[str],
    by_id: dict[str, dict],
    children: dict[str, list[dict]],
    vocab: Vocab,
) -> tuple[dict[str, bool], dict[str, bool]]:
    """(dereferences, indexes by a literal) for each PDG node's own expression.

    The descent stops at any other PDG node, so the regions partition the AST
    rather than nest. Scanning whole subtrees instead hands the METHOD root every
    dereference in the function -- 73.5% of methods against 0.6% here -- and
    fires the same one again on every statement above it.
    """
    pdg = set(pdg_ids)
    deref: dict[str, bool] = {}
    const_index: dict[str, bool] = {}
    for start_id in pdg_ids:
        found_deref = found_const = False
        stack = [start_id]
        while stack:
            nid = stack.pop()
            node = by_id[nid]
            if node["label"] == "CALL":
                if node["name"] in vocab.deref_ops:
                    found_deref = True
                # argIndex 1 is the base of the expression, 2 the subscript;
                # child order alone does not distinguish them.
                if node["name"] == vocab.index_op and any(
                    c["label"] == "LITERAL" and c["argIndex"] == 2 for c in children[nid]
                ):
                    found_const = True
            if found_deref and found_const:
                break
            stack.extend(c["id"] for c in children[nid] if c["id"] not in pdg)
        deref[start_id] = found_deref
        const_index[start_id] = found_const
    return deref, const_index


def node_features(pdg_ids: list[str], nodes: list[dict], vocab: Vocab) -> list[list[float]]:
    """One feat_v1 row per PDG node, in the order given."""
    by_id = {n["id"]: n for n in nodes}
    missing = [i for i in pdg_ids if i not in by_id]
    if missing:
        raise KeyError(f"{len(missing)} pdg nodes absent from the sidecar, first {missing[0]}")

    children = _children(nodes)
    roots = _roots(nodes, by_id)
    depth = _depths(nodes, children, roots)
    in_loop = _in_loop(children, roots, vocab.loop_types)
    deref, const_index = _region_flags(pdg_ids, by_id, children, vocab)
    max_depth = max(depth.values()) if depth else 0

    index = vocab.label_index
    rows = []
    for nid in pdg_ids:
        n = by_id[nid]
        row = [0.0] * vocab.dim
        row[index.get(n["label"], vocab.unk_index)] = 1.0
        flags = len(vocab.labels) + 1
        is_call = n["label"] == "CALL"
        name = n["name"]
        row[flags + 0] = float(is_call and name in vocab.risky)
        row[flags + 1] = float(is_call and name in vocab.alloc)
        row[flags + 2] = float(is_call and name in vocab.free)
        row[flags + 3] = float(in_loop[nid])
        row[flags + 4] = float(deref[nid])
        row[flags + 5] = float(const_index[nid])
        row[flags + 6] = depth[nid] / max_depth if max_depth else 0.0
        rows.append(row)
    return rows
