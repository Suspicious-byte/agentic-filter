"""Exact and near-duplicate removal (BUILD_SPEC §5.3), run across all sources."""

from __future__ import annotations

import hashlib
import re
from collections import Counter

from agentic_filter.data.cfunc import mask
from agentic_filter.data.records import Record

_IDENT = re.compile(r"[A-Za-z_]\w*")
_WS = re.compile(r"\s+")

_C_KEYWORDS = frozenset({
    "auto", "bool", "break", "case", "catch", "char", "class", "const", "continue", "default",
    "delete", "do", "double", "else", "enum", "extern", "false", "float", "for", "goto", "if",
    "inline", "int", "int16_t", "int32_t", "int64_t", "int8_t", "long", "namespace", "new",
    "nullptr", "NULL", "operator", "private", "protected", "public", "register", "restrict",
    "return", "short", "signed", "size_t", "sizeof", "static", "struct", "switch", "template",
    "this", "throw", "true", "try", "typedef", "typename", "uint16_t", "uint32_t", "uint64_t",
    "uint8_t", "union", "unsigned", "using", "virtual", "void", "volatile", "wchar_t", "while",
})  # fmt: skip


def normalise(source: str) -> str:
    """Comment-free, whitespace-collapsed, local identifiers renamed v1..vn.

    Call targets keep their names. Renaming them too would map strcpy and strcat
    onto the same token and collapse two different defects into one duplicate,
    which is exactly the signal G1 scores on.
    """
    masked = mask(source)
    names: dict[str, str] = {}

    def rename(m: re.Match[str]) -> str:
        word = m.group(0)
        if word in _C_KEYWORDS:
            return word
        j = m.end()
        while j < len(masked) and masked[j] in " \t\r\n":
            j += 1
        if j < len(masked) and masked[j] == "(":
            return word
        return names.setdefault(word, f"v{len(names) + 1}")

    return _WS.sub(" ", _IDENT.sub(rename, masked)).strip()


def dedup(records: list[Record]) -> tuple[list[Record], Counter[str]]:
    """Drop exact then near duplicates, keeping the first occurrence.

    Ordered by (dataset, fid) first so "first" does not depend on filesystem
    walk order and the corpus is reproducible from the same archives.
    """
    counts: Counter[str] = Counter()
    seen_fid: set[str] = set()
    seen_norm: dict[str, Record] = {}
    kept: list[Record] = []

    for r in sorted(records, key=lambda r: (r.dataset, r.fid)):
        if r.fid in seen_fid:
            counts["exact_duplicate"] += 1
            continue
        seen_fid.add(r.fid)

        h = hashlib.sha256(normalise(r.source).encode()).hexdigest()[:16]
        first = seen_norm.get(h)
        if first is not None:
            counts["near_duplicate"] += 1
            # PrimeVul labels the same function both ways across commits; the
            # rate is worth reporting rather than resolving silently.
            if first.label != r.label:
                counts["near_duplicate_label_conflict"] += 1
            if first.dataset != r.dataset:
                counts["near_duplicate_cross_dataset"] += 1
            continue
        seen_norm[h] = r
        kept.append(r)

    return kept, counts
