"""Exact and near-duplicate removal (BUILD_SPEC §5.3), run across all sources."""

from __future__ import annotations

import hashlib
import re
from collections import Counter

from agentic_filter.data.cfunc import collapse, directive_ends, functions, lex
from agentic_filter.data.records import Record

# A C preprocessing number is matched whole, before the identifier branch gets a
# chance: matched as an identifier, the x10 of 0x10 or the e5 of 1e5 was renamed,
# and a 16-byte buffer normalised the same as a 64-byte one.
_TOKEN = re.compile(r"\.?\d(?:[eEpP][+-]|[\w.])*|[A-Za-z_]\w*")
# Encoding prefixes are part of the literal they open. Renamed, L"..." and
# u"..." became the same token.
_LITERAL_PREFIXES = frozenset({"L", "u", "U", "u8", "R", "LR", "uR", "UR", "u8R"})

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

    Literal contents are kept. A fix that shortens a copied string leaves the
    rest of the function untouched, so blanking literals made the vulnerable and
    the fixed version identical and discarded one of them.

    The name a function is defined under is renamed even though a definition
    looks like a call. Keeping it let two Juliet testcases whose bodies differ
    only in identifiers survive as distinct records and land in separate splits.
    """
    lexed = lex(source)
    masked = lexed.masked
    # Only directive line ends are kept here. Comments are already blanked, and
    # keeping a comment's line end would make near-dedup sensitive to whether a
    # comment was there at all.
    keep = directive_ends(masked)
    defined = {f.name for f in functions(source)}
    names: dict[str, str] = {}

    def rename(m: re.Match[str]) -> str:
        word = m.group(0)
        if word[0].isdigit() or word[0] == ".":
            return word
        if word in _C_KEYWORDS:
            return word
        if word in _LITERAL_PREFIXES and masked[m.end() : m.end() + 1] in ('"', "'"):
            return word
        if word not in defined:
            j = m.end()
            while j < len(masked) and masked[j] in " \t\r\n":
                j += 1
            if j < len(masked) and masked[j] == "(":
                return word
        return names.setdefault(word, f"v{len(names) + 1}")

    # Token matches and literal spans never overlap, because masking has already
    # blanked literal contents. Both are offsets into `masked` and are applied in
    # one pass: matching over slices instead would leave the lookahead in
    # `rename` reading the wrong character and renaming call targets.
    edits = [(m.start(), m.end(), rename(m)) for m in _TOKEN.finditer(masked)]
    edits += [(a, b, source[a:b]) for a, b in lexed.literals]
    edits.sort()

    out: list[str] = []
    pos = 0
    for a, b, text in edits:
        out.append(collapse(masked, pos, a, keep))
        out.append(text)
        pos = b
    out.append(collapse(masked, pos, len(masked), keep))
    return "".join(out).strip()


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
