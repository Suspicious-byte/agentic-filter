"""What the auditor is shown: the function without comments and, for Juliet,
without the names that state its label.

Every Juliet function carries its answer: `/* FLAW: ... */` and `/* FIX: ... */`
comments, and names such as `CWE121_..._01_bad`, `goodG2B` or `dataBadBuffer`.
The corpus, fids, graphs and gate scores are untouched; only the auditor's
input is cleaned. String and character literals are never changed: their
contents and lengths can decide whether an overflow exists.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass

VERSION = "clean-v2"

# Juliet's dead-code filler, and the one literal that is changed: on train it
# tracks the label (10.8% of Juliet functions containing it are vulnerable,
# 49.3% of the rest). Swapped whole, for neutral text of the same length, the
# same way whatever the label. No other literal is touched.
FILLER = ('"Benign, fixed string"', '"Sample message text."')

_IDENT = re.compile(r"[A-Za-z_]\w*")
_NUMBER = re.compile(r"\.?\d(?:[eEpP][+-]|'[0-9A-Za-z_]|[\w.])*")
_RAW_DELIM = re.compile(r"([^()\\\s]{0,16})\(")
_RAW_PREFIX = frozenset({"R", "u8R", "uR", "UR", "LR"})
_LITERAL_PREFIX = frozenset({"u8", "u", "U", "L"})

# A component of a Juliet name that states the label or the flow variant.
_LABEL_PART = re.compile(r"(?i)(?:bad|good)\d*|[GB]2[GB]\d*")
# A component naming the CWE; the whole name then goes, since the rest of it is
# the testcase's CWE title and variant.
_CWE_PART = re.compile(r"(?i)cwe\d+")
_PARTS = re.compile(r"[GB]2[GB]\d*|[A-Z]+(?![a-z])\d*|[A-Z]?[a-z]+\d*|\d+")
_KEYWORDS = frozenset(
    [
        "alignas",
        "alignof",
        "and",
        "asm",
        "auto",
        "bool",
        "break",
        "case",
        "catch",
        "char",
        "char16_t",
        "char32_t",
        "char8_t",
        "class",
        "const",
        "constexpr",
        "const_cast",
        "continue",
        "decltype",
        "default",
        "delete",
        "do",
        "double",
        "dynamic_cast",
        "else",
        "enum",
        "explicit",
        "export",
        "extern",
        "false",
        "float",
        "for",
        "friend",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "mutable",
        "namespace",
        "new",
        "noexcept",
        "not",
        "nullptr",
        "operator",
        "or",
        "private",
        "protected",
        "public",
        "register",
        "reinterpret_cast",
        "restrict",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "static_assert",
        "static_cast",
        "struct",
        "switch",
        "template",
        "this",
        "thread_local",
        "throw",
        "true",
        "try",
        "typedef",
        "typeid",
        "typename",
        "union",
        "unsigned",
        "using",
        "virtual",
        "void",
        "volatile",
        "wchar_t",
        "while",
        "xor",
        "_Bool",
        "_Complex",
    ]
)
# Words a reader would take as a label; counted in the cleaned text, not removed.
LEAK_WORDS = re.compile(r"(?i)\b\w*(?:bad|good|flaw|fix|benign|cwe\d*)\w*\b")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str  # "comment", "literal" or "ident"


def _splice_map(src: str) -> tuple[str, list[int]]:
    """The source with backslash-newlines removed (translation phase 2), and
    the original offset of every character kept."""
    out, where = [], []
    i, n = 0, len(src)
    while i < n:
        if src[i] == "\\":
            j = i + 1
            if src[j : j + 2] == "\r\n":
                i = j + 2
                continue
            if src[j : j + 1] == "\n":
                i = j + 1
                continue
        out.append(src[i])
        where.append(i)
        i += 1
    return "".join(out), where


def _quoted_end(s: str, i: int) -> int:
    q, j, n = s[i], i + 1, len(s)
    while j < n and s[j] != q and s[j] != "\n":
        j += 2 if s[j] == "\\" else 1
    return min(j + 1, n) if j < n and s[j] == q else min(j, n)


def _raw_end(s: str, quote: int) -> int:
    m = _RAW_DELIM.match(s, quote + 1)
    if not m:
        return _quoted_end(s, quote)
    close = ")" + m.group(1) + '"'
    end = s.find(close, m.end())
    return len(s) if end < 0 else end + len(close)


def _scan(src: str) -> tuple[str, list[int], list[tuple[int, int, str]]]:
    """Comments, literals and identifiers as (start, end, kind) in the spliced
    text, with that text and its map back to `src`."""
    s, where = _splice_map(src)
    found: list[tuple[int, int, str]] = []

    def add(a: int, b: int, kind: str) -> None:
        if b > a:
            found.append((a, b, kind))

    i, n = 0, len(s)
    while i < n:
        c, two = s[i], s[i : i + 2]
        if two == "//":
            j = s.find("\n", i)
            j = n if j < 0 else j
            add(i, j, "comment")
            i = j
        elif two == "/*":
            j = s.find("*/", i + 2)
            j = n if j < 0 else j + 2
            add(i, j, "comment")
            i = j
        elif m := _IDENT.match(s, i):
            word, j = m.group(), m.end()
            if j < n and s[j] == '"' and word in _RAW_PREFIX:
                # Splices are undone inside a raw string, so it ends where the
                # original text says, not where the spliced text would.
                k = bisect_left(where, _raw_end(src, where[j]))
                add(i, k, "literal")
                i = k
            elif j < n and s[j] in "\"'" and word in _LITERAL_PREFIX:
                k = _quoted_end(s, j)
                add(i, k, "literal")
                i = k
            else:
                add(i, j, "ident")
                i = j
        elif m := _NUMBER.match(s, i):
            i = m.end()
        elif c in "\"'":
            k = _quoted_end(s, i)
            add(i, k, "literal")
            i = k
        else:
            i += 1
    return s, where, found


def spans(src: str) -> list[Span]:
    """Comments, literals and identifiers, as offsets into `src` itself.

    Scanned after line splicing, as the compiler sees it, and mapped back, so a
    comment continued by a trailing backslash covers the line it swallows.
    """
    _, where, found = _scan(src)
    return [Span(where[a], where[b - 1] + 1, kind) for a, b, kind in found]


def strip_comments(src: str) -> str:
    """Remove every comment, keeping every other character as it was.

    A comment becomes whitespace, so no two tokens merge: a block comment the
    newlines it held, or one space if none; a line comment the newlines it
    swallowed through a trailing backslash, its own ending newline staying put.

    Directives are found as the preprocessor finds them, after splicing and
    with every comment one space (translation phase 3), so comments before
    the # count as whitespace. Inside a directive a block comment becomes one
    space and a line comment nothing: newlines there would end it early. A
    block comment followed on its line by a # also becomes one space: newlines
    would start a directive the original does not have.
    """
    s, where, found = _scan(src)
    comments = [(a, b) for a, b, kind in found if kind == "comment"]
    phase3, at, size, last = [], [], 0, 0
    for a, b in comments:
        phase3.append(s[last:a])
        size += a - last
        at.append(size)
        phase3.append(" ")
        size += 1
        last = b
    phase3.append(s[last:])
    p3 = "".join(phase3)

    out, last = [], 0
    for (a, b), pos in zip(comments, at, strict=True):
        start, end = where[a], where[b - 1] + 1
        out.append(src[last:start])
        text = src[start:end]
        block = text.startswith("/*")
        line_start = p3.rfind("\n", 0, pos) + 1
        line_end = p3.find("\n", pos)
        in_directive = p3[line_start:pos].lstrip().startswith("#")
        after = p3[pos + 1 : len(p3) if line_end < 0 else line_end].lstrip()
        if in_directive:
            out.append(" " if block else "")
        elif block and after.startswith("#"):
            out.append(" ")
        else:
            out.append("\n" * text.count("\n") or (" " if block else ""))
        last = end
    out.append(src[last:])
    return "".join(out)


def _parts(name: str) -> list[str]:
    return [p for chunk in name.split("_") if chunk for p in _PARTS.findall(chunk)]


def _neutral(name: str) -> str | None:
    """`name` without its label components, or None to replace it outright."""
    parts = _parts(name)
    if any(_CWE_PART.fullmatch(p) for p in parts):
        return None
    kept = [p for p in parts if not _LABEL_PART.fullmatch(p)]
    if not kept:
        return None
    if "_" in name:
        return "_".join(kept)
    first = kept[0]
    head = first.lower() if name[0].islower() or not first.isupper() else first
    return head + "".join(p[:1].upper() + p[1:] for p in kept[1:])


def leaks(name: str) -> bool:
    parts = _parts(name)
    return any(_LABEL_PART.fullmatch(p) or _CWE_PART.fullmatch(p) for p in parts)


def rename_labels(src: str) -> tuple[str, dict[str, str]]:
    """Rename every identifier that states a label or a CWE, consistently, in
    order of first appearance, colliding with no other name or keyword.

    Lexical only: the same rule for every function, whatever its label.
    """
    idents = [(sp, src[sp.start : sp.end]) for sp in spans(src) if sp.kind == "ident"]
    taken = {name for _, name in idents if not leaks(name)} | _KEYWORDS
    mapping: dict[str, str] = {}
    for _, name in idents:
        if name in mapping or not leaks(name):
            continue
        base = _neutral(name) or "name"
        new, k = base, 1
        if base == "name" or new in taken:
            new = f"{base}_{k}"
            while new in taken:
                k += 1
                new = f"{base}_{k}"
        mapping[name] = new
        taken.add(new)
    out, last = [], 0
    for sp, name in idents:
        if name in mapping:
            out.append(src[last : sp.start])
            out.append(mapping[name])
            last = sp.end
    out.append(src[last:])
    return "".join(out), mapping


def replace_filler(src: str) -> str:
    out, last = [], 0
    for sp in spans(src):
        if sp.kind == "literal" and src[sp.start : sp.end] == FILLER[0]:
            out.append(src[last : sp.start])
            out.append(FILLER[1])
            last = sp.end
    out.append(src[last:])
    return "".join(out)


def clean(src: str, dataset: str) -> str:
    """The auditor's view of one function."""
    text = strip_comments(src)
    if dataset == "juliet":
        text, _ = rename_labels(text)
        text = replace_filler(text)
    return text


def residual(text: str) -> Counter[str]:
    """Leak words still in a cleaned text, which can only be inside literals or
    in names that are not Juliet's; reported, never removed."""
    return Counter(w.lower() for w in LEAK_WORDS.findall(text))
