"""C/C++ source scanning: comment masking and top-level function extraction.

BUILD_SPEC §3 fixes the dependency set and it contains no C parser, so this is a
brace matcher. That is adequate here because both sources are narrow: Juliet is
machine-generated and uniform, and PrimeVul records are already one function each.
Anything the matcher cannot resolve is returned as nothing and counted by the
caller, never guessed at.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TRAILING = frozenset({"const", "noexcept", "override", "final", "volatile"})
_KEYWORDS = frozenset(
    {"if", "while", "for", "switch", "do", "else", "return", "sizeof", "catch", "typedef"}
)
_TRAILING_WORD = re.compile(r"([A-Za-z_]\w*)$")


@dataclass(slots=True)
class Function:
    name: str
    text: str
    start_line: int


def mask(src: str) -> str:
    """Blank comment and literal contents, preserving offsets and newlines.

    Brace matching over raw source is wrong: a brace inside a string or a comment
    closes the function early and the body is silently truncated.
    """
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        two = src[i : i + 2]
        if two == "//":
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
        elif two == "/*":
            end = src.find("*/", i + 2)
            end = n if end < 0 else end + 2
            for j in range(i, end):
                if src[j] != "\n":
                    out[j] = " "
            i = end
        elif src[i] in "\"'":
            q = src[i]
            j = i + 1
            while j < n and src[j] != q:
                j += 2 if src[j] == "\\" else 1
            for k in range(i + 1, min(j, n)):
                if src[k] != "\n":
                    out[k] = " "
            i = min(j, n) + 1
        else:
            i += 1
    return "".join(out)


def functions(src: str) -> list[Function]:
    """Top-level function definitions, in source order."""
    m = mask(src)
    found: list[Function] = []
    anchor = 0
    i, n = 0, len(m)
    while i < n:
        if m[i] == ";":
            anchor = i + 1
            i += 1
        elif m[i] == "{":
            end = _match_brace(m, i)
            if end is None:
                break  # unbalanced from here on, so nothing later can be trusted
            hit = _signature(m, anchor, i)
            if hit:
                name, start = hit
                found.append(Function(name, src[start : end + 1], src.count("\n", 0, start) + 1))
            anchor = i = end + 1
        else:
            i += 1
    return found


def _match_brace(m: str, open_at: int) -> int | None:
    depth = 0
    for i in range(open_at, len(m)):
        if m[i] == "{":
            depth += 1
        elif m[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def _signature(m: str, anchor: int, brace: int) -> tuple[str, int] | None:
    """(function name, offset of the signature) for the block opening at `brace`."""
    head = m[anchor:brace]

    # Preprocessor lines sit between functions (#endif /* OMITBAD */), and a
    # multi-line signature must still start after the last of them.
    cut = 0
    for line in head.splitlines(keepends=True):
        s = line.strip()
        if s and not s.startswith("#"):
            break
        cut += len(line)
    sig = head[cut:]

    s = sig.rstrip()
    while (w := _TRAILING_WORD.search(s)) and w.group(1) in _TRAILING:
        s = s[: w.start()].rstrip()
    # struct/union/enum/namespace/class bodies and array initialisers all fail
    # here, which is why they need no explicit rejection list.
    if not s.endswith(")"):
        return None
    open_paren = _match_paren_back(s)
    if open_paren is None:
        return None
    w = _TRAILING_WORD.search(s[:open_paren].rstrip())
    if not w or w.group(1) in _KEYWORDS:
        return None
    return w.group(1), anchor + cut + (len(sig) - len(sig.lstrip()))


def _match_paren_back(s: str) -> int | None:
    depth = 0
    for i in range(len(s) - 1, -1, -1):
        if s[i] == ")":
            depth += 1
        elif s[i] == "(":
            depth -= 1
            if depth == 0:
                return i
    return None
