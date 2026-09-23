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
_WS = re.compile(r"\s+")


@dataclass(slots=True)
class Function:
    name: str
    text: str
    start_line: int


@dataclass(slots=True)
class Lexed:
    masked: str
    literals: list[tuple[int, int]]
    # Offset of the newline that ends each // comment.
    comment_ends: list[int]
    # A /* with no */ after it. No compiler accepts that, so the source is not
    # the function it claims to be: PrimeVul has diff splices where the rest of
    # a body, closing brace included, ends up inside a comment.
    unterminated_comment: bool = False


def lex(src: str) -> Lexed:
    """One pass over the source: comments and literal contents blanked, with
    offsets and newlines preserved, plus where the literals and line comments are.
    """
    out = list(src)
    literals: list[tuple[int, int]] = []
    comment_ends: list[int] = []
    unterminated = False
    i, n = 0, len(src)
    while i < n:
        two = src[i : i + 2]
        if two == "//":
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            if i < n:
                comment_ends.append(i)
        elif two == "/*":
            end = src.find("*/", i + 2)
            unterminated = unterminated or end < 0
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
            literals.append((i + 1, min(j, n)))
            for k in range(i + 1, min(j, n)):
                if src[k] != "\n":
                    out[k] = " "
            i = min(j, n) + 1
        else:
            i += 1
    return Lexed("".join(out), literals, comment_ends, unterminated)


def mask(src: str) -> str:
    """Blank comment and literal contents, preserving offsets and newlines.

    Brace matching over raw source is wrong: a brace inside a string or a comment
    closes the function early and the body is silently truncated.
    """
    return lex(src).masked


def literal_spans(src: str) -> list[tuple[int, int]]:
    """(start, end) of each string/char literal's contents, comments excluded.

    Dedup has to compare literal contents -- a fix that shortens a copied string
    is a different function -- while still not renaming the words inside them.
    """
    return lex(src).literals


def directive_ends(masked: str) -> set[int]:
    """Offset of the newline that ends each preprocessor directive.

    Taken over masked text, so a `#` inside a literal or a comment does not open
    a directive. A trailing backslash continues the directive onto the next line.
    """
    ends: set[int] = set()
    pos = 0
    in_directive = False
    for line in masked.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        if not in_directive and body.lstrip().startswith("#"):
            in_directive = True
        if in_directive and not body.rstrip(" \t").endswith("\\"):
            in_directive = False
            if line.endswith("\n"):
                ends.add(pos + len(line) - 1)
        pos += len(line)
    return ends


def collapse(text: str, lo: int, hi: int, keep: set[int]) -> str:
    """Whitespace runs in text[lo:hi] to one space -- or to a newline where the
    run holds a newline that ends a line comment or a directive, because there
    the line break is syntax: removing it moves the next line inside.
    """
    out: list[str] = []
    pos = lo
    for m in _WS.finditer(text, lo, hi):
        out.append(text[pos : m.start()])
        run = range(m.start(), m.end())
        out.append("\n" if any(i in keep for i in run if text[i] == "\n") else " ")
        pos = m.end()
    out.append(text[pos:hi])
    return "".join(out)


# Juliet's C++ testcases wrap every function in `namespace CWE121_... { }`.
# Skipping such a block loses the whole file, so these are descended into.
# Matched against masked text, where a literal's contents are already blanked,
# so extern "C" reads as extern " ".
_TRANSPARENT = re.compile(r'^(?:namespace\b[^{]*|extern\s*"[^"]*")$')


def functions(src: str) -> list[Function]:
    """Top-level function definitions, in source order."""
    m = mask(src)
    found: list[Function] = []
    _scan(src, m, 0, len(m), found)
    return found


def _scan(src: str, m: str, lo: int, hi: int, found: list[Function]) -> None:
    anchor = lo
    i = lo
    while i < hi:
        if m[i] == ";":
            anchor = i + 1
            i += 1
        elif m[i] == "{":
            end = _match_brace(m, i)
            if end is None or end >= hi:
                break  # unbalanced from here on, so nothing later can be trusted
            hit = _signature(m, anchor, i)
            if hit:
                name, start = hit
                found.append(Function(name, src[start : end + 1], src.count("\n", 0, start) + 1))
            elif _TRANSPARENT.match(_head(m, anchor, i)[0].strip()):
                _scan(src, m, i + 1, end, found)
            anchor = i = end + 1
        else:
            i += 1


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


def _head(m: str, anchor: int, brace: int) -> tuple[str, int]:
    """The text introducing the block at `brace`, minus the preprocessor lines.

    Those sit between functions (#endif /* OMITBAD */) and a multi-line
    signature must still start after the last of them.
    """
    head = m[anchor:brace]
    cut = 0
    for line in head.splitlines(keepends=True):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            break
        cut += len(line)
    return head[cut:], cut


def _signature(m: str, anchor: int, brace: int) -> tuple[str, int] | None:
    """(function name, offset of the signature) for the block opening at `brace`."""
    sig, cut = _head(m, anchor, brace)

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


def squeeze(src: str) -> str:
    """Whitespace-normalised source for the fid: runs collapsed, literal contents
    left byte for byte, and the line break that ends a line comment or a
    directive kept.

    "a b" and "a     b" are different buffers -- one fits where the other
    overflows. And `x = 1; // limit` followed by `n = 100;` on the next line is a
    different function from `n = 100;` sitting inside the comment.
    """
    lexed = lex(src)
    keep = set(lexed.comment_ends) | directive_ends(lexed.masked)
    out: list[str] = []
    pos = 0
    for start, end in lexed.literals:
        out.append(collapse(src, pos, start, keep))
        out.append(src[start:end])
        pos = end
    out.append(collapse(src, pos, len(src), keep))
    return "".join(out).strip()
