"""G1: flat token scan of the source against configs/risky_tokens.yaml (§7.1).

Score = 1 - exp(-sum of the weights of every matched occurrence), optionally
with the sum divided by the function's line count. Nothing here is fitted.
The sum is exact: in floats, strcpy (0.9) and memcpy plus one `[` (0.7 + 0.2)
come out a rounding error apart, and the threshold sweep would split the tie.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import yaml

from agentic_filter.gates.base import Sample

_SPLICE = re.compile(r"\\\r?\n")
_IDENT = re.compile(r"[A-Za-z_]\w*")
# A pp-number: it swallows digit separators (1'000) and exponent signs, so a
# separator is never read as the start of a character literal.
_NUMBER = re.compile(r"\.?\d(?:[eEpP][+-]|'[0-9A-Za-z_]|[\w.])*")
_RAW_DELIM = re.compile(r"([^()\\\s]{0,16})\(")
_RAW_PREFIX = frozenset({"R", "u8R", "uR", "UR", "LR"})
_LITERAL_PREFIX = frozenset({"u8", "u", "U", "L"})

# What must follow a C++ keyword for it to be the operator. C code names
# variables `new` (`struct sctp_association *new`, `new->c`): read as a keyword,
# that fires about 1,080 times in the corpus.
_OPERATOR_NEXT = {
    "new": lambda t: t in ("(", "::") or bool(_IDENT.fullmatch(t)),
    "delete": lambda t: t in ("(", "::", "[", "*") or bool(_IDENT.fullmatch(t)),
}
INDEX = "["


def tokens(src: str) -> list[str]:
    """Identifiers and punctuators outside comments and literals.

    Lines are spliced first, as the compiler does, so a // comment ending in a
    backslash swallows the next line. Raw strings end at their own delimiter.
    A string or character literal that is not closed ends at the line's end.
    """
    s = _SPLICE.sub("", src)
    out: list[str] = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
            continue
        two = s[i : i + 2]
        if two == "//":
            j = s.find("\n", i)
            i = n if j < 0 else j
            continue
        if two == "/*":
            j = s.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        m = _IDENT.match(s, i)
        if m:
            word, j = m.group(), m.end()
            if j < n and s[j] == '"' and word in _RAW_PREFIX:
                i = _raw_end(s, j)
            elif j < n and s[j] in "\"'" and word in _LITERAL_PREFIX:
                i = _quoted_end(s, j)
            else:
                out.append(word)
                i = j
            continue
        m = _NUMBER.match(s, i)
        if m:
            i = m.end()
            continue
        if c in "\"'":
            i = _quoted_end(s, i)
            continue
        if two in ("::", "->"):
            out.append(two)
            i += 2
            continue
        out.append(c)
        i += 1
    return out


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


class TokenScan:
    name = "g1"

    def __init__(self, vocab: Path, length_normalised: bool):
        v = yaml.safe_load(vocab.read_text())
        self.weights = {t: Fraction(str(w)) for t, w in {**v["tokens"], INDEX: v["index"]}.items()}
        if set(v["operators"]) != set(_OPERATOR_NEXT):
            raise ValueError(
                f"keywords {sorted(v['operators'])} in {vocab}, rules for {sorted(_OPERATOR_NEXT)}"
            )
        self.length_normalised = length_normalised

    def fit(self, train: list[Sample], val: list[Sample]) -> None:
        pass

    def matches(self, source: str) -> Counter[str]:
        toks = tokens(source)
        found: Counter[str] = Counter()
        for i, t in enumerate(toks):
            if t not in self.weights:
                continue
            if t in _OPERATOR_NEXT:
                prev = toks[i - 1] if i else ""
                nxt = toks[i + 1] if i + 1 < len(toks) else ""
                if prev in (".", "->") or not _OPERATOR_NEXT[t](nxt):
                    continue
            found[t] += 1
        return found

    def score(self, sample: Sample) -> float:
        total = sum(
            (self.weights[t] * k for t, k in self.matches(sample.record.source).items()),
            Fraction(0),
        )
        if self.length_normalised:
            total /= sample.record.loc
        return 1.0 - math.exp(-float(total))
