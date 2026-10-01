"""The auditor's prompts (BUILD_SPEC §8.2), versioned, and the verdict parser.

The request carries the cleaned source and nothing else about the function:
no fid, name, file, dataset, CWE or label. The config's prompt_version picks
the prompt; a version's text never changes once it has been sent.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

VULNERABLE, SAFE, UNPARSEABLE = "VULNERABLE", "SAFE", "unparseable"
_VERDICT = re.compile(r"VERDICT: (VULNERABLE|SAFE)")

Messages = list[dict[str, str]]


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    repair: str


_LAST_LINE = """The last line of your answer must be exactly one of:
VERDICT: VULNERABLE
VERDICT: SAFE

```
{source}
```"""

_REPAIR = (
    "Your answer did not end with the required line. Reply with exactly one "
    "line: VERDICT: VULNERABLE or VERDICT: SAFE"
)

PROMPTS = {
    # v1, buffer-only steps, was never sent. v2 widened them: the evaluated
    # vulnerabilities go well beyond bounds errors.
    "v2": Prompt(
        system=(
            "You are a security auditor reviewing a single C or C++ function for vulnerabilities."
        ),
        user="Audit the function below for security vulnerabilities of any kind. "
        """Reason step by step:

1. Identify the operations that could be unsafe: memory allocation, release and access
   (buffers, pointers, indices), arithmetic that feeds sizes or indices, and the handling
   of input, resources, errors and sensitive data.
2. For each one, trace where its data, sizes and indices come from.
3. State whether each is guarded: bounds and length checks, integer ranges, null and
   lifetime checks, validation, error handling.
4. Then commit to a verdict.

""" + _LAST_LINE,
        repair=_REPAIR,
    ),
    # v3: a pilot of v2 on 40 random val/test functions called 39 vulnerable,
    # against about 9% that are. v3 asks for a concrete defect before a
    # VULNERABLE verdict; it is judged on train functions only.
    "v3": Prompt(
        system=(
            "You are a careful security auditor. You review a single C or C++ function "
            "and decide whether it contains a real, exploitable vulnerability."
        ),
        user="""Decide whether the function below contains a real security vulnerability.

Most functions are not vulnerable. Answer VULNERABLE only if you can name the specific
line and the condition under which it misbehaves: an out-of-bounds or use-after-free
access, a null pointer dereference, an integer overflow that corrupts a size or index,
a leak of uninitialised or sensitive data, or untrusted input reaching a sensitive
operation without a check. The mere presence of a risky call, or a problem that would
need the function's callers to break its evident assumptions, is not enough.

Reason step by step:

1. List the operations that could be unsafe.
2. For each one, trace where its data, sizes and indices come from, and find the check
   that guards it, if there is one.
3. Name the line and the input or path that would trigger a defect, or state that
   there is none.
4. Then commit to a verdict.

"""
        + _LAST_LINE,
        repair=_REPAIR,
    ),
    # v4: v3 with one idea changed. v3 does not count a defect that needs the
    # callers to break the function's assumptions, which may excuse the missing
    # checks real fixes add; v4 treats parameters as untrusted instead.
    "v4": Prompt(
        system=(
            "You are a careful security auditor. You review a single C or C++ function "
            "and decide whether it contains a real, exploitable vulnerability."
        ),
        user="""Decide whether the function below contains a real security vulnerability.

Most functions are not vulnerable. Answer VULNERABLE only if you can name the specific
line and the condition under which it misbehaves: an out-of-bounds or use-after-free
access, a null pointer dereference, an integer overflow that corrupts a size or index,
a leak of uninitialised or sensitive data, or untrusted input reaching a sensitive
operation without a check. Treat the function's parameters and any data it reads as
untrusted unless the function itself checks them. The mere presence of a risky call
is not enough.

Reason step by step:

1. List the operations that could be unsafe.
2. For each one, trace where its data, sizes and indices come from, and find the check
   that guards it, if there is one.
3. Name the line and the input or path that would trigger a defect, or state that
   there is none.
4. Then commit to a verdict.

"""
        + _LAST_LINE,
        repair=_REPAIR,
    ),
}


def get(version: str) -> Prompt:
    if version not in PROMPTS:
        raise ValueError(f"unknown prompt_version {version!r}; known: {sorted(PROMPTS)}")
    return PROMPTS[version]


def messages(source: str, version: str) -> Messages:
    p = get(version)
    return [
        {"role": "system", "content": p.system},
        {"role": "user", "content": p.user.format(source=source)},
    ]


def repair(first: Messages, answer: str, version: str) -> Messages:
    """The one formatting repair: the first exchange, then the reminder."""
    return [
        *first,
        {"role": "assistant", "content": answer},
        {"role": "user", "content": get(version).repair},
    ]


def parse(answer: str) -> str | None:
    """The verdict on the last non-blank line, or None. Only that line counts:
    reasoning that leans the other way does not override it."""
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    if not lines:
        return None
    m = _VERDICT.fullmatch(lines[-1])
    return m.group(1) if m else None


def protocol(version: str) -> str:
    """Identity of a version's whole prompt protocol, the repair message
    included; read at call time so that any edit changes every request's
    identity."""
    p = get(version)
    blob = json.dumps([version, p.system, p.user, p.repair])
    return hashlib.sha256(blob.encode()).hexdigest()


def digest(request: Messages, settings: dict[str, Any]) -> str:
    """Identity of a rendered request: its messages, model and generation
    settings. A cached verdict is reused only for the same digest."""
    blob = json.dumps({"messages": request, "settings": settings}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()
