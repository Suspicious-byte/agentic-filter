"""The auditor's prompt (BUILD_SPEC §8.2), versioned, and its verdict parser.

The request carries the cleaned source and nothing else about the function:
no fid, name, file, dataset, CWE or label.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

# v2 widened v1's buffer-only steps: the evaluated vulnerabilities go well
# beyond bounds errors (use-after-free, NULL dereference, integer overflow,
# information leaks, missing validation).
VERSION = "v2"

SYSTEM = "You are a security auditor reviewing a single C or C++ function for vulnerabilities."

USER = """Audit the function below for security vulnerabilities of any kind. Reason step by step:

1. Identify the operations that could be unsafe: memory allocation, release and access
   (buffers, pointers, indices), arithmetic that feeds sizes or indices, and the handling
   of input, resources, errors and sensitive data.
2. For each one, trace where its data, sizes and indices come from.
3. State whether each is guarded: bounds and length checks, integer ranges, null and
   lifetime checks, validation, error handling.
4. Then commit to a verdict.

The last line of your answer must be exactly one of:
VERDICT: VULNERABLE
VERDICT: SAFE

```
{source}
```"""

REPAIR = (
    "Your answer did not end with the required line. Reply with exactly one "
    "line: VERDICT: VULNERABLE or VERDICT: SAFE"
)

VULNERABLE, SAFE, UNPARSEABLE = "VULNERABLE", "SAFE", "unparseable"
_VERDICT = re.compile(r"VERDICT: (VULNERABLE|SAFE)")

Messages = list[dict[str, str]]


def messages(source: str) -> Messages:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER.format(source=source)},
    ]


def repair(first: Messages, answer: str) -> Messages:
    """The one formatting repair: the first exchange, then the reminder."""
    return [*first, {"role": "assistant", "content": answer}, {"role": "user", "content": REPAIR}]


def parse(answer: str) -> str | None:
    """The verdict on the last non-blank line, or None. Only that line counts:
    reasoning that leans the other way does not override it."""
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    if not lines:
        return None
    m = _VERDICT.fullmatch(lines[-1])
    return m.group(1) if m else None


def protocol() -> str:
    """Identity of the whole prompt protocol, the repair message included; read
    at call time so that any edit to it changes every request's identity."""
    blob = json.dumps([VERSION, SYSTEM, USER, REPAIR])
    return hashlib.sha256(blob.encode()).hexdigest()


def digest(request: Messages, settings: dict[str, Any]) -> str:
    """Identity of a rendered request: its messages, model and generation
    settings. A cached verdict is reused only for the same digest."""
    blob = json.dumps({"messages": request, "settings": settings}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()
