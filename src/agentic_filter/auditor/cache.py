"""The verdict cache and the spend ledger (BUILD_SPEC §8.3).

One record per function under cache/llm/{provider}__{model}/{prompt_version}/.
A record is written once and never replaced, and nothing in this package
deletes one. A record made from another rendered request than the one asked
for now is refused, never reused.

The ledger is an append-only log of every request, written before the request
is sent and settled after. It outlives the process, so the ceilings count what
earlier and interrupted runs spent; a request that never settled counts at its
reservation, since it may have been charged.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentic_filter.config import WORKDIR

CACHE = WORKDIR / "cache" / "llm"
LEDGER = "ledger.jsonl"
LOCK = ".lock"


class IncompatibleCache(Exception):
    pass


def now() -> str:
    return f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%S.%fZ}"


def namespace(provider: str, model: str, prompt_version: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    return CACHE / f"{provider}__{safe}" / prompt_version


class Cache:
    def __init__(self, root: Path):
        self.root = root

    def _path(self, fid: str) -> Path:
        return self.root / f"{fid}.json"

    def get(self, fid: str, digest: str) -> dict[str, Any] | None:
        path = self._path(fid)
        if not path.exists():
            return None
        record = json.loads(path.read_text())
        if record["request_digest"] != digest:
            raise IncompatibleCache(
                f"{path} was audited from another request; a changed prompt, cleaner "
                "or setting needs a new prompt_version"
            )
        return record

    def put(self, record: dict[str, Any]) -> None:
        """Write once. Callers hold the namespace lock, so the check cannot race."""
        path = self._path(record["fid"])
        if path.exists():
            raise FileExistsError(f"{path} exists; a cached verdict is never replaced")
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
        tmp.rename(path)


class Ledger:
    """Every request, as `reserve` before it is sent and `settle` after. A
    settled answer is kept with its request's digest, so a function stopped
    between its first answer and its repair, or before its record was written,
    resumes from what it already has instead of asking again."""

    def __init__(self, root: Path):
        self.path = root / LEDGER
        self.reserved: dict[str, float] = {}
        self.settled: dict[str, float] = {}
        self.outcome: dict[str, str] = {}
        self._meta: dict[str, tuple[str, str, int]] = {}
        self.answers: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
        self.failures: Counter[tuple[str, str, int]] = Counter()
        # A final line cut short by a crash, and whether the file lacks its
        # last newline: both are mended by the next append, never rewritten.
        self._torn: int | None = None
        self._open_line = False
        if self.path.exists():
            self._load(self.path.read_text())

    def _load(self, text: str) -> None:
        lines = text.split("\n")
        whole = text.endswith("\n")
        if whole:
            lines.pop()
        for i, line in enumerate(lines):
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                if i == len(lines) - 1 and not whole:
                    # Cut short while being written: if a reservation, the
                    # request was never sent; if a settlement, the request
                    # counts at its reservation.
                    self._torn = i
                    continue
                if i + 1 < len(lines) and _marks(lines[i + 1], i):
                    continue
                raise ValueError(f"{self.path}: corrupt line {i + 1}") from None
            if e["event"] == "reserve":
                self.reserved[e["id"]] = e["usd"]
                self._meta[e["id"]] = (e["fid"], e["digest"], e["attempt"])
            elif e["event"] == "settle":
                self._settle(e)
        self._open_line = bool(text) and not whole and self._torn is None

    def _settle(self, e: dict[str, Any]) -> None:
        rid = e["id"]
        self.settled[rid] = e["usd"]
        self.outcome[rid] = e["outcome"]
        fid, digest, attempt = self._meta[rid]
        if e["outcome"] == "ok":
            self.answers.setdefault((fid, digest), {}).setdefault(attempt, e["answer"])
        elif e["outcome"].startswith("transport"):
            self.failures[(fid, digest, attempt)] += 1

    @property
    def requests(self) -> int:
        return len(self.reserved)

    @property
    def unsettled(self) -> int:
        return len(self.reserved.keys() - self.settled.keys())

    @property
    def spent(self) -> float:
        """Settled cost, plus the reservation of every request that never settled."""
        return sum(self.settled.get(i, usd) for i, usd in self.reserved.items())

    def summary(self) -> dict[str, Any]:
        """Requests and spend by what is known of them: a confirmed charge from
        the provider's own token counts, a refusal, or an unknown outcome (a
        transport failure or no settlement) counted at its reservation."""
        ok = [i for i, o in self.outcome.items() if o == "ok"]
        transport = [i for i, o in self.outcome.items() if o.startswith("transport")]
        unsettled = self.reserved.keys() - self.settled.keys()
        return {
            "requests": self.requests,
            "answered": len(ok),
            "refused": sum(o.startswith("refused") for o in self.outcome.values()),
            "transport_failures": len(transport),
            "unsettled": len(unsettled),
            "confirmed_usd": sum(self.settled[i] for i in ok),
            "unknown_outcome_usd": sum(self.settled[i] for i in transport)
            + sum(self.reserved[i] for i in unsettled),
        }

    def _append(self, event: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            if self._torn is not None:
                f.write("\n" + json.dumps({"event": "torn", "line": self._torn}) + "\n")
                self._torn = None
            elif self._open_line:
                f.write("\n")
                self._open_line = False
            f.write(json.dumps(event) + "\n")
            f.flush()
            # On disk before the request goes out, so a crash cannot hide it.
            os.fsync(f.fileno())

    def reserve(self, fid: str, attempt: int, usd: float, digest: str) -> str:
        rid = uuid.uuid4().hex
        self._append(
            {
                "event": "reserve",
                "id": rid,
                "fid": fid,
                "digest": digest,
                "attempt": attempt,
                "usd": usd,
                "at": now(),
            }
        )
        self.reserved[rid] = usd
        self._meta[rid] = (fid, digest, attempt)
        return rid

    def settle(
        self, rid: str, usd: float, outcome: str, answer: dict[str, Any] | None = None
    ) -> None:
        event = {"event": "settle", "id": rid, "usd": usd, "outcome": outcome, "at": now()}
        if answer is not None:
            event["answer"] = answer
        self._append(event)
        self._settle(event)


def _marks(line: str, i: int) -> bool:
    """Whether `line` is the marker a later append left for torn line `i`."""
    try:
        e = json.loads(line)
    except json.JSONDecodeError:
        return False
    return e.get("event") == "torn" and e.get("line") == i
