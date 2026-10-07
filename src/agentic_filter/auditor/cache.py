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


TREES = ("", "dev", "confirm")


def namespace(provider: str, model: str, prompt_version: str, tree: str = "") -> Path:
    """Where a provider, model and prompt keep their verdicts. The evaluation
    reads the main tree only; prompt development on train ("dev") and its one
    confirmation on fresh train functions ("confirm") have trees of their own."""
    if tree not in TREES:
        raise ValueError(f"unknown cache tree {tree!r}")
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    return CACHE / tree / f"{provider}__{safe}" / prompt_version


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
        with tmp.open("w", encoding="utf-8") as f:
            f.write(json.dumps(record, indent=1))
            f.flush()
            # On disk before it takes its name: a record is never replaced, so
            # one a crash left empty could not be mended.
            os.fsync(f.fileno())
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
        # Every request digest a function was ever sent under.
        self.digests: dict[str, set[str]] = {}
        # Lines at the end cut short by a crash (a repair can be cut short in
        # turn), and whether the file lacks its last newline: both are mended
        # by the next append, never rewritten.
        self._torn: list[int] = []
        self._open_line = False
        if self.path.exists():
            self._load(self.path.read_text())

    def _load(self, text: str) -> None:
        lines = text.split("\n")
        whole = text.endswith("\n")
        if whole:
            lines.pop()
        events = [_parse(line) for line in lines]
        marked = {i for e in events if e and e["event"] == "torn" for i in e["lines"]}
        # Broken lines at the end were cut short while being written, a repair
        # of them included, whether or not a newline got out after them: a
        # reservation among them was never sent, a settlement leaves its
        # request at its reservation, a marker is written again.
        tail = []
        k = len(lines) - 1
        while k >= 0 and events[k] is None and k not in marked:
            tail.append(k)
            k -= 1
        for i, e in enumerate(events):
            if e is None:
                if i in marked or i in tail:
                    continue
                raise ValueError(f"{self.path}: corrupt line {i + 1}")
            if e["event"] == "reserve":
                self.reserved[e["id"]] = e["usd"]
                self._meta[e["id"]] = (e["fid"], e["digest"], e["attempt"])
                self.digests.setdefault(e["fid"], set()).add(e["digest"])
            elif e["event"] == "settle":
                self._settle(e)
        self._torn = sorted(tail)
        self._open_line = bool(text) and not whole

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

    def by_fid(self) -> dict[str, dict[str, float]]:
        """Requests and spend per function, each split into confirmed charges
        and the reservations of requests whose outcome is unknown."""
        out: dict[str, dict[str, float]] = {}
        for rid, usd in self.reserved.items():
            fid = self._meta[rid][0]
            row = out.setdefault(fid, {"requests": 0, "confirmed_usd": 0.0, "unknown_usd": 0.0})
            row["requests"] += 1
            outcome = self.outcome.get(rid)
            if outcome == "ok":
                row["confirmed_usd"] += self.settled[rid]
            elif outcome is None or outcome.startswith("transport"):
                row["unknown_usd"] += self.settled.get(rid, usd)
        return out

    def summary(self) -> dict[str, Any]:
        """Requests and spend by what is known of them: a confirmed charge from
        the provider's own token counts, a refusal, or an unknown outcome (a
        transport failure or no settlement) counted at its reservation."""
        ok = [i for i, o in self.outcome.items() if o == "ok"]
        transport = [i for i, o in self.outcome.items() if o.startswith("transport")]
        unsettled = self.reserved.keys() - self.settled.keys()
        # The provider's own figure for each answer that came with one.
        reported = [
            a["reported_cost_usd"]
            for attempts in self.answers.values()
            for a in attempts.values()
            if a.get("reported_cost_usd") is not None
        ]
        return {
            "requests": self.requests,
            "answered": len(ok),
            "refused": sum(o.startswith("refused") for o in self.outcome.values()),
            "transport_failures": len(transport),
            "unsettled": len(unsettled),
            "confirmed_usd": sum(self.settled[i] for i in ok),
            "unknown_outcome_usd": sum(self.settled[i] for i in transport)
            + sum(self.reserved[i] for i in unsettled),
            "reported_usd": sum(reported),
            "reported_answers": len(reported),
        }

    def _append(self, event: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            if self._open_line:
                f.write("\n")
                self._open_line = False
            if self._torn:
                f.write(json.dumps({"event": "torn", "lines": self._torn}) + "\n")
                self._torn = []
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
        self.digests.setdefault(fid, set()).add(digest)
        return rid

    def settle(
        self, rid: str, usd: float, outcome: str, answer: dict[str, Any] | None = None
    ) -> None:
        event = {"event": "settle", "id": rid, "usd": usd, "outcome": outcome, "at": now()}
        if answer is not None:
            event["answer"] = answer
        self._append(event)
        self._settle(event)


def _parse(line: str) -> dict[str, Any] | None:
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None
