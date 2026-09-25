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
    def __init__(self, root: Path):
        self.path = root / LEDGER
        self.reserved: dict[str, float] = {}
        self.settled: dict[str, float] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                e = json.loads(line)
                if e["event"] == "reserve":
                    self.reserved[e["id"]] = e["usd"]
                else:
                    self.settled[e["id"]] = e["usd"]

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

    def _append(self, event: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
            f.flush()
            # On disk before the request goes out, so a crash cannot hide it.
            os.fsync(f.fileno())

    def reserve(self, fid: str, attempt: int, usd: float) -> str:
        rid = uuid.uuid4().hex
        self._append(
            {"event": "reserve", "id": rid, "fid": fid, "attempt": attempt, "usd": usd, "at": now()}
        )
        self.reserved[rid] = usd
        return rid

    def settle(self, rid: str, usd: float, outcome: str) -> None:
        self._append({"event": "settle", "id": rid, "usd": usd, "outcome": outcome, "at": now()})
        self.settled[rid] = usd
