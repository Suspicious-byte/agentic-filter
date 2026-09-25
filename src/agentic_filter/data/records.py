"""The canonical function record (BUILD_SPEC §5.1) and the files it lives in."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agentic_filter.config import ROOT, WORKDIR
from agentic_filter.data.cfunc import squeeze

RAW = ROOT / "data" / "raw"
PROCESSED = WORKDIR / "data" / "processed"
# Ingest output, before dedup and caps. Kept so a re-split with a different seed
# does not mean re-reading the archives.
FUNCTIONS_ALL_JSONL = PROCESSED / "functions_all.jsonl"
# The corpus every later stage reads (§5.1).
FUNCTIONS_JSONL = PROCESSED / "functions.jsonl"
SPLITS_JSON = PROCESSED / "splits.json"


def compute_fid(source: str) -> str:
    return hashlib.sha256(squeeze(source).encode()).hexdigest()[:16]


@dataclass(slots=True)
class Record:
    """Field order is the §5.1 schema order; jsonl keys follow it."""

    source: str = ""
    label: int = 0
    dataset: str = ""
    cwe: str | None = None
    project: str | None = None
    commit: str | None = None
    func_name: str | None = None
    # Leakage-control key, not in the §5.1 schema: `project` for real-CVE data,
    # testcase family for Juliet, which has no project. Set at ingest because the
    # Juliet family exists only in the filename.
    group: str = ""
    fid: str = ""
    loc: int = 0
    split: str | None = None

    def __post_init__(self) -> None:
        if not self.fid:
            self.fid = compute_fid(self.source)
        if not self.loc:
            self.loc = self.source.count("\n") + 1


def write_jsonl(path: Path, records: Iterable[Record]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(asdict(r)) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[Record]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, run 'af data ingest' first")
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            yield Record(**json.loads(line))


def fmt_counts(counts: Counter[str]) -> str:
    """Counter as `4812 ok, 193 parse_error` for a one-line log."""
    return ", ".join(f"{v} {k}" for k, v in counts.most_common()) or "nothing"


@dataclass
class Ingest:
    """One source's output plus the exclusions the paper has to report."""

    records: list[Record] = field(default_factory=list)
    excluded: Counter[str] = field(default_factory=Counter)
