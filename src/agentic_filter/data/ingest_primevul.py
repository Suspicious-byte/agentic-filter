"""PrimeVul -> canonical records (BUILD_SPEC §5.2).

PrimeVul is already function-level, so there is nothing to extract; this maps its
fields onto the canonical schema. Its own train/valid/test files are read as one
corpus because §5.3 requires our own dedup and grouped split across all sources.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from agentic_filter.data.cfunc import functions, lex
from agentic_filter.data.records import RAW, Ingest, Record

log = logging.getLogger(__name__)

_REQUIRED = ("func", "target", "project", "commit_id")


def ingest(max_loc: int, root: Path | None = None) -> Ingest:
    root = root or RAW / "primevul"
    if not root.is_dir():
        raise FileNotFoundError(
            f"{root} not found. Download the PrimeVul release from "
            f"https://github.com/DLVulDet/PrimeVul and place its jsonl files there, "
            f"so that {root}/primevul_train.jsonl exists."
        )
    # The *_paired files are a subset of the main ones, re-emitted as vulnerable
    # and fixed pairs. Reading both would double-count before dedup ever sees them.
    paths = sorted(p for p in root.glob("*.jsonl") if not p.stem.endswith("_paired"))
    if not paths:
        raise FileNotFoundError(f"no non-paired .jsonl files under {root}")

    out = Ingest()
    unnamed = 0
    for path in paths:
        before = len(out.records)
        with path.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                unnamed += _ingest_line(json.loads(line), path, lineno, max_loc, out)
        log.info("primevul: %s -> %d functions", path.name, len(out.records) - before)

    if unnamed:
        log.info("primevul: %d functions with no resolvable name", unnamed)
    return out


def _ingest_line(rec: dict, path: Path, lineno: int, max_loc: int, out: Ingest) -> int:
    missing = [k for k in _REQUIRED if k not in rec]
    if missing:
        raise KeyError(f"{path.name}:{lineno} missing {missing}; keys present: {sorted(rec)}")

    src = rec["func"]
    if not src.strip():
        out.excluded["empty_source"] += 1
        return 0
    if src.count("\n") + 1 > max_loc:
        out.excluded["over_max_loc"] += 1
        return 0
    if lex(src).unterminated_comment:
        out.excluded["unterminated_comment"] += 1
        return 0
    label = int(rec["target"])
    if label not in (0, 1):
        out.excluded["label_not_binary"] += 1
        return 0

    project = rec["project"] or None
    group = project or rec["commit_id"]
    if not group:
        out.excluded["ungroupable"] += 1
        return 0

    found = functions(src)
    out.records.append(
        Record(
            source=src,
            label=label,
            dataset="primevul",
            cwe=_cwe(rec.get("cwe")),
            project=project,
            commit=rec["commit_id"] or None,
            func_name=found[0].name if found else None,
            group=group,
        )
    )
    return 0 if found else 1


def _cwe(value: object) -> str | None:
    if isinstance(value, list):
        value = value[0] if value else None
    return str(value) if value else None
