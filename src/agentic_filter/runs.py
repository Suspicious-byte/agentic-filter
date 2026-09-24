"""Run provenance (BUILD_SPEC §9.3).

A run's manifest fixes what every stage in it was computed from: corpus, splits
and graph build, by content. A stage adding to an existing run is refused if
any of those moved, and records its own commit, config and outputs, so scores
from two different graph builds can never sit in one run.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

from agentic_filter.config import ROOT, Config, git_sha
from agentic_filter.data.records import FUNCTIONS_JSONL, SPLITS_JSON, Record

MANIFEST = "manifest.json"
COHORT = "cohort.json"
_PACKAGES = ("torch", "torch_geometric", "numpy", "pandas", "pyarrow", "pydantic")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inputs(build: dict[str, Any]) -> dict[str, str]:
    """What a run's results depend on, by content; `build` is the graph build's manifest."""
    return {
        "corpus_sha256": sha256(FUNCTIONS_JSONL),
        "splits_sha256": sha256(SPLITS_JSON),
        "feature_version": build["feature_version"],
        "graph_build_key": build["build_key"],
        "graph_content_digest": build["content_digest"],
    }


def _dirty() -> bool:
    r = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
    )
    return bool(r.stdout.strip())


def _write(path: Path, obj: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _now() -> str:
    return f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"


def open_run(cfg: Config, reuse: bool, run_inputs: dict[str, str]) -> dict[str, Any]:
    """Create the run, or, with `reuse`, check an existing one was computed from
    the same inputs."""
    path = cfg.run_dir / MANIFEST
    if reuse:
        if not path.exists():
            raise FileNotFoundError(f"run {cfg.run_id}: no {MANIFEST} to add to")
        manifest = json.loads(path.read_text())
        moved = sorted(
            k
            for k in set(run_inputs) | set(manifest["inputs"])
            if run_inputs.get(k) != manifest["inputs"].get(k)
        )
        if moved:
            raise ValueError(f"run {cfg.run_id} was computed from other inputs: {moved}")
        return manifest
    if path.exists():
        raise FileExistsError(f"run {cfg.run_id} exists; pass --run-id to add to it")
    cfg.run_dir.mkdir(parents=True)
    manifest = {
        "run_id": cfg.run_id,
        "created": _now(),
        "git_sha": git_sha(),
        "git_dirty": _dirty(),
        "seed": cfg.seed,
        "config": cfg.model_dump(mode="json"),
        "inputs": run_inputs,
        "packages": {"python": platform.python_version()} | {p: version(p) for p in _PACKAGES},
        "stages": {},
    }
    _write(path, manifest)
    return manifest


def cohort(
    records: list[Record], splits: list[str], in_build: set[str], status: dict[str, str]
) -> dict[str, Any]:
    """The functions every gate can score: those with a graph in the build.

    The rest are listed by export status and reported apart; no gate's missing
    score stands in for a prediction.
    """
    members: dict[str, list[str]] = {s: [] for s in splits}
    outside: dict[str, Counter[str]] = {s: Counter() for s in splits}
    vulnerable_outside: Counter[str] = Counter()
    for r in records:
        if r.split not in members:
            continue
        if r.fid in in_build:
            members[r.split].append(r.fid)
        else:
            outside[r.split][status.get(r.fid, "not_exported")] += 1
            vulnerable_outside[r.split] += r.label
    return {
        "rule": "graph in the build",
        "members": {s: sorted(f) for s, f in members.items()},
        "outside": {s: dict(sorted(c.items())) for s, c in outside.items()},
        "vulnerable_outside": {s: vulnerable_outside[s] for s in splits},
    }


def fix_cohort(cfg: Config, found: dict[str, Any]) -> str:
    """Write the run's cohort, or check it matches the one already written."""
    path = cfg.run_dir / COHORT
    if path.exists():
        if json.loads(path.read_text()) != found:
            raise ValueError(f"run {cfg.run_id}: cohort differs from the one in {COHORT}")
    else:
        _write(path, found)
    return sha256(path)[:16]


def check_stage(
    manifest: dict[str, Any], stage: str, config: dict[str, Any], calibration: Any = None
) -> None:
    """Refuse a stage whose settings are not the run's: a variant is a new run,
    never a silent replacement of the primary scores."""
    run_cfg = manifest["config"]["gates"]
    moved = sorted(k for k, v in config.items() if run_cfg.get(k) != v)
    if moved:
        raise ValueError(
            f"run {manifest['run_id']}: {stage} config differs from the run's in {moved}; "
            "score it in a new run"
        )
    prior = manifest["stages"].get(stage, {}).get("calibration")
    if prior is not None and prior != calibration:
        raise ValueError(f"{stage}: calibration {calibration} differs from the run's {prior}")


def record_stage(cfg: Config, manifest: dict[str, Any], stage: str, info: dict[str, Any]) -> None:
    manifest["stages"][stage] = {"at": _now(), "git_sha": git_sha(), "git_dirty": _dirty(), **info}
    _write(cfg.run_dir / MANIFEST, manifest)
