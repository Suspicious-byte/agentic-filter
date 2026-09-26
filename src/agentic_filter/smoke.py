"""`af smoke` (BUILD_SPEC §11): every stage end to end, on a small sample of
the frozen corpus, with the mock provider, in a workspace of its own.

The sample keeps every function's split, so the short G3 run trains on
sampled train functions only. Each stage runs as its own `af` process with
AF_WORKDIR at the workspace, so nothing reaches the real data/, cache/ or
results/. Nothing is deleted: a second smoke reuses the workspace, and its
audit must be answered entirely from the cache.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from agentic_filter.config import ROOT, Config
from agentic_filter.data.records import Record, read_jsonl, write_jsonl
from agentic_filter.data.split import summarise

log = logging.getLogger(__name__)

WORKSPACE = ROOT / "work" / "smoke"
FROZEN = ROOT / "data" / "processed"
BUDGET_S = 300


def sample(records: list[Record], n: int, seed: int) -> list[Record]:
    """`n` functions spread over every (split, dataset, label) cell in
    proportion to the corpus, at least one from each, each keeping its split."""
    cells: dict[tuple, list[Record]] = defaultdict(list)
    for r in records:
        cells[(r.split, r.dataset, r.label)].append(r)
    keys = sorted(cells)
    if n < len(keys):
        raise ValueError(f"a sample of {n} cannot cover {len(keys)} cells")
    share = {k: n * len(cells[k]) / len(records) for k in keys}
    quota = {k: max(1, math.floor(share[k])) for k in keys}
    by_remainder = sorted(keys, key=lambda k: (-(share[k] - math.floor(share[k])), k))
    i = 0
    while sum(quota.values()) < n:
        k = by_remainder[i % len(keys)]
        quota[k] += quota[k] < len(cells[k])
        i += 1
    while sum(quota.values()) > n:
        k = max(keys, key=lambda k: (quota[k], k))
        quota[k] -= 1
    rng = random.Random(seed)
    picked = [r for k in keys for r in rng.sample(sorted(cells[k], key=lambda r: r.fid), quota[k])]
    return sorted(picked, key=lambda r: r.fid)


def _write_once(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"{path} holds another sample; smoke never overwrites it")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def prepare(cfg: Config) -> list[Record]:
    records = list(read_jsonl(FROZEN / "functions.jsonl"))
    frozen = json.loads((FROZEN / "splits.json").read_text())
    picked = sample(records, cfg.data.limit, cfg.seed)
    processed = WORKSPACE / "data" / "processed"
    tmp = processed / ".functions.jsonl.new"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(tmp, picked)
    _write_once(processed / "functions.jsonl", tmp.read_text())
    tmp.unlink()
    assignments: dict[str, list[str]] = defaultdict(list)
    for r in picked:
        assignments[r.split].append(r.fid)
    splits = {
        "seed": frozen["seed"],
        "fractions": frozen["fractions"],
        "group_by": frozen["group_by"],
        "sample": {"n": len(picked), "seed": cfg.seed, "of": str(FROZEN / "functions.jsonl")},
        "summary": summarise(picked),
        "assignments": dict(assignments),
    }
    _write_once(processed / "splits.json", json.dumps(splits, indent=2))
    return picked


def _af(config: Path, *args: str) -> None:
    env = {**os.environ, "AF_WORKDIR": str(WORKSPACE)}
    log.info("smoke: af %s", " ".join(args))
    exe = Path(sys.executable).with_name("af")
    subprocess.run([str(exe), "--config", str(config), *args], env=env, check=True)


def _runs() -> set[str]:
    d = WORKSPACE / "results" / "runs"
    return {p.name for p in d.iterdir()} if d.exists() else set()


def smoke(cfg: Config, config: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    picked = prepare(cfg)
    log.info("smoke: %d functions in %s: %s", len(picked), WORKSPACE, summarise(picked))
    _af(config, "graphs", "export")
    _af(config, "graphs", "build")
    before = _runs()
    _af(config, "gate", "train")
    (run_id,) = _runs() - before
    _af(config, "gate", "score", "--gate", "all", "--run-id", run_id)
    _af(config, "audit", "estimate")
    _af(config, "audit", "run", "--yes", "--run-id", run_id)
    _af(config, "audit", "run", "--yes", "--run-id", run_id)
    _af(config, "eval", "simulate", "--run-id", run_id)
    _af(config, "report", "--run-id", run_id)
    elapsed = time.monotonic() - t0

    stages = json.loads((WORKSPACE / "results" / "runs" / run_id / "manifest.json").read_text())[
        "stages"
    ]
    audits = sorted(k for k in stages if k.startswith("audit/"))
    last = stages[audits[-1]]
    checks = {
        "every gate scored": all(
            f"gate_scores/{g}" in stages
            for g in ("g0", "g1", "g2", *(f"g3_s{s}" for s in cfg.gates.g3.seeds))
        ),
        "every audited function has a verdict": all(
            not stages[k].get("errors") and not stages[k].get("ceiling") for k in audits
        ),
        "second audit made no provider call": last["requests"] == 0 and last["provider_calls"] == 0,
        "second audit hit the cache for every function": last["cached_before"] == last["functions"],
        "evaluated": "eval" in stages,
        "every report file labelled mock": bool(stages.get("report", {}).get("outputs"))
        and all(Path(o).name.startswith("MOCK_") for o in stages["report"]["outputs"]),
        f"under {BUDGET_S} s": elapsed < BUDGET_S,
    }
    for name, ok in checks.items():
        log.info("smoke: %s %s", "PASS" if ok else "FAIL", name)
    log.info("smoke: %.0f s, run %s in %s", elapsed, run_id, WORKSPACE)
    return {"run_id": run_id, "elapsed_s": elapsed, "checks": checks}
