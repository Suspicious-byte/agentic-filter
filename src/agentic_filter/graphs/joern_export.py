"""Sharded, resumable Joern PDG export (BUILD_SPEC §6.1).

One JVM per shard rather than per function. `joern-export` names its output by
method index and the only identity it records is the method name, which repeats
across PrimeVul projects, so the shard is driven by a Scala script that keys the
output on the source filename instead.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from agentic_filter.config import ROOT, Config
from agentic_filter.data.records import Record

log = logging.getLogger(__name__)

WORK = ROOT / "data" / "work"
GRAPHS = ROOT / "data" / "graphs"
SRC_DIR = WORK / "src"
SCRATCH_DIR = WORK / "joern"
DOT_DIR = GRAPHS / "dot"
NODES_DIR = GRAPHS / "nodes"
STATUS_JSONL = GRAPHS / "export_status.jsonl"
SCRIPT = Path(__file__).with_name("export.sc")

OK = "ok"
PARSE_ERROR = "parse_error"
EMPTY_GRAPH = "empty_graph"
TIMEOUT = "timeout"


def resolve_joern(cfg: Config) -> Path:
    """The `joern` launcher, from config or PATH."""
    if cfg.graphs.joern_bin is not None:
        path = cfg.graphs.joern_bin
        if not path.is_file():
            raise FileNotFoundError(f"graphs.joern_bin is set to {path}, which does not exist")
        return path
    found = shutil.which("joern")
    if found is None:
        raise FileNotFoundError(
            "joern not found on PATH. Install it (https://docs.joern.io/installation) "
            "or set graphs.joern_bin in the config to the launcher's full path."
        )
    return Path(found)


def read_status() -> dict[str, str]:
    """fid -> status for every function already attempted."""
    if not STATUS_JSONL.exists():
        return {}
    out = {}
    with STATUS_JSONL.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out[row["fid"]] = row["status"]
    return out


def append_status(rows: dict[str, tuple[str, str]]) -> None:
    STATUS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with STATUS_JSONL.open("a", encoding="utf-8") as fh:
        for fid, (status, lang) in sorted(rows.items()):
            fh.write(json.dumps({"fid": fid, "status": status, "lang": lang}) + "\n")


def shards(fids: list[str], size: int) -> Iterator[list[str]]:
    for i in range(0, len(fids), size):
        yield fids[i : i + size]


def _classify(fid: str) -> str:
    dot = DOT_DIR / f"{fid}.dot"
    if not dot.exists():
        return PARSE_ERROR
    # A PDG with nodes but no edges carries no dependence structure, so it is of
    # no use to a GNN gate and counts as an exclusion rather than a success.
    return OK if "->" in dot.read_text(encoding="utf-8", errors="replace") else EMPTY_GRAPH


def _write_sources(
    fids: list[str], sources: dict[str, str], dest: Path, suffix: str = ".c"
) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for fid in fids:
        # Written verbatim. Wrapping is deliberately not attempted here: the
        # parse_error rate is a number the paper reports, and guessing at a
        # preamble would hide it.
        (dest / f"{fid}{suffix}").write_text(sources[fid], encoding="utf-8")


def _run_joern(joern: Path, src: Path, scratch: Path, timeout_s: int) -> bool:
    """Run one shard. False if it hit the timeout."""
    scratch.mkdir(parents=True, exist_ok=True)
    DOT_DIR.mkdir(parents=True, exist_ok=True)
    NODES_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(joern),
        "--nocolors",
        "--script",
        str(SCRIPT),
        "--param",
        f"srcDir={src}",
        "--param",
        f"dotDir={DOT_DIR}",
        "--param",
        f"nodesDir={NODES_DIR}",
    ]
    try:
        subprocess.run(cmd, cwd=scratch, timeout=timeout_s, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        return False
    finally:
        # Joern writes a workspace copy of the CPG beside its cwd; left alone it
        # grows by roughly the corpus size again.
        shutil.rmtree(scratch, ignore_errors=True)
    return True


def _run_pass(
    joern: Path, fids: list[str], sources: dict[str, str], cfg: Config, tag: str, suffix: str
) -> tuple[dict[str, str], bool]:
    """(status per fid, whether the JVM finished inside the timeout)."""
    src = SRC_DIR / tag
    _write_sources(fids, sources, src, suffix)
    finished = _run_joern(joern, src, SCRATCH_DIR / tag, cfg.graphs.joern_timeout_s)
    shutil.rmtree(src, ignore_errors=True)
    if not finished:
        return {}, False
    return {fid: _classify(fid) for fid in fids}, True


def _export_shard(
    joern: Path, fids: list[str], sources: dict[str, str], cfg: Config, tag: str
) -> dict[str, tuple[str, str]]:
    """Export one shard as (status, language), halving it if the JVM times out."""
    statuses, finished = _run_pass(joern, fids, sources, cfg, tag, ".c")
    if not finished:
        if len(fids) == 1:
            log.warning("shard %s: single function %s timed out", tag, fids[0])
            return {fids[0]: (TIMEOUT, "c")}
        # One pathological function would otherwise cost the whole shard its status.
        mid = len(fids) // 2
        log.info("shard %s: timed out at %d functions, bisecting", tag, len(fids))
        out = _export_shard(joern, fids[:mid], sources, cfg, f"{tag}a")
        out.update(_export_shard(joern, fids[mid:], sources, cfg, f"{tag}b"))
        return out

    langs = dict.fromkeys(fids, "c")
    retry = sorted(fid for fid, status in statuses.items() if status == PARSE_ERROR)
    if retry:
        second, finished = _run_pass(joern, retry, sources, cfg, f"{tag}x", ".cpp")
        # A timeout on the retry leaves the first pass's parse_error standing,
        # which is the honest answer: the function still has no PDG.
        for fid, status in second.items():
            if status != PARSE_ERROR:
                statuses[fid] = status
                langs[fid] = "c++"
    return {fid: (statuses[fid], langs[fid]) for fid in fids}


def export(cfg: Config, records: list[Record]) -> Counter[str]:
    """PDG-export every function without a recorded status. Resumable."""
    joern = resolve_joern(cfg)
    done = read_status()
    sources = {r.fid: r.source for r in records}
    pending = [r.fid for r in records if r.fid not in done]
    log.info(
        "joern export: %d functions, %d already done, %d to run",
        len(records),
        len(records) - len(pending),
        len(pending),
    )

    totals: Counter[str] = Counter(done[r.fid] for r in records if r.fid in done)
    size = cfg.graphs.joern_shard_size
    n_shards = (len(pending) + size - 1) // size
    for i, fids in enumerate(shards(pending, size)):
        rows = _export_shard(joern, fids, sources, cfg, f"s{i:05d}")
        append_status(rows)
        statuses = Counter(status for status, _ in rows.values())
        totals.update(statuses)
        cpp = sum(1 for status, lang in rows.values() if lang == "c++" and status != PARSE_ERROR)
        log.info(
            "shard %d/%d: %s, %d recovered as c++ (running total %s)",
            i + 1,
            n_shards,
            ", ".join(f"{v} {k}" for k, v in sorted(statuses.items())),
            cpp,
            ", ".join(f"{v} {k}" for k, v in sorted(totals.items())),
        )
    return totals
