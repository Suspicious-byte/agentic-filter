"""Sharded, resumable Joern PDG export (BUILD_SPEC §6.1).

One JVM per shard rather than per function. `joern-export` names its output by
method index and the only identity it records is the method name, which repeats
across PrimeVul projects, so the shard is driven by a Scala script that keys the
output on the source filename instead.

Each shard runs twice at most. PrimeVul carries C++ as well as C, and an
out-of-class definition (`Widget::draw() {...}`) yields no method when the file
is parsed as C, so whatever fails the first pass is retried as C++. On a sample
of 1000 functions that recovered 146 of 198 failures.

A JVM that exits abnormally is not evidence about the source it was given.
Such a shard is retried, then a canary function is exported: if that fails too,
Joern itself is broken and the export stops without recording anything for the
shard. Only when the canary succeeds is the failure put down to the input and
bisected to the functions responsible.

Every Joern invocation works in a private directory created for it, and writes
its graphs there. Only this process moves a shard's final graphs into DOT_DIR
and NODES_DIR, by rename, once the shard is decided and before its status is
recorded. A JVM that outlives an interrupted export -- they run in sessions of
their own -- can then touch nothing but a directory no later run reads, and it
is killed when the next export starts.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from agentic_filter.config import ROOT, Config, ParserMacros, load_parser_macros
from agentic_filter.data.cfunc import lex
from agentic_filter.data.records import Record

log = logging.getLogger(__name__)

WORK = ROOT / "data" / "work"
# One private directory per shard, one below it per Joern invocation.
RUNS_DIR = WORK / "joern"
# Process groups that were running when last seen; see _reap_orphans.
PIDS_DIR = WORK / "pids"
GRAPHS = ROOT / "data" / "graphs"
DOT_DIR = GRAPHS / "dot"
NODES_DIR = GRAPHS / "nodes"
STATUS_JSONL = GRAPHS / "export_status.jsonl"
EXPORT_LOCK = GRAPHS / ".export.lock"
SCRIPT = Path(__file__).with_name("export.sc")

OK = "ok"
PARSE_ERROR = "parse_error"
EMPTY_GRAPH = "empty_graph"
TIMEOUT = "timeout"
# A method was found but stops short of the function's end.
PARTIAL_PARSE = "partial_parse"
# Set by export.sc: more than one function definition in the file.
MULTIPLE_METHODS = "multiple_methods"
# Joern exited abnormally on this function alone while a canary still exported.
FRONTEND_ERROR = "frontend_error"

# Where parsing the other language could still yield the whole function.
_RETRY_AS_CPP = frozenset({PARSE_ERROR, PARTIAL_PARSE, MULTIPLE_METHODS, FRONTEND_ERROR})

_DONE, _TIMED_OUT, _FAILED = "done", "timed_out", "failed"
_POLL_S = 0.1
_LOG_TAIL_LINES = 20
_CANARY = "int canary(int a)\n{\n    int b = a + 1;\n    return b;\n}\n"


class JoernUnavailable(RuntimeError):
    """Joern itself is failing, as opposed to failing on its input."""


@dataclass
class _Run:
    outcome: str
    manifest: dict = field(default_factory=dict)
    log_tail: str = ""


@contextmanager
def exclusive(lock: Path, what: str) -> Iterator[None]:
    """Hold an exclusive lock on `lock` for the duration.

    The kernel drops the lock when its holder dies, however it dies, so an
    interrupted run never leaves it behind to block the next one.
    """
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another {what} is running (holds {lock})") from None
        yield


@contextmanager
def _terminate_on_signals() -> Iterator[None]:
    """Turn SIGTERM and SIGHUP into SystemExit for the duration.

    Left at their defaults they end the process without running a single
    finally block, so a `kill` or a closed terminal left the shard's JVM running.
    """

    def stop(signum: int, frame: object) -> None:
        raise SystemExit(128 + signum)

    saved = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler)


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


def read_rows() -> dict[str, dict]:
    """fid -> the last status row recorded for it.

    A final line with no newline is a row an interrupted append cut off. It is
    skipped rather than parsed; the export truncates it before appending again.
    """
    if not STATUS_JSONL.exists():
        return {}
    out = {}
    with STATUS_JSONL.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            out[row["fid"]] = row
    return out


def read_status() -> dict[str, str]:
    """fid -> status for every function already attempted."""
    return {fid: row["status"] for fid, row in read_rows().items()}


def _repair_status() -> None:
    """Cut a row torn by an interrupted append, so appends resume on a line
    boundary. The functions in it have no status and simply run again."""
    if not STATUS_JSONL.exists():
        return
    data = STATUS_JSONL.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    keep = data.rfind(b"\n") + 1
    log.warning("export status: dropping %d bytes of a row cut off mid-write", len(data) - keep)
    with STATUS_JSONL.open("r+b") as fh:
        fh.truncate(keep)


def append_status(rows: dict[str, tuple[str, str]], profile: str = "") -> None:
    STATUS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps({"fid": fid, "status": status, "lang": lang, "profile": profile}) + "\n"
        for fid, (status, lang) in sorted(rows.items())
    )
    with STATUS_JSONL.open("a", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


@dataclass(frozen=True)
class Profile:
    """The macro definitions a function is parsed under. `key` names the
    profile and hashes its flags, so a status recorded under different
    definitions does not count as done."""

    key: str
    flags: tuple[str, ...]


NO_PROFILE = Profile("", ())


def profiles_by_project(macros: ParserMacros) -> dict[str, Profile]:
    out = {}
    for name, profile in macros.profiles.items():
        flags = tuple(d.flag for d in profile.defines)
        digest = hashlib.sha256("\n".join(flags).encode()).hexdigest()[:8]
        for project in profile.projects:
            out[project.lower()] = Profile(f"{name}:{digest}", flags)
    return out


def shards(fids: list[str], size: int) -> Iterator[list[str]]:
    for i in range(0, len(fids), size):
        yield fids[i : i + size]


def last_code_line(source: str) -> int:
    """1-based line of the last code in `source`, or 0 if there is none.

    Comments, preprocessor lines and a stray `;` after the closing brace do not
    count. Counting them made php-src's `/* }}} */` fold marker, which follows
    nearly every function there, read as a function that never finished parsing.
    """
    lines = lex(source).masked.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        code = lines[i].strip()
        if code and not code.startswith("#") and code != ";":
            return i + 1
    return 0


def _classify(
    fids: list[str],
    manifest: dict,
    sources: dict[str, str],
    dot_dir: Path,
    details: dict[str, dict] | None = None,
) -> dict[str, str]:
    """Status per fid from one invocation's manifest; a fid it has no entry for
    yielded no method at all. `details` collects each manifest entry."""
    out = {}
    for fid in fids:
        entry = manifest.get(fid)
        if details is not None and entry is not None:
            details[fid] = entry
        if entry is None:
            out[fid] = PARSE_ERROR
        elif entry["status"] == MULTIPLE_METHODS:
            out[fid] = MULTIPLE_METHODS
        elif entry["status"] != "resolved":
            raise ValueError(f"export.sc reported unknown status {entry['status']!r} for {fid}")
        elif entry["span"][1] != last_code_line(sources[fid]):
            # A method that stops short of the function's closing brace is a
            # fragment -- a one-line stub for a 102-line TensorFlow Compute --
            # and its graph must not stand in for the function.
            out[fid] = PARTIAL_PARSE
        else:
            # A PDG with nodes but no edges carries no dependence structure, so
            # it is of no use to a GNN gate and counts as an exclusion.
            dot = (dot_dir / f"{fid}.dot").read_text(encoding="utf-8", errors="replace")
            out[fid] = OK if "->" in dot else EMPTY_GRAPH
    return out


def _write_sources(
    fids: list[str], sources: dict[str, str], dest: Path, suffix: str = ".c"
) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for fid in fids:
        # Written verbatim. Wrapping is deliberately not attempted here: the
        # parse_error rate is a number the paper reports, and guessing at a
        # preamble would hide it.
        (dest / f"{fid}{suffix}").write_text(sources[fid], encoding="utf-8")


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_gone(pgid: int, timeout_s: float, reap: subprocess.Popen | None = None) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if reap is not None:
            # Reaping the launcher matters: unreaped, it stays a group member.
            reap.poll()
        if not _group_alive(pgid):
            return True
        time.sleep(_POLL_S)
    return not _group_alive(pgid)


def _kill_group(proc: subprocess.Popen, grace_s: float) -> None:
    """Terminate the launcher's whole process group and wait until none is left.

    Killing only the launcher left its JVM running past a timeout, writing into
    output that the retry had already started to produce.
    """
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        if _wait_gone(proc.pid, grace_s, reap=proc):
            break
    proc.wait()
    if _group_alive(proc.pid):
        raise RuntimeError(f"joern process group {proc.pid} survived SIGKILL")


def _group_members(pgid: int) -> list[int]:
    members = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            text = stat.read_text()
        except FileNotFoundError:
            continue  # exited between the listing and the read
        # comm, in parentheses, may itself contain spaces and parentheses.
        fields = text[text.rindex(")") + 2 :].split()
        if int(fields[2]) == pgid:
            members.append(int(stat.parent.name))
    return members


def _cmdline(pid: int) -> str:
    try:
        return (
            Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        )
    except FileNotFoundError:
        return ""


def _reap_orphans(grace_s: float) -> int:
    """Kill Joern process groups left running by an export that was killed outright.

    Their JVMs sit in sessions of their own, so nothing else stops them. A
    registered group is only killed if one of its processes is running export.sc:
    after a reboot or a long gap the id may belong to something else entirely.
    """
    if not PIDS_DIR.exists():
        return 0
    reaped = 0
    for entry in sorted(PIDS_DIR.iterdir()):
        pgid = int(entry.name)
        members = _group_members(pgid)
        if any(str(SCRIPT) in _cmdline(pid) for pid in members):
            log.warning(
                "joern export: killing process group %d (%d processes) left by an "
                "interrupted export",
                pgid,
                len(members),
            )
            # It may have finished on its own since it was listed.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)
            if not _wait_gone(pgid, grace_s):
                raise RuntimeError(f"orphaned joern process group {pgid} survived SIGKILL")
            reaped += 1
        entry.unlink()
    return reaped


def _tail(path: Path) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-_LOG_TAIL_LINES:])


def _run_joern(
    joern: Path,
    src: Path,
    scratch: Path,
    dot_dir: Path,
    nodes_dir: Path,
    cfg: Config,
    flags: tuple[str, ...] = (),
) -> _Run:
    """Run export.sc over one directory of sources, from a new scratch directory."""
    # New every time: a manifest left by an earlier run must never be read as
    # this one's.
    scratch.mkdir(parents=True)
    manifest = scratch / "manifest.json"
    log_path = scratch / "joern.log"
    defines = scratch / "defines.json"
    defines.write_text(json.dumps(list(flags)), encoding="utf-8")
    cmd = [
        str(joern),
        "--nocolors",
        "--script",
        str(SCRIPT),
        "--param",
        f"srcDir={src}",
        "--param",
        f"dotDir={dot_dir}",
        "--param",
        f"nodesDir={nodes_dir}",
        "--param",
        f"manifestFile={manifest}",
        "--param",
        f"definesFile={defines}",
    ]
    PIDS_DIR.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_fh:
        # A session of its own, so the JVM the launcher script forks can be
        # killed along with it.
        proc = subprocess.Popen(
            cmd, cwd=scratch, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True
        )
        registered = PIDS_DIR / str(proc.pid)
        registered.touch()
        try:
            proc.wait(timeout=cfg.graphs.joern_timeout_s)
            # The manifest is written last, so a zero exit without it means the
            # script never reached the end of the shard.
            outcome = _DONE if proc.returncode == 0 and manifest.exists() else _FAILED
        except subprocess.TimeoutExpired:
            outcome = _TIMED_OUT
        finally:
            _kill_group(proc, cfg.graphs.joern_kill_grace_s)
            registered.unlink()
    run = _Run(
        outcome,
        json.loads(manifest.read_text(encoding="utf-8")) if outcome == _DONE else {},
        _tail(log_path) if outcome == _FAILED else "",
    )
    # Joern writes a workspace copy of the CPG beside its cwd; left alone it
    # grows by roughly the corpus size again.
    shutil.rmtree(scratch, ignore_errors=True)
    return run


def _run_pass(
    joern: Path,
    fids: list[str],
    sources: dict[str, str],
    cfg: Config,
    root: Path,
    tag: str,
    suffix: str,
    flags: tuple[str, ...] = (),
) -> tuple[_Run, Path]:
    """One Joern invocation in a directory of its own under `root`.

    Returns the run and the directory holding its dot/ and nodes/ output.
    """
    inv = Path(tempfile.mkdtemp(prefix=f"{tag}{suffix}-", dir=root))
    src, out = inv / "src", inv / "out"
    _write_sources(fids, sources, src, suffix)
    run = _run_joern(joern, src, inv / "scratch", out / "dot", out / "nodes", cfg, flags)
    shutil.rmtree(src, ignore_errors=True)
    stray = set(run.manifest) - set(fids)
    if stray:
        raise RuntimeError(f"joern pass {tag} reported functions it was not given: {sorted(stray)}")
    return run, out


def check_canary(joern: Path, cfg: Config, context: str = "") -> None:
    """Raise JoernUnavailable unless Joern can export a trivial function."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="canary-", dir=RUNS_DIR))
    try:
        run, _ = _run_pass(joern, ["canary"], {"canary": _CANARY}, cfg, root, "canary", ".c")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    entry = run.manifest.get("canary", {})
    whole = entry.get("status") == "resolved" and entry["span"][1] == last_code_line(_CANARY)
    if run.outcome != _DONE or not whole:
        detail = f"\n{context}" if context else ""
        raise JoernUnavailable(
            f"joern could not export a trivial function (outcome {run.outcome}); "
            f"nothing was recorded for the shard in progress{detail}\n{run.log_tail}"
        )


def _resolve(
    joern: Path,
    fids: list[str],
    sources: dict[str, str],
    cfg: Config,
    root: Path,
    tag: str,
    suffix: str,
    retry: bool = True,
    details: dict[str, dict] | None = None,
    outputs: dict[str, Path] | None = None,
    flags: tuple[str, ...] = (),
) -> dict[str, str]:
    """Status per fid for one language, bisecting timeouts and input crashes.

    `outputs` collects, for each fid that came out ok, the private directory
    its graph is in.
    """
    run, out = _run_pass(joern, fids, sources, cfg, root, tag, suffix, flags)
    attempts = cfg.graphs.joern_retries if retry else 0
    while run.outcome == _FAILED and attempts:
        log.warning("shard %s: joern exited abnormally, retrying\n%s", tag, run.log_tail)
        run, out = _run_pass(joern, fids, sources, cfg, root, tag, suffix, flags)
        attempts -= 1

    if run.outcome == _DONE:
        statuses = _classify(fids, run.manifest, sources, out / "dot", details)
        if outputs is not None:
            outputs.update({fid: out for fid, st in statuses.items() if st == OK})
        return statuses
    if run.outcome == _FAILED:
        check_canary(joern, cfg, f"shard {tag} failed first:\n{run.log_tail}")
    if len(fids) == 1:
        status = TIMEOUT if run.outcome == _TIMED_OUT else FRONTEND_ERROR
        log.warning("shard %s: %s on its own -> %s\n%s", tag, fids[0], status, run.log_tail)
        return {fids[0]: status}
    # One pathological function would otherwise cost the whole shard its status.
    mid = len(fids) // 2
    log.info("shard %s: %s at %d functions, bisecting", tag, run.outcome, len(fids))
    halves = {}
    for half, part in (("a", fids[:mid]), ("b", fids[mid:])):
        halves.update(
            _resolve(
                joern,
                part,
                sources,
                cfg,
                root,
                f"{tag}{half}",
                suffix,
                retry=False,
                details=details,
                outputs=outputs,
                flags=flags,
            )
        )
    return halves


def _publish(fids: list[str], chosen: dict[str, Path]) -> None:
    """Make the shared graph files for `fids` match their final status.

    An ok function's dot and sidecar are renamed in from its private
    directory; everything else loses any file an earlier, interrupted attempt
    left behind. A rename is atomic, so no reader sees half a file.
    """
    DOT_DIR.mkdir(parents=True, exist_ok=True)
    NODES_DIR.mkdir(parents=True, exist_ok=True)
    for fid in fids:
        dot, nodes = DOT_DIR / f"{fid}.dot", NODES_DIR / f"{fid}.json"
        if fid in chosen:
            (chosen[fid] / "dot" / f"{fid}.dot").replace(dot)
            (chosen[fid] / "nodes" / f"{fid}.json").replace(nodes)
        else:
            dot.unlink(missing_ok=True)
            nodes.unlink(missing_ok=True)


def _export_shard(
    joern: Path,
    fids: list[str],
    sources: dict[str, str],
    cfg: Config,
    tag: str,
    flags: tuple[str, ...] = (),
) -> dict[str, tuple[str, str]]:
    """Export one shard as (status, language), publishing its ok graphs."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"{tag}-", dir=RUNS_DIR))
    try:
        chosen: dict[str, Path] = {}
        statuses = _resolve(joern, fids, sources, cfg, root, tag, ".c", outputs=chosen, flags=flags)
        langs = dict.fromkeys(fids, "c")
        retry = sorted(fid for fid, status in statuses.items() if status in _RETRY_AS_CPP)
        if retry:
            details: dict[str, dict] = {}
            cpp: dict[str, Path] = {}
            second = _resolve(
                joern,
                retry,
                sources,
                cfg,
                root,
                f"{tag}x",
                ".cpp",
                details=details,
                outputs=cpp,
                flags=flags,
            )
            for fid, status in second.items():
                # A failure on the retry leaves the first pass's reason
                # standing, which is the honest answer: the function still has
                # no PDG.
                if status not in (OK, EMPTY_GRAPH):
                    continue
                # The C pass saw more than one definition. A C++ reading
                # overrides that only by finding the extra definitions too, as
                # lambdas -- C++ syntax the C pass misreads. Finding them as
                # anything else, or not at all, means C++ has folded a pasted-in
                # definition away. On 3000 sampled functions this split one of
                # each: a TensorFlow lambda kept, a QEMU diff splice refused.
                nested = details.get(fid, {}).get("nested", [])
                explained = bool(nested) and all(name.startswith("<lambda>") for name in nested)
                if statuses[fid] == MULTIPLE_METHODS and not explained:
                    continue
                statuses[fid] = status
                langs[fid] = "c++"
                if status == OK:
                    chosen[fid] = cpp[fid]
        _publish(fids, chosen)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return {fid: (statuses[fid], langs[fid]) for fid in fids}


def export(cfg: Config, records: list[Record]) -> Counter[str]:
    """PDG-export every function without a recorded status. Resumable."""
    fids = [r.fid for r in records]
    if len(set(fids)) != len(fids):
        # Everything below is keyed by fid; a repeat would silently take the
        # other record's profile and source.
        raise ValueError(f"{len(fids) - len(set(fids))} duplicate fids in the export input")
    with exclusive(EXPORT_LOCK, "joern export"), _terminate_on_signals():
        reaped = _reap_orphans(cfg.graphs.joern_kill_grace_s)
        # What earlier runs left in their private directories. Their process
        # groups are gone now, and nothing reads these.
        shutil.rmtree(RUNS_DIR, ignore_errors=True)
        _repair_status()
        joern = resolve_joern(cfg)
        by_project = profiles_by_project(load_parser_macros(ROOT / cfg.graphs.parser_macros))
        profile = {r.fid: by_project.get((r.project or "").lower(), NO_PROFILE) for r in records}
        rows = read_rows()
        # A row recorded under other macro definitions is stale: that function
        # would parse differently now.
        done = {
            fid: row["status"]
            for fid, row in rows.items()
            if fid in profile and row.get("profile", "") == profile[fid].key
        }
        sources = {r.fid: r.source for r in records}
        pending = [r.fid for r in records if r.fid not in done]
        log.info(
            "joern export: %d functions, %d already done, %d to run%s",
            len(records),
            len(records) - len(pending),
            len(pending),
            f", {reaped} orphaned process groups killed" if reaped else "",
        )
        if pending:
            # Before anything is recorded: a broken install must not be read as
            # 53k functions that failed to parse.
            check_canary(joern, cfg)

        totals: Counter[str] = Counter(done[r.fid] for r in records if r.fid in done)
        # Every shard is parsed under one profile, since defines apply to a
        # whole Joern invocation.
        groups: dict[Profile, list[str]] = {}
        for fid in pending:
            groups.setdefault(profile[fid], []).append(fid)
        size = cfg.graphs.joern_shard_size
        plan = [
            (prof, fids)
            for prof in sorted(groups, key=lambda p: p.key)
            for fids in shards(groups[prof], size)
        ]
        for i, (prof, fids) in enumerate(plan):
            shard_rows = _export_shard(joern, fids, sources, cfg, f"s{i:05d}", prof.flags)
            append_status(shard_rows, prof.key)
            statuses = Counter(status for status, _ in shard_rows.values())
            totals.update(statuses)
            cpp = sum(
                1 for status, lang in shard_rows.values() if lang == "c++" and status != PARSE_ERROR
            )
            log.info(
                "shard %d/%d%s: %s, %d recovered as c++ (running total %s)",
                i + 1,
                len(plan),
                f" [{prof.key}]" if prof.key else "",
                ", ".join(f"{v} {k}" for k, v in sorted(statuses.items())),
                cpp,
                ", ".join(f"{v} {k}" for k, v in sorted(totals.items())),
            )
        return totals
