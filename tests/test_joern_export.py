import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agentic_filter.config import load_config
from agentic_filter.data.records import Record
from agentic_filter.graphs import joern_export as je

DEFAULT_CONFIG = "configs/default.yaml"
EDGED = 'digraph "f" {\n"1" -> "2"\n}'
BARE = 'digraph "f" {\n"1" [label = <M>]\n}'


@pytest.fixture
def paths(tmp_path, monkeypatch):
    for name, sub in (
        ("RUNS_DIR", "work/joern"),
        ("PIDS_DIR", "work/pids"),
        ("DOT_DIR", "graphs/dot"),
        ("NODES_DIR", "graphs/nodes"),
        ("STATUS_JSONL", "graphs/export_status.jsonl"),
        ("EXPORT_LOCK", "graphs/.export.lock"),
        ("SHARD_PLAN", "graphs/shard_plan.json"),
    ):
        monkeypatch.setattr(je, name, tmp_path / sub)
    return tmp_path


@pytest.fixture
def cfg():
    return load_config(DEFAULT_CONFIG)


def records(n):
    return [Record(source=f"int f{i}(void) {{ return {i}; }}", dataset="t") for i in range(n)]


def fake_joern(
    resolve_when=lambda fid, suffix: True,
    fail_when=lambda fids: False,
    verdict=None,
    lines=None,
):
    """Stands in for _run_joern: writes what export.sc would, per source file.

    `verdict(fid, suffix)` returns (status, nested method names) or None for no
    method; without it, `resolve_when` decides between resolved and nothing.
    `lines(fid, suffix, source)` gives the lines the sidecar's nodes sit on;
    by default every code line, so a graph is complete unless a test says not.
    """

    def run(joern, src, scratch, dot_dir, nodes_dir, cfg, flags=()):
        # A pass gets a private directory; the shared ones are only published to.
        assert dot_dir != je.DOT_DIR and nodes_dir != je.NODES_DIR
        present = sorted(src.glob("*"))
        if fail_when([p.stem for p in present]):
            return je._Run(je._FAILED, log_tail="boom")
        manifest = {}
        dot_dir.mkdir(parents=True, exist_ok=True)
        nodes_dir.mkdir(parents=True, exist_ok=True)
        for p in present:
            if verdict is not None:
                got = verdict(p.stem, p.suffix)
            else:
                got = ("resolved", []) if resolve_when(p.stem, p.suffix) else None
            if got is None:
                continue
            status, nested = got
            if status == "resolved":
                text = p.read_text()
                on = lines(p.stem, p.suffix, text) if lines else je.code_lines(text) | {1}
                (dot_dir / f"{p.stem}.dot").write_text(EDGED)
                sidecar = {"name": p.stem, "nodes": [{"line": n} for n in sorted(on)]}
                (nodes_dir / f"{p.stem}.json").write_text(json.dumps(sidecar))
            end = je.last_code_line(p.read_text())
            manifest[p.stem] = {"status": status, "nested": nested, "span": [1, end]}
        return je._Run(je._DONE, manifest)

    return run


def test_status_roundtrip(paths):
    assert je.read_status() == {}
    je.append_status({"a": (je.OK, "c", 1.0), "b": (je.PARSE_ERROR, "c", None)})
    je.append_status({"c": (je.TIMEOUT, "c", None)})
    assert je.read_status() == {"a": je.OK, "b": je.PARSE_ERROR, "c": je.TIMEOUT}


def test_status_records_the_language(paths):
    je.append_status({"a": (je.OK, "c++", 0.87654)})
    row = json.loads(je.STATUS_JSONL.read_text().strip())
    assert row == {
        "fid": "a",
        "status": je.OK,
        "lang": "c++",
        "profile": "",
        "line_coverage": 0.8765,
    }


def test_status_reread_keeps_last_attempt(paths):
    je.append_status({"a": (je.TIMEOUT, "c", None)})
    je.append_status({"a": (je.OK, "c", 1.0)})
    assert je.read_status()["a"] == je.OK


def resolved(end):
    return {"status": "resolved", "span": [1, end], "nested": []}


def test_classify_reads_the_manifest(paths):
    je.DOT_DIR.mkdir(parents=True)
    (je.DOT_DIR / "edged.dot").write_text(EDGED)
    (je.DOT_DIR / "bare.dot").write_text(BARE)
    body = "int f(void)\n{\n  return 0;\n}\n"
    sources = dict.fromkeys(("edged", "bare", "two", "absent"), body)
    manifest = {
        "edged": resolved(4),
        "bare": resolved(4),
        "two": {"status": je.MULTIPLE_METHODS, "span": [1, 4], "nested": []},
    }
    got = je._classify(["edged", "bare", "two", "absent"], manifest, sources, je.DOT_DIR)
    assert got == {
        "edged": je.OK,
        "bare": je.EMPTY_GRAPH,
        "two": je.MULTIPLE_METHODS,
        "absent": je.PARSE_ERROR,
    }


def test_a_method_that_stops_short_is_a_partial_parse(paths, cfg, monkeypatch):
    """A one-line stub for a whole function must not stand in for it."""
    source = "void Compute(Ctx *c) override {\n  a();\n  b();\n}\n"

    def stub(joern, src, scratch, dot_dir, nodes_dir, cfg, flags=()):
        dot_dir.mkdir(parents=True)
        nodes_dir.mkdir(parents=True)
        (dot_dir / "stub.dot").write_text(EDGED)
        (nodes_dir / "stub.json").write_text(json.dumps({"name": "stub", "nodes": [{"line": 1}]}))
        return je._Run(je._DONE, {"stub": resolved(1)})

    monkeypatch.setattr(je, "_run_joern", stub)
    got = je._export_shard(paths / "joern", ["stub"], {"stub": source}, cfg, "s0")
    assert got["stub"][:2] == (je.PARTIAL_PARSE, "c")
    assert not (je.DOT_DIR / "stub.dot").exists()
    assert not (je.NODES_DIR / "stub.json").exists()


@pytest.mark.parametrize(
    "tail",
    ["/* }}} */", "// end of f", "#endif", ";", "#endif /* X */\n/* }}} */"],
)
def test_what_follows_the_closing_brace_is_not_code(paths, tail):
    """php-src follows nearly every function with /* }}} */."""
    je.DOT_DIR.mkdir(parents=True)
    (je.DOT_DIR / "f.dot").write_text(EDGED)
    source = f"int f(void)\n{{\n  return 0;\n}}\n{tail}\n"
    assert je._classify(["f"], {"f": resolved(4)}, {"f": source}, je.DOT_DIR) == {"f": je.OK}


def test_classify_rejects_a_status_it_does_not_know(paths):
    with pytest.raises(ValueError, match="unknown status"):
        je._classify(["x"], {"x": {"status": "mystery"}}, {"x": ""}, je.DOT_DIR)


def test_resolve_joern_prefers_config(tmp_path, cfg):
    fake = tmp_path / "joern"
    fake.write_text("#!/bin/sh\n")
    cfg.graphs.joern_bin = fake
    assert je.resolve_joern(cfg) == fake


def test_resolve_joern_rejects_a_bad_config_path(tmp_path, cfg):
    cfg.graphs.joern_bin = tmp_path / "nope"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        je.resolve_joern(cfg)


def test_sources_are_written_verbatim(paths):
    src = paths / "shard"
    body = 'int f(void) { char *s = "}"; return 0; }'
    je._write_sources(["abc"], {"abc": body}, src)
    assert (src / "abc.c").read_text() == body
    je._write_sources(["abc"], {"abc": body}, src, ".cpp")
    assert (src / "abc.cpp").read_text() == body


def test_export_skips_recorded_fids(paths, cfg, monkeypatch):
    monkeypatch.setattr(je, "resolve_joern", lambda _cfg: paths / "joern")
    monkeypatch.setattr(je, "check_canary", lambda *a, **k: None)
    recs = records(3)
    je.append_status({recs[0].fid: (je.OK, "c", 1.0)})
    seen = []

    def fake_shard(joern, fids, sources, cfg, tag, flags=()):
        seen.append(list(fids))
        return dict.fromkeys(fids, (je.OK, "c", 1.0))

    monkeypatch.setattr(je, "_export_shard", fake_shard)
    totals = je.export(cfg, recs)
    assert seen == [[recs[1].fid, recs[2].fid]]
    assert totals[je.OK] == 3


def test_shared_files_follow_the_final_status(paths, cfg, monkeypatch):
    """Graphs are published for ok functions only, and files an earlier,
    interrupted attempt left for anything else are removed."""
    je.DOT_DIR.mkdir(parents=True)
    je.NODES_DIR.mkdir(parents=True)
    for fid in ("good", "gone"):
        (je.DOT_DIR / f"{fid}.dot").write_text("left by a killed run")
        (je.NODES_DIR / f"{fid}.json").write_text("left by a killed run")
    monkeypatch.setattr(je, "_run_joern", fake_joern(resolve_when=lambda fid, sfx: fid == "good"))
    got = je._export_shard(paths / "joern", ["good", "gone"], {"good": "x", "gone": "y"}, cfg, "s0")
    assert got["good"][:2] == (je.OK, "c")
    assert got["gone"][:2] == (je.PARSE_ERROR, "c")
    assert (je.DOT_DIR / "good.dot").read_text() == EDGED
    assert not (je.DOT_DIR / "gone.dot").exists()
    assert not (je.NODES_DIR / "gone.json").exists()


def test_nothing_is_published_before_the_shard_is_decided(paths, cfg, monkeypatch):
    """The C pass's graphs stay private while the C++ retry is still running."""
    seen = []
    inner = fake_joern(resolve_when=lambda fid, sfx: fid == "c_ok" or sfx == ".cpp")

    def run(joern, src, scratch, dot_dir, nodes_dir, cfg, flags=()):
        seen.append(sorted(p.name for p in je.DOT_DIR.glob("*")) if je.DOT_DIR.exists() else [])
        return inner(joern, src, scratch, dot_dir, nodes_dir, cfg, flags)

    monkeypatch.setattr(je, "_run_joern", run)
    je._export_shard(paths / "joern", ["c_ok", "cpp_ok"], {"c_ok": "x", "cpp_ok": "y"}, cfg, "s0")
    assert seen == [[], []]
    assert sorted(p.name for p in je.DOT_DIR.glob("*")) == ["c_ok.dot", "cpp_ok.dot"]


def test_a_pass_sees_only_its_own_sources(paths, cfg, monkeypatch):
    """Leftovers from a killed run once reached Joern under a reused shard name."""
    je.RUNS_DIR.mkdir(parents=True)
    stale = je.RUNS_DIR / "s00000-leftover" / "s00000.c-x" / "src"
    stale.mkdir(parents=True)
    (stale / "stale.c").write_text("int s(void) { return 0; }")
    seen = []
    inner = fake_joern()

    def run(joern, src, scratch, dot_dir, nodes_dir, cfg, flags=()):
        seen.append(sorted(p.name for p in src.iterdir()))
        return inner(joern, src, scratch, dot_dir, nodes_dir, cfg, flags)

    monkeypatch.setattr(je, "_run_joern", run)
    je._export_shard(paths / "joern", ["fresh"], {"fresh": "int f(void) { return 1; }"}, cfg, "s0")
    assert seen == [["fresh.c"]]


def test_a_manifest_naming_functions_it_was_not_given_is_an_error(paths, cfg, monkeypatch):
    def run(joern, src, scratch, dot_dir, nodes_dir, cfg, flags=()):
        return je._Run(je._DONE, {"mine": resolved(1), "other": resolved(1)})

    monkeypatch.setattr(je, "_run_joern", run)
    with pytest.raises(RuntimeError, match="not given"):
        je._export_shard(paths / "joern", ["mine"], {"mine": "int f(void){}"}, cfg, "s0")


def test_a_leftover_manifest_is_never_read_as_this_runs(paths, tmp_path, cfg):
    """A scratch directory is new for every run, so there is nothing to misread."""
    exe = launcher(tmp_path, "exit 0\n")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "manifest.json").write_text('{"other": {"status": "resolved"}}')
    src = tmp_path / "src"
    src.mkdir()
    with pytest.raises(FileExistsError):
        je._run_joern(exe, src, scratch, tmp_path / "d", tmp_path / "n", cfg)


def test_a_torn_status_row_is_skipped_then_cut(paths, cfg, monkeypatch):
    je.STATUS_JSONL.parent.mkdir(parents=True)
    je.STATUS_JSONL.write_text('{"fid": "a", "status": "ok", "lang": "c"}\n{"fid": "b", "sta')
    assert je.read_status() == {"a": je.OK}
    monkeypatch.setattr(je, "resolve_joern", lambda _cfg: paths / "joern")
    monkeypatch.setattr(je, "_run_joern", fake_joern())
    je.export(cfg, [])
    assert je.STATUS_JSONL.read_text() == '{"fid": "a", "status": "ok", "lang": "c"}\n'


def test_timeout_bisects_down_to_the_offender(paths, cfg, monkeypatch):
    recs = records(4)
    sources = {r.fid: r.source for r in recs}
    fids = [r.fid for r in recs]
    slow = fids[2]
    inner = fake_joern()

    def run(joern, src, scratch, dot_dir, nodes_dir, cfg, flags=()):
        if any(p.stem == slow for p in src.glob("*")):
            return je._Run(je._TIMED_OUT)
        return inner(joern, src, scratch, dot_dir, nodes_dir, cfg, flags)

    monkeypatch.setattr(je, "_run_joern", run)
    got = je._export_shard(paths / "joern", fids, sources, cfg, "s0")
    assert got[slow][:2] == (je.TIMEOUT, "c")
    assert all(got[f][:2] == (je.OK, "c") for f in fids if f != slow)


def test_an_input_that_crashes_joern_is_bisected_to_a_frontend_error(paths, cfg, monkeypatch):
    """The canary still exports, so the crash is the input's, and only its."""
    recs = records(4)
    sources = {r.fid: r.source for r in recs}
    fids = [r.fid for r in recs]
    bad = fids[1]
    canaries = []
    monkeypatch.setattr(je, "check_canary", lambda *a, **k: canaries.append(1))
    monkeypatch.setattr(je, "_run_joern", fake_joern(fail_when=lambda stems: bad in stems))
    got = je._export_shard(paths / "joern", fids, sources, cfg, "s0")
    assert got[bad][:2] == (je.FRONTEND_ERROR, "c")
    assert all(got[f][:2] == (je.OK, "c") for f in fids if f != bad)
    assert canaries, "a crash must be checked against the canary before blaming the input"


def test_a_failing_canary_stops_the_export_and_records_nothing(paths, cfg, monkeypatch):
    """A broken JVM is not 500 functions that failed to parse."""
    monkeypatch.setattr(je, "resolve_joern", lambda _cfg: paths / "joern")
    monkeypatch.setattr(je, "_run_joern", fake_joern(fail_when=lambda stems: True))
    with pytest.raises(je.JoernUnavailable):
        je.export(cfg, records(3))
    assert je.read_status() == {}


def test_a_failure_mid_export_records_nothing_for_that_shard(paths, cfg, monkeypatch):
    monkeypatch.setattr(je, "resolve_joern", lambda _cfg: paths / "joern")
    calls = {"n": 0}
    healthy = fake_joern()

    def run(joern, src, scratch, dot_dir, nodes_dir, cfg, flags=()):
        calls["n"] += 1
        # The start-of-export canary passes; everything after it fails.
        if calls["n"] == 1:
            return healthy(joern, src, scratch, dot_dir, nodes_dir, cfg, flags)
        return je._Run(je._FAILED, log_tail="jvm died")

    monkeypatch.setattr(je, "_run_joern", run)
    with pytest.raises(je.JoernUnavailable, match="jvm died"):
        je.export(cfg, records(3))
    assert je.read_status() == {}


def test_cpp_retry_recovers_an_out_of_class_definition(paths, cfg, monkeypatch):
    sources = {"plain": "int f(void) { return 1; }", "scoped": "void W::draw() { g(); }"}
    # A scoped definition yields a method only when the file is handed over as C++.
    resolve = fake_joern(resolve_when=lambda fid, sfx: fid != "scoped" or sfx == ".cpp")
    monkeypatch.setattr(je, "_run_joern", resolve)
    got = je._export_shard(paths / "joern", ["plain", "scoped"], sources, cfg, "s0")
    assert got["plain"][:2] == (je.OK, "c")
    assert got["scoped"][:2] == (je.OK, "c++")


def test_cpp_may_override_multiple_methods_when_the_extra_is_a_lambda(paths, cfg, monkeypatch):
    """C mode reads a lambda as a nested definition; C++ reads it correctly."""

    def verdict(fid, suffix):
        if suffix == ".c":
            return (je.MULTIPLE_METHODS, [])
        return ("resolved", ["<lambda>0"])

    monkeypatch.setattr(je, "_run_joern", fake_joern(verdict=verdict))
    got = je._export_shard(paths / "joern", ["pop"], {"pop": "x"}, cfg, "s0")
    assert got["pop"][:2] == (je.OK, "c++")


def test_cpp_may_not_launder_a_splice_into_one_function(paths, cfg, monkeypatch):
    """C++ folds a pasted-in definition into a one-line declaration and calls the
    file resolved; the C pass already saw two definitions, so that stands."""

    def verdict(fid, suffix):
        if suffix == ".c":
            return (je.MULTIPLE_METHODS, ["inner"])
        return ("resolved", ["inner"])

    monkeypatch.setattr(je, "_run_joern", fake_joern(verdict=verdict))
    got = je._export_shard(paths / "joern", ["usb"], {"usb": "x"}, cfg, "s0")
    assert got["usb"][:2] == (je.MULTIPLE_METHODS, "c")
    # The refused C++ result must not leave graph files behind.
    assert not (je.DOT_DIR / "usb.dot").exists()
    assert not (je.NODES_DIR / "usb.json").exists()


def test_cpp_finding_no_extra_method_does_not_override_multiple_methods(paths, cfg, monkeypatch):
    """C++ swallowing the extra definition whole explains nothing."""

    def verdict(fid, suffix):
        return (je.MULTIPLE_METHODS, ["inner"]) if suffix == ".c" else ("resolved", [])

    monkeypatch.setattr(je, "_run_joern", fake_joern(verdict=verdict))
    got = je._export_shard(paths / "joern", ["s"], {"s": "x"}, cfg, "s0")
    assert got["s"][:2] == (je.MULTIPLE_METHODS, "c")


def test_cpp_retry_leaves_a_genuine_failure_alone(paths, cfg, monkeypatch):
    monkeypatch.setattr(je, "_run_joern", fake_joern(resolve_when=lambda fid, sfx: False))
    got = je._export_shard(paths / "joern", ["nope"], {"nope": "not c at all"}, cfg, "s0")
    assert got["nope"][:2] == (je.PARSE_ERROR, "c")


def launcher(tmp_path, body):
    exe = tmp_path / "fake-joern"
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(0o755)
    return exe


def test_a_timeout_kills_the_whole_process_group(paths, tmp_path, cfg):
    """The launcher forks the JVM; killing the launcher alone left it writing."""
    marker = tmp_path / "child-was-still-alive"
    exe = launcher(tmp_path, f"( sleep 3; touch {marker} ) &\nsleep 60\n")
    cfg.graphs.joern_timeout_s = 1
    cfg.graphs.joern_kill_grace_s = 2
    src = tmp_path / "src"
    src.mkdir()
    run = je._run_joern(exe, src, tmp_path / "scratch", tmp_path / "d", tmp_path / "n", cfg)
    assert run.outcome == je._TIMED_OUT
    time.sleep(4)
    assert not marker.exists()


def test_a_nonzero_exit_is_a_failure_with_its_log(paths, tmp_path, cfg):
    exe = launcher(tmp_path, "echo 'Error: Could not create the Java Virtual Machine.'\nexit 1\n")
    src = tmp_path / "src"
    src.mkdir()
    run = je._run_joern(exe, src, tmp_path / "scratch", tmp_path / "d", tmp_path / "n", cfg)
    assert run.outcome == je._FAILED
    assert "Java Virtual Machine" in run.log_tail


def test_a_clean_exit_without_a_manifest_is_a_failure(paths, tmp_path, cfg):
    """The manifest is written last; without it the script died part way."""
    exe = launcher(tmp_path, "exit 0\n")
    src = tmp_path / "src"
    src.mkdir()
    run = je._run_joern(exe, src, tmp_path / "scratch", tmp_path / "d", tmp_path / "n", cfg)
    assert run.outcome == je._FAILED


REAL = pytest.mark.skipif(shutil.which("joern") is None, reason="joern not on PATH")

CLEAN = "#include <string.h>\nvoid bad(char *in) {\n  char buf[10];\n  strcpy(buf, in);\n}\n"
SIBLINGS = "int first(int a)\n{\n  return a + 1;\n}\n\nint second(int b)\n{\n  return b * 2;\n}\n"
SPLICE = (
    "static void outer(int *d)\n{\n    int x = d[0];\n"
    "static void inner(int *e)\n{\n    e[0] = 2;\n    e[1] = 3;\n}\n"
)


@REAL
def test_end_to_end_exports_exactly_the_intended_function(paths, cfg):
    recs = {
        name: Record(source=src, dataset="t")
        for name, src in (("clean", CLEAN), ("siblings", SIBLINGS), ("splice", SPLICE))
    }
    je.export(cfg, list(recs.values()))
    status = je.read_status()

    clean = recs["clean"].fid
    assert status[clean] == je.OK
    sidecar = json.loads((je.NODES_DIR / f"{clean}.json").read_text())
    assert sidecar["name"] == "bad"
    dot = (je.DOT_DIR / f"{clean}.dot").read_text()
    # The dot labels a call by callee, not node type; the sidecar carries the
    # type, and only shared ids let M3 join them.
    assert any(f'"{n["id"]}"' in dot for n in sidecar["nodes"])
    assert {"CALL", "IDENTIFIER"} <= {n["label"] for n in sidecar["nodes"]}

    # Two functions in one record: neither may be written under the record's fid.
    assert status[recs["siblings"].fid] == je.MULTIPLE_METHODS
    assert not (je.DOT_DIR / f"{recs['siblings'].fid}.dot").exists()
    # A function body with another definition pasted into it: C sees both, and
    # the C++ retry folding the inner one into a declaration must not undo that.
    assert status[recs["splice"].fid] == je.MULTIPLE_METHODS
    assert not (je.DOT_DIR / f"{recs['splice'].fid}.dot").exists()
    assert not (je.NODES_DIR / f"{recs['splice'].fid}.json").exists()


def orphan(tmp_path, *argv):
    """A process in a session of its own whose parent has already exited, as a
    JVM is once the exporter that started it is killed. Returns (pgid, pid)."""
    pidfile = tmp_path / f"orphan-{len(list(tmp_path.glob('orphan-*')))}"
    code = f"import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); time.sleep(120)"
    args = " ".join(f"'{a}'" for a in argv)
    leader = subprocess.Popen(
        ["sh", "-c", f'{sys.executable} -c "{code}" {args} &'], start_new_session=True
    )
    leader.wait()
    while not pidfile.exists() or not pidfile.read_text():
        time.sleep(0.05)
    return leader.pid, int(pidfile.read_text())


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"


def test_an_orphaned_joern_group_is_killed_when_the_next_export_starts(
    paths, tmp_path, cfg, monkeypatch
):
    """A SIGKILLed exporter's JVM went on writing the shard the resume redid."""
    pgid, pid = orphan(tmp_path, str(je.SCRIPT))
    je.PIDS_DIR.mkdir(parents=True)
    (je.PIDS_DIR / str(pgid)).touch()
    monkeypatch.setattr(je, "resolve_joern", lambda _cfg: paths / "joern")
    monkeypatch.setattr(je, "_run_joern", fake_joern())
    je.export(cfg, [])
    assert not alive(pid)
    assert not any(je.PIDS_DIR.iterdir())


def test_a_registered_group_not_running_export_sc_is_left_alone(paths, tmp_path, cfg, monkeypatch):
    """After a reboot the id can belong to anything; only our script is killed."""
    pgid, pid = orphan(tmp_path)
    try:
        je.PIDS_DIR.mkdir(parents=True)
        (je.PIDS_DIR / str(pgid)).touch()
        monkeypatch.setattr(je, "resolve_joern", lambda _cfg: paths / "joern")
        monkeypatch.setattr(je, "_run_joern", fake_joern())
        je.export(cfg, [])
        assert alive(pid)
        assert not any(je.PIDS_DIR.iterdir())
    finally:
        os.killpg(pgid, signal.SIGKILL)


def test_a_second_export_is_refused_while_one_holds_the_lock(paths, cfg):
    with (
        je.exclusive(je.EXPORT_LOCK, "joern export"),
        pytest.raises(RuntimeError, match="another joern export is running"),
    ):
        je.export(cfg, [])


def test_a_killed_export_leaves_no_lock_behind(paths, cfg, monkeypatch):
    je.EXPORT_LOCK.parent.mkdir(parents=True)
    code = (
        "import fcntl, time\n"
        f"fh = open({str(je.EXPORT_LOCK)!r}, 'w')\n"
        "fcntl.flock(fh, fcntl.LOCK_EX)\n"
        "print('held', flush=True)\n"
        "time.sleep(120)\n"
    )
    holder = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == "held"
    holder.kill()
    holder.wait()
    monkeypatch.setattr(je, "resolve_joern", lambda _cfg: paths / "joern")
    monkeypatch.setattr(je, "_run_joern", fake_joern())
    je.export(cfg, [])


FAKE_JOERN = """#!{python}
import json, pathlib, subprocess, sys, time
params = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
src = pathlib.Path(params["srcDir"])
if (src / "canary.c").exists():
    dot, nodes = pathlib.Path(params["dotDir"]), pathlib.Path(params["nodesDir"])
    dot.mkdir(parents=True)
    nodes.mkdir(parents=True)
    (dot / "canary.dot").write_text('digraph "f" {{\\n"1" -> "2"\\n}}')
    (nodes / "canary.json").write_text("{{}}")
    manifest = {{"canary": {{"status": "resolved", "span": [1, 5], "nested": []}}}}
    pathlib.Path(params["manifestFile"]).write_text(json.dumps(manifest))
    sys.exit(0)
subprocess.Popen(["sleep", "120"])  # the JVM a real launcher forks
pathlib.Path({started!r}).write_text("")
time.sleep(120)
"""

DRIVER = """
import pathlib, sys
from agentic_filter.config import ROOT, load_config
from agentic_filter.data.records import Record
from agentic_filter.graphs import joern_export as je
root = pathlib.Path(sys.argv[1])
je.RUNS_DIR, je.PIDS_DIR = root / "work/joern", root / "work/pids"
je.DOT_DIR, je.NODES_DIR = root / "graphs/dot", root / "graphs/nodes"
je.STATUS_JSONL, je.EXPORT_LOCK = root / "graphs/export_status.jsonl", root / "graphs/.lock"
je.SHARD_PLAN = root / "graphs/shard_plan.json"
cfg = load_config(ROOT / "configs/default.yaml")
cfg.graphs.joern_bin = pathlib.Path(sys.argv[2])
je.export(cfg, [Record(source="int f(void) {{ return 1; }}", dataset="t")])
"""


def test_sigterm_mid_export_kills_the_shard_and_records_nothing(paths, tmp_path):
    """By default SIGTERM ran no finally block, and the JVM carried on."""
    started = tmp_path / "shard-started"
    exe = tmp_path / "fake-joern"
    exe.write_text(FAKE_JOERN.format(python=sys.executable, started=str(started)))
    exe.chmod(0o755)
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER.format())
    child = subprocess.Popen([sys.executable, str(driver), str(paths), str(exe)])
    deadline = time.monotonic() + 60
    while not started.exists():
        assert time.monotonic() < deadline, "the fake shard never started"
        time.sleep(0.05)
    pgid = int(next(je.PIDS_DIR.iterdir()).name)
    child.send_signal(signal.SIGTERM)
    assert child.wait(timeout=30) == 128 + signal.SIGTERM
    assert je._group_members(pgid) == []
    assert je.read_status() == {}
    assert not any(je.PIDS_DIR.iterdir())


def php_record(i, project="php-src"):
    return Record(
        source=f"static int f{i}(int a TSRMLS_DC) {{ return g(a TSRMLS_CC); }}",
        dataset="primevul",
        project=project,
    )


def test_php_functions_are_parsed_under_the_php_profile_and_others_are_not(paths, cfg, monkeypatch):
    seen = {}

    def run(joern, src, scratch, dot_dir, nodes_dir, cfg, flags=()):
        for p in src.iterdir():
            seen[p.stem] = flags
        return fake_joern()(joern, src, scratch, dot_dir, nodes_dir, cfg, flags)

    monkeypatch.setattr(je, "resolve_joern", lambda _cfg: paths / "joern")
    monkeypatch.setattr(je, "_run_joern", run)
    php, other = php_record(0), php_record(1, project="linux")
    je.export(cfg, [php, other])
    assert "TSRMLS_DC" in seen[php.fid]
    assert "TSRMLS_D=void" in seen[php.fid]
    assert seen[other.fid] == ()
    rows = je.read_rows()
    assert rows[php.fid]["profile"].startswith("php:")
    assert rows[other.fid]["profile"] == ""


def test_a_shard_never_mixes_profiles(paths, cfg, monkeypatch):
    shards = []

    def run(joern, src, scratch, dot_dir, nodes_dir, cfg, flags=()):
        shards.append(({p.stem for p in src.iterdir()}, flags))
        return fake_joern()(joern, src, scratch, dot_dir, nodes_dir, cfg, flags)

    monkeypatch.setattr(je, "resolve_joern", lambda _cfg: paths / "joern")
    monkeypatch.setattr(je, "_run_joern", run)
    recs = [php_record(i, project=("php" if i % 2 else "linux")) for i in range(6)]
    je.export(cfg, recs)
    by_fid = {r.fid: r.project for r in recs}
    for fids, _flags in shards:
        if fids == {"canary"}:
            continue
        assert len({by_fid[f] == "php" for f in fids}) == 1


def test_changing_a_profile_reruns_exactly_its_functions(paths, cfg, monkeypatch, tmp_path):
    """A status recorded under other definitions would describe another parse."""
    monkeypatch.setattr(je, "resolve_joern", lambda _cfg: paths / "joern")
    monkeypatch.setattr(je, "_run_joern", fake_joern())
    php, other = php_record(0), php_record(1, project="linux")
    je.export(cfg, [php, other])
    edited = tmp_path / "macros.yaml"
    edited.write_text(
        "profiles:\n  php:\n    projects: [php, php-src]\n"
        "    defines:\n      - {name: TSRMLS_DC, source: 'TSRM/TSRM.h'}\n"
    )
    cfg.graphs.parser_macros = edited
    ran = []
    inner = fake_joern()

    def run(joern, src, scratch, dot_dir, nodes_dir, cfg, flags=()):
        ran.extend(p.stem for p in src.iterdir())
        return inner(joern, src, scratch, dot_dir, nodes_dir, cfg, flags)

    monkeypatch.setattr(je, "_run_joern", run)
    je.export(cfg, [php, other])
    assert set(ran) - {"canary"} == {php.fid}


def test_the_macro_file_cites_a_source_for_every_define():
    from agentic_filter.config import ROOT, load_parser_macros

    macros = load_parser_macros(ROOT / "configs" / "parser_macros.yaml")
    defines = [d for p in macros.profiles.values() for d in p.defines]
    assert defines
    assert all(d.source.strip() for d in defines)
    assert len({d.name for d in defines}) == len(defines)


def test_an_empty_define_value_is_refused():
    """c2cpg crashes on --define NAME=; an empty expansion is spelled by omission."""
    from pydantic import ValidationError

    from agentic_filter.config import ParserMacros

    with pytest.raises(ValidationError):
        ParserMacros.model_validate(
            {
                "profiles": {
                    "x": {"projects": ["p"], "defines": [{"name": "A", "value": "", "source": "h"}]}
                }
            }
        )


@REAL
def test_the_php_profile_recovers_a_tsrmls_signature(paths, cfg):
    """Without the profile c2cpg finds no method at all in this function."""
    body = (
        "static char *make_filename_safe(const char *filename TSRMLS_DC)\n{\n"
        '\tif (*filename && strncasecmp(filename, "file:", 5) == 0) {\n'
        "\t\treturn estrdup(filename);\n\t}\n"
        "\treturn expand_filepath(filename, NULL TSRMLS_CC);\n}\n"
    )
    php = Record(source=body, dataset="primevul", project="php-src")
    # A different function, not the same text: fids ignore whitespace.
    other = Record(
        source=body.replace("make_filename_safe", "safe_name"), dataset="primevul", project="nginx"
    )
    je.export(cfg, [php, other])
    status = je.read_status()
    assert status[php.fid] == je.OK
    assert status[other.fid] == je.PARSE_ERROR
    nodes = json.loads((je.NODES_DIR / f"{php.fid}.json").read_text())
    assert nodes["name"] == "make_filename_safe"
    calls = {n["name"] for n in nodes["nodes"] if n["label"] == "CALL"}
    assert {"strncasecmp", "estrdup", "expand_filepath"} <= calls


def test_duplicate_fids_are_refused(paths, cfg):
    body = "int f(void) { return 1; }"
    with pytest.raises(ValueError, match="duplicate fids"):
        je.export(cfg, [Record(source=body, dataset="t"), Record(source=body + "\n", dataset="t")])


def linked(name, calls=()):
    """A record defining `name` and calling each of `calls`."""
    body = " ".join(f"{c}(x);" for c in calls)
    return Record(source=f"int {name}(int x) {{ {body} return x; }}", dataset="t")


def test_no_shard_holds_a_function_beside_a_definition_it_calls():
    """A call that resolves to a neighbour's definition changed the caller's edges."""
    recs = [linked("helper"), linked("user", ["helper"]), linked("other", ["printf"])]
    recs += [linked(f"f{i}", ["helper"] if i % 3 == 0 else []) for i in range(30)]
    profile = dict.fromkeys((r.fid for r in recs), je.NO_PROFILE)
    plan = je.plan_shards(recs, profile, size=10)
    by_fid = {r.fid: r for r in recs}
    placed = [fid for _, fids in plan for fid in fids]
    assert sorted(placed) == sorted(by_fid)
    for _, fids in plan:
        assert len(fids) <= 10
        defs = set().union(*(je.link_names(by_fid[f].source)[0] for f in fids))
        for f in fids:
            _, calls = je.link_names(by_fid[f].source)
            own = je.link_names(by_fid[f].source)[0]
            assert not calls & (defs - own), f
    assert je.plan_shards(recs, profile, size=10) == plan


def test_two_definitions_of_one_name_may_share_a_shard():
    """1,989 Juliet records define goodG2B; keeping them apart is unaffordable."""
    recs = [
        Record(source=f"void goodG2B() {{ char b[{i}]; }}", dataset="juliet") for i in range(1, 6)
    ]
    plan = je.plan_shards(recs, dict.fromkeys((r.fid for r in recs), je.NO_PROFILE), size=10)
    assert len(plan) == 1


def test_the_plan_is_kept_and_reused_for_the_same_functions(paths, cfg, monkeypatch):
    monkeypatch.setattr(je, "resolve_joern", lambda _cfg: paths / "joern")
    monkeypatch.setattr(je, "_run_joern", fake_joern())
    recs = [linked("helper"), linked("user", ["helper"])]
    je.export(cfg, recs)
    saved = json.loads(je.SHARD_PLAN.read_text())
    assert saved["rule"] == je._PLAN_RULE
    assert sorted(f for s in saved["shards"] for f in s["fids"]) == sorted(r.fid for r in recs)

    def must_not_replan(*a, **k):
        raise AssertionError("the saved plan should have been reused")

    monkeypatch.setattr(je, "plan_shards", must_not_replan)
    je.export(cfg, recs)


def test_a_resume_runs_only_the_unfinished_members_of_a_planned_shard(paths, cfg, monkeypatch):
    monkeypatch.setattr(je, "resolve_joern", lambda _cfg: paths / "joern")
    recs = [linked(f"f{i}") for i in range(4)]
    je.append_status({recs[0].fid: (je.OK, "c", 1.0)})
    ran = []
    inner = fake_joern()

    def run(joern, src, scratch, dot_dir, nodes_dir, cfg, flags=()):
        ran.append(sorted(p.stem for p in src.iterdir()))
        return inner(joern, src, scratch, dot_dir, nodes_dir, cfg, flags)

    monkeypatch.setattr(je, "_run_joern", run)
    je.export(cfg, recs)
    assert sorted(r.fid for r in recs[1:]) in ran
    assert all(recs[0].fid not in batch for batch in ran)


LOSSY = "int f(int *d)\n{\n    int x = 1;\n    use(d);\n    x = x + 2;\n    done(x);\n}\n"


def lossy_in_c(c_lines, cpp_lines):
    """Sidecar lines per language: C resolves but misses some code lines."""
    return lambda fid, suffix, source: c_lines if suffix == ".c" else cpp_lines


def test_a_lossy_c_parse_is_replaced_by_a_more_complete_cpp_one(paths, cfg, monkeypatch):
    """C resolved goodG2B while dropping its delete[] and reference lines."""
    monkeypatch.setattr(je, "_run_joern", fake_joern(lines=lossy_in_c({1, 3, 4}, {1, 3, 4, 5, 6})))
    got = je._export_shard(paths / "joern", ["f"], {"f": LOSSY}, cfg, "s0")
    assert got["f"] == (je.OK, "c++", 1.0)
    assert je.DOT_DIR.joinpath("f.dot").exists()


def test_a_cpp_parse_no_more_complete_leaves_the_c_one(paths, cfg, monkeypatch):
    for cpp_lines in ({1, 3, 4}, {1, 3}):
        monkeypatch.setattr(je, "_run_joern", fake_joern(lines=lossy_in_c({1, 3, 4}, cpp_lines)))
        got = je._export_shard(paths / "joern", ["f"], {"f": LOSSY}, cfg, "s0")
        assert got["f"][:2] == (je.OK, "c"), cpp_lines
        assert got["f"][2] == pytest.approx(3 / 5)


def test_a_complete_c_parse_is_not_parsed_again(paths, cfg, monkeypatch):
    seen = []
    inner = fake_joern()

    def run(joern, src, scratch, dot_dir, nodes_dir, cfg, flags=()):
        seen.extend(p.suffix for p in src.iterdir())
        return inner(joern, src, scratch, dot_dir, nodes_dir, cfg, flags)

    monkeypatch.setattr(je, "_run_joern", run)
    je._export_shard(paths / "joern", ["f"], {"f": LOSSY}, cfg, "s0")
    assert seen == [".c"]


def test_line_coverage_counts_code_lines_only():
    src = (
        "int f(int a)\n{\n"
        "    /* a comment */\n"
        "    if (a)\n        g(a);\n    else\n        h(a);\n"
        "#ifdef ZTS\n    t(a);\n#endif\n"
        "out:\n    return a;\n}\n"
    )
    assert je.code_lines(src) == {1, 4, 5, 7, 12}
    assert je.line_coverage(src, {1, 4, 5, 7, 12}) == 1.0
    assert je.line_coverage(src, {1, 4, 12}) == pytest.approx(3 / 5)
    assert je.line_coverage("", set()) is None


CPP_ONLY = (
    "static void goodG2B()\n{\n    char * data;\n    char * &dataRef = data;\n"
    "    data = new char[100];\n    memset(data, 0x41, 99);\n    printLine(dataRef);\n"
    "    delete [] data;\n}\n"
)


@REAL
def test_cpp_statements_a_c_parse_drops_are_recovered(paths, cfg):
    """Parsed as C this resolves but loses the reference and the delete[]."""
    rec = Record(source=CPP_ONLY, dataset="juliet")
    je.export(cfg, [rec])
    row = je.read_rows()[rec.fid]
    assert (row["status"], row["lang"], row["line_coverage"]) == (je.OK, "c++", 1.0)
    nodes = json.loads((je.NODES_DIR / f"{rec.fid}.json").read_text())["nodes"]
    calls = {n["name"] for n in nodes if n["label"] == "CALL"}
    assert {"<operator>.delete", "<operator>.new"} <= calls
    assert any(n["label"] == "LOCAL" and "&dataRef" in n["code"] for n in nodes)


def test_the_paths_fixture_redirects_every_path_the_export_writes(paths):
    """A path left unpatched sends test output into the real data/ -- the shard
    plan was, and a test run with other functions would have replanned over it."""
    inputs = ("ROOT", "WORKDIR", "SCRIPT", "WORK", "GRAPHS")
    for name in dir(je):
        value = getattr(je, name)
        if isinstance(value, Path) and name.isupper() and name not in inputs:
            assert paths in value.parents, name
