import pytest

from agentic_filter import cli
from agentic_filter.cli import build_parser, main
from agentic_filter.data import ingest_juliet, ingest_primevul

BUILT = [
    ["data", "ingest"],
    ["data", "split"],
    ["graphs", "export"],
    ["graphs", "build"],
]
NEEDS_A_RUN = [
    ["gate", "train"],
    ["gate", "score", "--gate", "all"],
    ["audit", "estimate"],
    ["audit", "run", "--yes"],
    ["audit", "run", "--sample", "40"],
    ["audit", "develop", "--prompt-version", "v3"],
    ["eval", "simulate", "--run-id", "r"],
    ["report", "--run-id", "r"],
    ["smoke"],
]


def test_help_exits_clean():
    with pytest.raises(SystemExit) as e:
        build_parser().parse_args(["--help"])
    assert e.value.code == 0


@pytest.mark.parametrize("argv", BUILT + NEEDS_A_RUN)
def test_every_spec_command_parses(argv):
    assert build_parser().parse_args(argv).handler is not None


@pytest.mark.parametrize("sub", [["eval", "simulate"], ["report"]])
def test_evaluation_names_its_run(sub):
    with pytest.raises(SystemExit):
        build_parser().parse_args(sub)


@pytest.mark.parametrize("argv", BUILT)
def test_data_commands_name_the_missing_input(argv, tmp_path, monkeypatch):
    # Aimed at an empty tree rather than the default paths. Once data/ is
    # populated these commands succeed against the real corpus instead of
    # raising, and `data ingest` rewrites it as a side effect of the test run.
    monkeypatch.setattr(ingest_juliet, "RAW", tmp_path)
    monkeypatch.setattr(ingest_primevul, "RAW", tmp_path)
    monkeypatch.setattr(cli, "FUNCTIONS_ALL_JSONL", tmp_path / "functions_all.jsonl")
    monkeypatch.setattr(cli, "FUNCTIONS_JSONL", tmp_path / "functions.jsonl")
    with pytest.raises(FileNotFoundError):
        main(argv)


def test_group_without_subcommand_is_an_error():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["data"])


def test_an_incomplete_audit_exits_non_zero(tmp_path, monkeypatch):
    from agentic_filter.auditor import cache as cache_mod
    from agentic_filter.auditor.client import AccountError, Completion
    from agentic_filter.config import ROOT
    from agentic_filter.data.records import Record, write_jsonl

    monkeypatch.setattr(cache_mod, "CACHE", tmp_path / "cache")
    functions = tmp_path / "functions.jsonl"
    write_jsonl(
        functions,
        [
            Record(
                source=f"int f{i}(void) {{ return {i}; }}", label=0, dataset="juliet", split="test"
            )
            for i in range(3)
        ],
    )
    monkeypatch.setattr(cli, "FUNCTIONS_JSONL", functions)
    paid = tmp_path / "paid.yaml"
    paid.write_text(
        f"extends: {ROOT / 'configs' / 'default.yaml'}\n"
        "auditor:\n  provider: openai_compatible\n  base_url: http://fake\n"
    )

    class NoCredit:
        def complete(self, request, fid, attempt):
            raise AccountError("402: no credit")

    monkeypatch.setattr(cli, "provider_for", lambda auditor: NoCredit())
    with pytest.raises(SystemExit) as e:
        main(["--config", str(paid), "audit", "run", "--yes"])
    assert e.value.code == 1

    class Answers:
        def complete(self, request, fid, attempt):
            return Completion("VERDICT: SAFE", 5, 3, "stop", 0.0)

    monkeypatch.setattr(cli, "provider_for", lambda auditor: Answers())
    assert main(["--config", str(paid), "audit", "run", "--yes"]) == 0
