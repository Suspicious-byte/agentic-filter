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
