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
PENDING = [
    ["gate", "train", "--gate", "g3"],
    ["gate", "score", "--gate", "all"],
    ["audit", "estimate"],
    ["audit", "run", "--yes"],
    ["eval", "simulate"],
    ["report"],
    ["smoke"],
]


def test_help_exits_clean():
    with pytest.raises(SystemExit) as e:
        build_parser().parse_args(["--help"])
    assert e.value.code == 0


@pytest.mark.parametrize("argv", BUILT + PENDING)
def test_every_spec_command_parses(argv):
    assert build_parser().parse_args(argv).handler is not None


@pytest.mark.parametrize("argv", PENDING)
def test_unbuilt_commands_say_so(argv):
    with pytest.raises(NotImplementedError, match="delivered in M"):
        main(argv)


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
