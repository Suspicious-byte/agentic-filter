import pytest

from agentic_filter.cli import build_parser, main

BUILT = [["data", "ingest"], ["data", "split"]]
PENDING = [
    ["graphs", "export"],
    ["graphs", "build"],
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
def test_data_commands_name_the_missing_input(argv):
    with pytest.raises(FileNotFoundError):
        main(argv)


def test_group_without_subcommand_is_an_error():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["data"])
