"""Single entry point. Subcommands mirror the pipeline stages in BUILD_SPEC.md §11."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from pathlib import Path

from agentic_filter.config import ROOT, Config, load_config

DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
SMOKE_CONFIG = ROOT / "configs" / "smoke.yaml"

log = logging.getLogger("af")


def _pending(milestone: str) -> Callable[[Config, argparse.Namespace], None]:
    """Stub for a command not built yet, so `af --help` lists the real surface."""

    def run(cfg: Config, args: argparse.Namespace) -> None:
        raise NotImplementedError(f"'af {args.command}' is delivered in {milestone}")

    return run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="af", description="agentic-filter experiment harness")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    top = p.add_subparsers(dest="group", required=True)

    data = top.add_parser("data", help="ingest, dedup, split").add_subparsers(
        dest="sub", required=True
    )
    data.add_parser("ingest", help="sources -> functions.jsonl").set_defaults(
        command="data ingest", handler=_pending("M1")
    )
    data.add_parser("split", help="dedup + grouped stratified split").set_defaults(
        command="data split", handler=_pending("M1")
    )

    graphs = top.add_parser("graphs", help="joern export and PyG conversion").add_subparsers(
        dest="sub", required=True
    )
    graphs.add_parser("export", help="sharded joern PDG export, resumable").set_defaults(
        command="graphs export", handler=_pending("M2")
    )
    graphs.add_parser("build", help=".dot -> torch_geometric .pt").set_defaults(
        command="graphs build", handler=_pending("M3")
    )

    gate = top.add_parser("gate", help="train and score the stage-1 gates").add_subparsers(
        dest="sub", required=True
    )
    train = gate.add_parser("train", help="train g3 over all seeds")
    train.add_argument("--gate", default="g3", choices=["g3"])
    train.set_defaults(command="gate train", handler=_pending("M5"))
    score = gate.add_parser("score", help="write gate_scores/*.parquet")
    score.add_argument("--gate", default="all", choices=["all", "g0", "g1", "g2", "g3"])
    score.set_defaults(command="gate score", handler=_pending("M4"))

    audit = top.add_parser("audit", help="the single cached LLM pass").add_subparsers(
        dest="sub", required=True
    )
    audit.add_parser("estimate", help="token and cost preview, no spend").set_defaults(
        command="audit estimate", handler=_pending("M6")
    )
    run_audit = audit.add_parser("run", help="the one LLM pass over the audited splits")
    run_audit.add_argument("--yes", action="store_true", help="skip the cost confirmation prompt")
    run_audit.set_defaults(command="audit run", handler=_pending("M6"))

    ev = top.add_parser("eval", help="offline gate simulation").add_subparsers(
        dest="sub", required=True
    )
    ev.add_parser("simulate", help="sweep every gate over every threshold").set_defaults(
        command="eval simulate", handler=_pending("M7")
    )

    top.add_parser("report", help="tables and figures from a run").set_defaults(
        command="report", handler=_pending("M7")
    )
    top.add_parser("smoke", help="end-to-end on smoke.yaml with the mock provider").set_defaults(
        command="smoke", handler=_pending("M6")
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    path = SMOKE_CONFIG if args.command == "smoke" else args.config
    cfg = load_config(path)
    log.debug("config %s, run_id %s", path, cfg.run_id)
    args.handler(cfg, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
