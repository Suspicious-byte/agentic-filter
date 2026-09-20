"""Single entry point. Subcommands mirror the pipeline stages in BUILD_SPEC.md §11."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from agentic_filter.config import ROOT, Config, load_config
from agentic_filter.data import ingest_juliet, ingest_primevul
from agentic_filter.data.dedup import dedup
from agentic_filter.data.records import (
    FUNCTIONS_ALL_JSONL,
    FUNCTIONS_JSONL,
    SPLITS_JSON,
    fmt_counts,
    read_jsonl,
    write_jsonl,
)
from agentic_filter.data.split import apply_caps, assign, subsample, summarise, write_splits
from agentic_filter.graphs import dot_to_pyg, joern_export
from agentic_filter.graphs.features import load_vocab

DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
SMOKE_CONFIG = ROOT / "configs" / "smoke.yaml"

log = logging.getLogger("af")


def _pending(milestone: str) -> Callable[[Config, argparse.Namespace], None]:
    """Stub for a command not built yet, so `af --help` lists the real surface."""

    def run(cfg: Config, args: argparse.Namespace) -> None:
        raise NotImplementedError(f"'af {args.command}' is delivered in {milestone}")

    return run


def cmd_data_ingest(cfg: Config, args: argparse.Namespace) -> None:
    records = []
    for source in cfg.data.sources:
        if source == "juliet":
            got = ingest_juliet.ingest(cfg.data.juliet_cwes, cfg.data.max_loc)
        elif source == "primevul":
            got = ingest_primevul.ingest(cfg.data.max_loc)
        else:
            raise ValueError(f"no ingester for source {source!r}")
        log.info("%s: %d kept, excluded %s", source, len(got.records), fmt_counts(got.excluded))
        records.extend(got.records)

    n = write_jsonl(FUNCTIONS_ALL_JSONL, records)
    log.info("ingest: %d records -> %s", n, FUNCTIONS_ALL_JSONL)


def cmd_data_split(cfg: Config, args: argparse.Namespace) -> None:
    records = list(read_jsonl(FUNCTIONS_ALL_JSONL))
    log.info("loaded %d records", len(records))

    records, dups = dedup(records)
    log.info("dedup: %d kept, %s", len(records), fmt_counts(dups))

    rng = random.Random(cfg.seed)
    records, capped = apply_caps(records, cfg.data.source_caps, rng)
    if capped:
        log.info("source caps: %s dropped", fmt_counts(capped))
    if cfg.data.limit:
        before = len(records)
        records = subsample(records, cfg.data.limit, rng)
        log.info("limit %d: %d dropped", cfg.data.limit, before - len(records))

    fracs = {"train": cfg.data.split.train, "val": cfg.data.split.val, "test": cfg.data.split.test}
    assign(records, fracs, cfg.data.split.group_by, cfg.seed)
    summary = summarise(records)
    empty = [s for s in fracs if s not in summary]
    if empty:
        raise ValueError(
            f"split {empty} came out empty from {len(records)} records in "
            f"{len({r.group for r in records})} groups; too few groups to split"
        )

    write_splits(records, fracs, cfg.data.split.group_by, cfg.seed)
    write_jsonl(FUNCTIONS_JSONL, records)

    for name in fracs:
        s = summary[name]
        by = " ".join(
            f"{d}={v['n']}/{v['pos_rate']:.3f}" for d, v in sorted(s["by_dataset"].items())
        )
        log.info(
            "%s: %d functions, %d vulnerable (%.2f%%), %d groups, %s",
            name,
            s["n"],
            s["pos"],
            100 * s["pos_rate"],
            s["groups"],
            by,
        )
    log.info("split: %s and %s written", FUNCTIONS_JSONL, SPLITS_JSON)


def cmd_graphs_export(cfg: Config, args: argparse.Namespace) -> None:
    records = list(read_jsonl(FUNCTIONS_JSONL))
    totals = joern_export.export(cfg, records)
    log.info("joern export: %s", fmt_counts(totals))
    usable = totals[joern_export.OK]
    log.info(
        "usable pdg: %d/%d (%.1f%%), excluded %s",
        usable,
        len(records),
        100 * usable / len(records) if records else 0.0,
        fmt_counts(Counter({k: v for k, v in totals.items() if k != joern_export.OK})),
    )


def cmd_graphs_build(cfg: Config, args: argparse.Namespace) -> None:
    records = list(read_jsonl(FUNCTIONS_JSONL))
    vocab = load_vocab(ROOT / "configs" / "node_labels.yaml", ROOT / cfg.gates.g1.vocab)
    log.info("%s: %d feature dims", cfg.graphs.feature_version, vocab.dim)
    counts = dot_to_pyg.build(records, vocab)
    log.info("graphs build: %s", fmt_counts(counts))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="af", description="agentic-filter experiment harness")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    top = p.add_subparsers(dest="group", required=True)

    data = top.add_parser("data", help="ingest, dedup, split").add_subparsers(
        dest="sub", required=True
    )
    data.add_parser("ingest", help="sources -> functions_all.jsonl").set_defaults(
        command="data ingest", handler=cmd_data_ingest
    )
    data.add_parser("split", help="dedup + caps + grouped stratified split").set_defaults(
        command="data split", handler=cmd_data_split
    )

    graphs = top.add_parser("graphs", help="joern export and PyG conversion").add_subparsers(
        dest="sub", required=True
    )
    graphs.add_parser("export", help="sharded joern PDG export, resumable").set_defaults(
        command="graphs export", handler=cmd_graphs_export
    )
    graphs.add_parser("build", help=".dot -> torch_geometric .pt").set_defaults(
        command="graphs build", handler=cmd_graphs_build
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
