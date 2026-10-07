"""Single entry point. Subcommands mirror the pipeline stages in BUILD_SPEC.md §11."""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from agentic_filter import runs, smoke
from agentic_filter.auditor import clean, run_audit
from agentic_filter.auditor.cache import Ledger, namespace
from agentic_filter.auditor.client import MockProvider, provider_for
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
from agentic_filter.eval import report, simulate
from agentic_filter.eval.report import training_curves
from agentic_filter.gates.base import Gate, Sample, samples
from agentic_filter.gates.g0_nofilter import NoFilter
from agentic_filter.gates.g1_token import TokenScan
from agentic_filter.gates.g2_untrained_gnn import UntrainedGNN
from agentic_filter.gates.g3_trained_gnn import TrainedGNN, sigmoid
from agentic_filter.graphs import dot_to_pyg, joern_export
from agentic_filter.graphs.features import load_vocab

DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
SMOKE_CONFIG = ROOT / "configs" / "smoke.yaml"

log = logging.getLogger("af")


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


def _gate(name: str, cfg: Config) -> Gate:
    if name == "g0":
        return NoFilter()
    if name == "g1":
        return TokenScan(ROOT / cfg.gates.g1.vocab, cfg.gates.g1.length_normalised)
    vocab = load_vocab(ROOT / "configs" / "node_labels.yaml", ROOT / cfg.gates.g1.vocab)
    return UntrainedGNN(vocab, cfg.gates.g2.channels, cfg.gates.gnn.hidden, cfg.gates.gnn.layers)


def _write_scores(path: Path, fids: list[str], scores: list[float]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    pd.DataFrame({"fid": fids, "score": scores}).to_parquet(tmp, index=False)
    tmp.replace(path)


def _open_run(cfg: Config, args: argparse.Namespace) -> tuple[Config, dict, list, set, Any]:
    """Load the corpus and build, refuse a stale build, and open or check the run."""
    if args.run_id:
        cfg = cfg.model_copy(update={"run_id": args.run_id})
    records = list(read_jsonl(FUNCTIONS_JSONL))
    build = json.loads((dot_to_pyg.PT_DIR / dot_to_pyg.MANIFEST).read_text())
    vocab = load_vocab(ROOT / "configs" / "node_labels.yaml", ROOT / cfg.gates.g1.vocab)
    if build["build_key"] != dot_to_pyg.build_key(vocab):
        raise ValueError(
            f"graph build {build['build_key']} predates the current vocabulary or code "
            f"({dot_to_pyg.build_key(vocab)}); run af graphs build"
        )
    in_build = set(build["labels"])
    manifest = runs.open_run(cfg, bool(args.run_id), runs.inputs(build))
    return cfg, manifest, records, in_build, vocab


def _g3_gates(cfg: Config, dim: int) -> list[TrainedGNN]:
    g = cfg.gates
    return [
        TrainedGNN(dim, g.gnn, g.g3, seed, cfg.run_dir / "g3" / f"seed{seed}")
        for seed in g.g3.seeds
    ]


def _g3_config(cfg: Config) -> dict[str, Any]:
    return {
        "gnn": cfg.gates.gnn.model_dump(mode="json"),
        "g3": cfg.gates.g3.model_dump(mode="json"),
    }


def _import_g3(cfg: Config, manifest: dict, source_id: str) -> None:
    """Copy G3's trained seeds from another run computed from the same inputs
    and G3 settings, instead of training them again. The source is only read."""
    source = cfg.run_dir.parent / source_id
    theirs = json.loads((source / runs.MANIFEST).read_text())
    moved = sorted(
        k for k in manifest["inputs"] if theirs["inputs"].get(k) != manifest["inputs"][k]
    )
    if moved:
        raise ValueError(f"run {source_id} was computed from other inputs: {moved}")
    for section in ("gnn", "g3"):
        if theirs["config"]["gates"][section] != manifest["config"]["gates"][section]:
            raise ValueError(f"run {source_id}: gates.{section} differs from this run's")
    for seed in cfg.gates.g3.seeds:
        stage = f"g3/seed{seed}"
        if stage in manifest["stages"]:
            log.info("%s: in this run already", stage)
            continue
        src = source / "g3" / f"seed{seed}"
        if stage not in theirs["stages"] or not (src / "done.json").exists():
            raise ValueError(f"run {source_id} has no finished {stage}")
        dst = cfg.run_dir / "g3" / f"seed{seed}"
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("best.pt", "curve.csv", "done.json"):
            shutil.copy2(src / name, dst / name)
        done = json.loads((dst / "done.json").read_text())
        runs.record_stage(
            cfg,
            manifest,
            stage,
            {
                "config": _g3_config(cfg),
                **done,
                "imported_from": {
                    "run": source_id,
                    "trained_at": theirs["stages"][stage]["at"],
                    "trained_by": theirs["stages"][stage]["git_sha"],
                    "best_sha256": runs.sha256(dst / "best.pt"),
                },
            },
        )
        log.info("%s: imported from run %s", stage, source_id)


def cmd_gate_train(cfg: Config, args: argparse.Namespace) -> None:
    cfg, manifest, records, in_build, vocab = _open_run(cfg, args)
    if args.from_run:
        _import_g3(cfg, manifest, args.from_run)

    def with_graphs(split: str) -> list[Sample]:
        found = samples([r for r in records if r.split == split], in_build, True)
        return [s for s in found if s.graph is not None]

    train, val = with_graphs("train"), with_graphs("val")
    log.info(
        "g3: %d train graphs (%d vulnerable), %d val graphs (%d vulnerable)",
        len(train),
        sum(s.record.label for s in train),
        len(val),
        sum(s.record.label for s in val),
    )
    for gate in _g3_gates(cfg, vocab.dim):
        stage = f"g3/seed{gate.seed}"
        runs.check_stage(manifest, stage, _g3_config(cfg))
        if gate.trained() and stage in manifest["stages"]:
            log.info("%s: trained already, %s", stage, gate.out)
            continue
        gate.fit(train, val)
        runs.record_stage(cfg, manifest, stage, {"config": _g3_config(cfg), **gate.info})
        log.info(
            "%s: best val auc-pr %.4f at epoch %d of %d (%s)",
            stage,
            gate.info["best_val_auc_pr"],
            gate.info["best_epoch"],
            gate.info["epochs_run"],
            gate.info["stopped"],
        )
    baseline = sum(s.record.label for s in val) / len(val)
    figure = training_curves(cfg.run_dir / "g3", cfg.gates.g3.seeds, baseline)
    log.info("g3: training curves %s; run %s", figure, cfg.run_dir)


def cmd_gate_score(cfg: Config, args: argparse.Namespace) -> None:
    cfg, manifest, records, in_build, vocab = _open_run(cfg, args)
    splits = cfg.auditor.audit_splits
    cohort = runs.cohort(records, splits, in_build, joern_export.read_status())
    cohort_digest = runs.fix_cohort(cfg, cohort)
    for s in splits:
        log.info(
            "cohort %s: %d with a graph, %d without (%d vulnerable): %s",
            s,
            len(cohort["members"][s]),
            sum(cohort["outside"][s].values()),
            cohort["vulnerable_outside"][s],
            fmt_counts(Counter(cohort["outside"][s])),
        )

    gates: list[Gate] = [_gate(n, cfg) for n in ("g0", "g1", "g2") if args.gate in ("all", n)]
    if args.gate in ("all", "g3"):
        g3 = _g3_gates(cfg, vocab.dim)
        untrained = [g.seed for g in g3 if not g.trained()]
        if not untrained:
            torch.set_num_threads(cfg.gates.g3.threads)
            gates += g3
        elif args.gate == "g3":
            raise ValueError(f"g3 seeds {untrained} are not trained in this run; af gate train")
        else:
            log.info("g3: seeds %s not trained in this run; not scored", untrained)
    train = [r for r in records if r.split == "train"]
    val = [r for r in records if r.split == "val"]
    target = [r for r in records if r.split in splits]
    out = cfg.run_dir / "gate_scores"
    out.mkdir(exist_ok=True)
    target_graphs: list[Sample] = []
    for gate in gates:
        name = gate.name
        graphs = name not in ("g0", "g1")
        g3 = name.startswith("g3")
        if g3:
            # Every seed is trained already, so fit only loads its best checkpoint.
            gate.fit([], [])
        else:
            gate.fit(samples(train, in_build, graphs), samples(val, in_build, graphs))
        if graphs:
            if not target_graphs:
                target_graphs = [s for s in samples(target, in_build, True) if s.graph is not None]
            todo = target_graphs
        else:
            todo = samples(target, in_build, False)
        if g3:
            # The logits are kept beside the checkpoint for diagnostics; the
            # scores are their sigmoid, so one forward pass gives both.
            logits = [gate.logit(s) for s in todo]
            scores = [sigmoid(z) for z in logits]
        else:
            scores = [gate.score(s) for s in todo]
        bad = [s.record.fid for s, x in zip(todo, scores, strict=True) if not 0.0 <= x <= 1.0]
        if bad:
            raise ValueError(f"{name}: {len(bad)} scores outside [0, 1], first {bad[0]}")
        fids = [s.record.fid for s in todo]
        if graphs and set(fids) != {f for s in splits for f in cohort["members"][s]}:
            raise ValueError(f"{name}: scored functions are not the cohort")
        stage = f"gate_scores/{name}"
        info = {
            "scores": f"{stage}.parquet",
            "cohort_sha256": cohort_digest,
            "n": {s: sum(r.record.split == s for r in todo) for s in splits},
            "distinct": len(set(scores)),
            "config": {"g1": cfg.gates.g1.model_dump(mode="json")} if name == "g1" else {},
        }
        calibration = None
        if g3:
            info["config"] = _g3_config(cfg)
            info["saturated"] = sum(x in (0.0, 1.0) for x in scores)
            info["logits"] = str((gate.out / "logits.parquet").relative_to(cfg.run_dir))
        elif graphs:
            info["config"] = {
                "gnn": cfg.gates.gnn.model_dump(mode="json"),
                "g2": cfg.gates.g2.model_dump(mode="json"),
            }
            raws = [gate.raw(s) for s in todo]
            calibration = {"fit_split": "train", "n": gate.n_fit, "lo": gate.lo, "hi": gate.hi}
            info["calibration"] = calibration
            info["clipped"] = {
                "below": sum(x < gate.lo for x in raws),
                "above": sum(x > gate.hi for x in raws),
            }
        # Every check before anything is written: a refused stage leaves the run as it was.
        runs.check_stage(manifest, stage, info["config"], calibration)
        path = out / f"{name}.parquet"
        if stage in manifest["stages"]:
            prior = pd.read_parquet(path)
            if prior.fid.tolist() != fids or prior.score.tolist() != scores:
                raise ValueError(f"{name}: scores differ from the run's; score it in a new run")
        _write_scores(path, fids, scores)
        if g3:
            tmp = gate.out / ".logits.parquet.tmp"
            pd.DataFrame({"fid": fids, "logit": logits}).to_parquet(tmp, index=False)
            tmp.replace(gate.out / "logits.parquet")
        runs.record_stage(cfg, manifest, stage, info)
        log.info(
            "%s: %s scored, %d distinct, min %.4f, max %.4f -> %s",
            name,
            " ".join(f"{s}={k}" for s, k in info["n"].items()),
            info["distinct"],
            min(scores),
            max(scores),
            out / f"{name}.parquet",
        )
    log.info("run %s", cfg.run_dir)


def cmd_audit_estimate(cfg: Config, args: argparse.Namespace) -> None:
    est = run_audit.estimate(cfg, list(read_jsonl(FUNCTIONS_JSONL)))
    a = cfg.auditor
    log.info(
        "audit estimate, %s/%s: %d functions in %s, %d cached, %d to audit",
        a.provider,
        a.model,
        est["functions"],
        "+".join(a.audit_splits),
        est["cached"],
        est["to_audit"],
    )
    log.info(
        "from %d sampled requests, mean %.0f characters: about %d prompt and %d completion "
        "tokens (assuming %.1f characters a token and %d completion tokens a function)",
        est["sample"],
        est["mean_request_chars"],
        est["est_prompt_tokens"],
        est["est_completion_tokens"],
        a.estimate.chars_per_token,
        a.estimate.completion_tokens,
    )
    log.info(
        "estimated $%.2f; first attempts cannot exceed $%.2f; spent before $%.4f in %d "
        "requests; ceilings $%.2f and %d requests",
        est["est_cost_usd"],
        est["bound_first_attempts_usd"],
        est["spent_before_usd"],
        est["requests_before"],
        a.max_cost_usd,
        a.max_calls,
    )
    if est["measured_from"]:
        log.info(
            "measured on the %d functions audited so far: %.0f prompt and %.0f completion "
            "tokens a function, %.1f%% repaired; the %d left would cost $%.2f at that rate",
            est["measured_from"],
            est["measured_prompt_tokens"],
            est["measured_completion_tokens"],
            100 * est["measured_repair_rate"],
            est["to_audit"],
            est["measured_cost_usd"],
        )


def _fail_if_incomplete(what: str, left: int, s: dict) -> None:
    """Exit non-zero when a pass left functions without a verdict, so that
    nothing run after it takes it for a finished audit."""
    if not (s["errors"] or s["ceiling"] or s["halted"]):
        return
    log.error(
        "%s: incomplete, %d functions still without a verdict: errors %s; ceiling %s; %s. "
        "The same command sends only what is missing.",
        what,
        left,
        s["errors"] or "none",
        s["ceiling"] or "not reached",
        f"halted by the account: {s['halted']}" if s["halted"] else "not halted",
    )
    raise SystemExit(1)


def cmd_audit_run(cfg: Config, args: argparse.Namespace) -> None:
    manifest = None
    if args.run_id:
        cfg, manifest, _, _, _ = _open_run(cfg, args)
        if manifest["config"]["auditor"] != cfg.auditor.model_dump(mode="json"):
            raise ValueError(f"run {cfg.run_id}: auditor config differs from the run's")
    provider = provider_for(cfg.auditor)
    summary = run_audit.run(
        cfg, list(read_jsonl(FUNCTIONS_JSONL)), provider, args.yes, sample=args.sample
    )
    summary["provider_calls"] = (
        provider.calls if isinstance(provider, MockProvider) else summary["requests"]
    )
    if manifest is not None:
        a = cfg.auditor
        n = 1 + sum(k.startswith("audit/") for k in manifest["stages"])
        cache = namespace(a.provider, a.model, a.prompt_version)
        runs.record_stage(cfg, manifest, f"audit/{n}", {"cache": str(cache), **summary})
    if summary["confirmed"]:
        _fail_if_incomplete("audit", summary["left"], summary)


def _evaluated_run(cfg: Config, args: argparse.Namespace) -> tuple[Config, dict, list]:
    """The run, checked to hold the inputs, auditor and eval settings in use now."""
    cfg, manifest, records, _, _ = _open_run(cfg, args)
    for section in ("auditor", "eval"):
        if manifest["config"][section] != getattr(cfg, section).model_dump(mode="json"):
            raise ValueError(f"run {cfg.run_id}: {section} config differs from the run's")
    return cfg, manifest, records


def cmd_eval_simulate(cfg: Config, args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    cfg, manifest, records = _evaluated_run(cfg, args)
    summary = simulate.evaluate(cfg, cfg.run_dir, records)
    a = cfg.auditor
    ns = namespace(a.provider, a.model, a.prompt_version)
    info = {
        "config": {"eval": cfg.eval.model_dump(mode="json")},
        "mock": a.provider == "mock",
        "provider": a.provider,
        "model": a.model,
        "prompt_version": a.prompt_version,
        "clean_version": clean.VERSION,
        "cache": str(ns),
        # Spend as the ledger has it: confirmed charges apart from requests
        # whose outcome is unknown.
        "ledger": Ledger(ns).summary(),
        "wall_clock_s": round(time.monotonic() - t0, 1),
        **summary,
    }
    runs.record_stage(cfg, manifest, "eval", info)
    log.info(
        "eval: %s; cohort %s, no graph %s; verdicts %s; outputs in %s",
        " ".join(summary["gates"]),
        summary["cohort"],
        summary["no_graph"],
        summary["verdicts"],
        cfg.run_dir / simulate.EVAL_DIR,
    )


def cmd_report(cfg: Config, args: argparse.Namespace) -> None:
    cfg, manifest, _ = _evaluated_run(cfg, args)
    if "eval" not in manifest["stages"]:
        raise ValueError(f"run {cfg.run_id} has no eval stage; af eval simulate first")
    mock = manifest["stages"]["eval"]["mock"]
    # results/tables and results/figures, beside results/runs.
    results = cfg.run_dir.parents[1]
    tables = report.tables(
        cfg.run_dir,
        cfg.run_id,
        results / "tables" / cfg.run_id,
        cfg.eval.recall_retained_targets,
        mock,
    )
    figure = report.pareto(cfg.run_dir, cfg.run_id, results / "figures" / cfg.run_id, mock)
    written = [*tables, figure]
    runs.record_stage(
        cfg,
        manifest,
        "report",
        {"mock": mock, "outputs": [str(p.relative_to(results.parent)) for p in written]},
    )
    log.info("report: %d files%s, %s", len(written), " (mock verdicts)" if mock else "", figure)


def cmd_audit_develop(cfg: Config, args: argparse.Namespace) -> None:
    def pct(v: float | None) -> str:
        return "N/A" if v is None else f"{100 * v:.1f}%"

    report = run_audit.develop(
        cfg,
        list(read_jsonl(FUNCTIONS_JSONL)),
        provider_for(cfg.auditor),
        args.prompt_version,
        args.yes,
        final=args.final,
    )
    if not report.get("confirmed", True):
        return
    for ds, g in report["groups"].items():
        log.info(
            "develop %s, %s: catches %s of %d vulnerable, flags %s of %d safe; at train's "
            "prevalence %s it would say VULNERABLE to %s, right %s of the time",
            report["prompt_version"],
            ds,
            pct(g["tpr"]),
            g["positives"],
            pct(g["fpr"]),
            g["negatives"],
            pct(g["train_prevalence"]),
            pct(g["flag_rate"]),
            pct(g["precision"]),
        )
    e = report["expected_val_test"] or {}
    log.info(
        "develop %s: expected on val and test: VULNERABLE %s, precision %s, recall %s, "
        "F1 %s; %d unparseable, %d repaired, %.0f prompt and %.0f completion tokens a "
        "function; spent $%.4f; errors %s",
        report["prompt_version"],
        pct(e.get("flag_rate")),
        pct(e.get("precision")),
        pct(e.get("recall")),
        pct(e.get("f1")),
        report["unparseable"],
        report["repaired"],
        report["mean_prompt_tokens"] or 0,
        report["mean_completion_tokens"] or 0,
        report["ledger"]["confirmed_usd"],
        report["errors"] or "none",
    )
    log.info(
        "develop %s (%s sample): answered by %s",
        report["prompt_version"],
        report["tree"],
        ", ".join(f"{k} ({n})" for k, n in report["served"].items()) or "nothing yet",
    )
    _fail_if_incomplete("develop", report["sample"] - report["audited"], report)


def cmd_smoke(cfg: Config, args: argparse.Namespace) -> None:
    result = smoke.smoke(cfg, SMOKE_CONFIG)
    if not all(result["checks"].values()):
        raise SystemExit(1)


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
    train.add_argument("--run-id", help="add to or resume this existing run")
    train.add_argument(
        "--from-run",
        help="reuse G3's trained seeds from this run, if its inputs and G3 settings match",
    )
    train.set_defaults(command="gate train", handler=cmd_gate_train)
    score = gate.add_parser("score", help="write gate_scores/*.parquet")
    score.add_argument("--gate", default="all", choices=["all", "g0", "g1", "g2", "g3"])
    score.add_argument("--run-id", help="add to this existing run instead of starting one")
    score.set_defaults(command="gate score", handler=cmd_gate_score)

    audit = top.add_parser("audit", help="the single cached LLM pass").add_subparsers(
        dest="sub", required=True
    )
    audit.add_parser("estimate", help="token and cost preview, no spend").set_defaults(
        command="audit estimate", handler=cmd_audit_estimate
    )
    run_p = audit.add_parser("run", help="the one LLM pass over the audited splits")
    run_p.add_argument("--yes", action="store_true", help="skip the cost confirmation prompt")
    run_p.add_argument("--run-id", help="record this pass in an existing run")
    run_p.add_argument(
        "--sample",
        type=int,
        help="a pilot: audit only this many functions, drawn at random, to measure the cost",
    )
    run_p.set_defaults(command="audit run", handler=cmd_audit_run)
    dev = audit.add_parser(
        "develop", help="judge a prompt version on train functions, before val and test"
    )
    dev.add_argument("--prompt-version", required=True, help="the prompt to judge, e.g. v3")
    dev.add_argument("--yes", action="store_true", help="skip the cost confirmation prompt")
    dev.add_argument(
        "--final",
        action="store_true",
        help="the one confirmation of a frozen setup, on fresh train functions",
    )
    dev.set_defaults(command="audit develop", handler=cmd_audit_develop)

    ev = top.add_parser("eval", help="offline gate simulation").add_subparsers(
        dest="sub", required=True
    )
    sim = ev.add_parser("simulate", help="sweep every gate over every threshold")
    sim.add_argument("--run-id", required=True, help="the run whose gate scores to evaluate")
    sim.set_defaults(command="eval simulate", handler=cmd_eval_simulate)

    rep = top.add_parser("report", help="tables and figures from a run")
    rep.add_argument("--run-id", required=True, help="the evaluated run to report")
    rep.set_defaults(command="report", handler=cmd_report)
    top.add_parser("smoke", help="end-to-end on smoke.yaml with the mock provider").set_defaults(
        command="smoke", handler=cmd_smoke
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
