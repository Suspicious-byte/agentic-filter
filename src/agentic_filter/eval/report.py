"""Tables and figures from a run (BUILD_SPEC §9.2)."""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib as mpl
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from agentic_filter.eval import bootstrap

# IEEE two-column: one column is 3.5 in, text 8 pt.
COLUMN_IN = 3.5
FONT_PT = 8
# Categorical slots in fixed order; checked for colour-vision-deficiency
# separation against a white page. Identity never rests on colour alone: every
# line is in the legend and the numbers are in the per-seed CSVs.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e4e4e0"


def _style(ax: Axes) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK, width=0.6, length=2.5)


def training_curves(g3_dir: Path, seeds: list[int], baseline: float) -> Path:
    """G3's per-epoch val AUC-PR and losses for every seed, as a vector PDF.

    `baseline` is the val prevalence, the AUC-PR of a gate that ranks nothing.
    """
    if len(seeds) > len(SERIES):
        raise ValueError(f"{len(seeds)} seeds, colours for {len(SERIES)}")
    with mpl.rc_context({"font.size": FONT_PT, "font.family": "serif", "pdf.fonttype": 42}):
        return _curves(g3_dir, seeds, baseline)


def _curves(g3_dir: Path, seeds: list[int], baseline: float) -> Path:
    fig = Figure(figsize=(COLUMN_IN, 3.6), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True)
    for seed, colour in zip(seeds, SERIES, strict=False):
        with (g3_dir / f"seed{seed}" / "curve.csv").open() as f:
            rows = list(csv.DictReader(f))
        epoch = [int(r["epoch"]) for r in rows]
        ap = [float(r["val_auc_pr"]) for r in rows]
        best = max(range(len(ap)), key=lambda i: (ap[i], -i))
        top.plot(epoch, ap, color=colour, linewidth=1.0, label=f"seed {seed}")
        top.plot(epoch[best], ap[best], "o", color=colour, markersize=3.5, mec="white", mew=0.6)
        bottom.plot(epoch, [float(r["train_loss"]) for r in rows], color=colour, linewidth=1.0)
        bottom.plot(
            epoch, [float(r["val_loss"]) for r in rows], color=colour, linewidth=1.0, linestyle="--"
        )
    top.axhline(baseline, color=MUTED, linewidth=0.8, linestyle=":")
    top.annotate(
        f"majority baseline {baseline:.3f}",
        xy=(0, baseline),
        xycoords=("axes fraction", "data"),
        xytext=(2, 2),
        textcoords="offset points",
        ha="left",
        va="bottom",
        color=MUTED,
        fontsize=FONT_PT - 1,
    )
    top.set_ylabel("val AUC-PR")
    top.legend(
        frameon=False,
        fontsize=FONT_PT - 1,
        ncol=3,
        loc="lower right",
        bbox_to_anchor=(1.0, 0.2),
        handlelength=1.5,
    )
    bottom.set_ylabel("weighted BCE")
    bottom.set_xlabel("epoch")
    bottom.plot([], [], color=MUTED, linewidth=1.0, label="train")
    bottom.plot([], [], color=MUTED, linewidth=1.0, linestyle="--", label="val")
    bottom.legend(frameon=False, fontsize=FONT_PT - 1, loc="upper right", handlelength=2)
    for ax in (top, bottom):
        _style(ax)
    out = g3_dir / "curves.pdf"
    fig.savefig(out)
    return out


MOCK_NOTE = (
    "MOCK VERDICTS: the auditor was MockProvider, whose verdicts are pseudo-random and "
    "independent of the label. Precision, recall and F1 therefore mean nothing, and "
    "recall retained follows each gate's own recall. These numbers check the "
    "evaluation code; they are not a result."
)
# A jump in functions saved at least this large between neighbouring
# thresholds is a block of tied scores: no operating point lies inside it.
TIE_GAP = 0.01
GATE_NAMES = {
    "g0": "G0 no filter",
    "g1": "G1 token scan",
    "g2": "G2 untrained GNN",
    "g3": "G3 trained GNN",
}
HEADLINE = ("functions_saved", "requests_saved", "recall_retained", "precision", "recall", "f1")


def _family(gate: str) -> str:
    return gate.split("_")[0]


def _fmt(v: float | None, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "N/A"
    return f"{100 * v:.1f}" if pct else f"{v:.3f}"


def _ci(ci: dict | None, pct: bool) -> str:
    if not ci or ci["lo"] is None:
        return "N/A"
    text = f"[{_fmt(ci['lo'], pct)}, {_fmt(ci['hi'], pct)}]"
    return text + (f" ({ci['undefined']} undefined)" if ci["undefined"] else "")


def _rows(points: list[dict], policy: str, target: float) -> list[dict]:
    """One row per gate family; G3's seeds become their mean and sd."""
    chosen = [p for p in points if p["policy"] == policy and p["target"] == target]
    rows = []
    for fam in sorted({_family(p["gate"]) for p in chosen}):
        members = [p for p in chosen if _family(p["gate"]) == fam]
        row: dict = {"gate": GATE_NAMES.get(fam, fam), "seeds": len(members) if fam == "g3" else ""}
        row["threshold"] = ", ".join(_fmt(p["threshold"]) for p in members)
        for key in HEADLINE:
            vals = [p.get("test", {}).get(key) for p in members]
            pct = key.endswith("_saved")
            if any(v is None for v in vals) or not vals:
                row[key] = "N/A"
            elif len(vals) > 1:
                m, sd = statistics.mean(vals), statistics.stdev(vals)
                row[key] = f"{_fmt(m, pct)} ± {_fmt(sd, pct)}"
            else:
                row[key] = _fmt(vals[0], pct)
            if len(members) == 1 and "ci" in members[0]:
                row[key] += " " + _ci(members[0]["ci"].get(key), pct)
        row["val_recall_retained"] = ", ".join(
            _fmt(p.get("val", {}).get("recall_retained")) for p in members
        )
        rows.append(row)
    return rows


def _latex(rows: list[dict], caption: str) -> str:
    cols = list(rows[0]) if rows else []

    def esc(s: object) -> str:
        return str(s).replace("%", r"\%").replace("_", r"\_").replace("±", r"$\pm$")

    lines = [
        r"\begin{table}[t]",
        r"\centering\scriptsize",
        r"\begin{tabular}{" + "l" * len(cols) + "}",
        r"\hline",
        " & ".join(esc(c) for c in cols) + r" \\",
        r"\hline",
        *(" & ".join(esc(r[c]) for c in cols) + r" \\" for r in rows),
        r"\hline",
        r"\end{tabular}",
        r"\caption{" + esc(caption) + "}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def tables(run_dir: Path, run_id: str, out: Path, targets: list[float], mock: bool) -> list[Path]:
    """Headline tables per recall-retained target, their unparseable-as-
    vulnerable sensitivity, and every operating point, seed and interval."""
    points = json.loads((run_dir / "eval" / "points.json").read_text())
    prefix = "MOCK_" if mock else ""
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for policy, tag in (("safe", "headline"), ("vulnerable", "sensitivity_unparseable")):
        for target in targets:
            rows = _rows(points, policy, target)
            name = f"{prefix}{tag}_r{round(100 * target)}"
            caption = (
                f"Run {run_id}. Operating point per gate: the threshold saving the most "
                f"functions on val with recall retained at least {target:.2f}, applied "
                f"unchanged to test; test results as measured. Percentages for the savings; "
                f"95% bootstrap intervals over test functions in brackets. G3 is the mean "
                f"and standard deviation over its seeds, each with its own threshold: a "
                f"spread across training runs, not a confidence interval; each seed's "
                f"bootstrap intervals are in operating_points.csv. Unparseable verdicts "
                f"counted {'safe' if policy == 'safe' else 'vulnerable'}."
            )
            if mock:
                caption = MOCK_NOTE + " " + caption
            pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
            (out / f"{name}.tex").write_text(_latex(rows, caption))
            written += [out / f"{name}.csv", out / f"{name}.tex"]
    flat = []
    for p in points:
        for split in ("val", "test"):
            flat.append(
                {
                    "gate": p["gate"],
                    "policy": p["policy"],
                    "target": p["target"],
                    "threshold": p["threshold"],
                    "split": split,
                    **p.get(split, {}),
                    # Bootstrap intervals exist for a chosen test point only;
                    # the columns are always there, empty otherwise.
                    **{
                        f"{k}_ci_{part}": (
                            p.get("ci", {}).get(k, {}) if split == "test" else {}
                        ).get(part)
                        for k in bootstrap.KEYS
                        for part in ("lo", "hi", "undefined")
                    },
                }
            )
    pd.DataFrame(flat).to_csv(out / f"{prefix}operating_points.csv", index=False)
    written.append(out / f"{prefix}operating_points.csv")
    for src in ("breakdown.csv", "no_graph.csv"):
        dst = out / f"{prefix}{src}"
        dst.write_text((run_dir / "eval" / src).read_text())
        written.append(dst)
    return written


def pareto(run_dir: Path, run_id: str, out: Path, mock: bool) -> Path:
    """Functions not sent (x) against recall retained (y) on test, one curve per
    gate, each G3 seed its own thin line; G0 is the point (0, 1). Markers are
    the val-chosen operating points as measured on test."""
    with mpl.rc_context({"font.size": FONT_PT, "font.family": "serif", "pdf.fonttype": 42}):
        return _pareto(run_dir, run_id, out, mock)


def _pareto(run_dir: Path, run_id: str, out: Path, mock: bool) -> Path:
    sweeps = pd.read_parquet(run_dir / "eval" / "sweeps.parquet")
    points = json.loads((run_dir / "eval" / "points.json").read_text())
    test = sweeps[(sweeps.split == "test") & (sweeps.policy == "safe")]
    fig = Figure(figsize=(COLUMN_IN, 2.8), layout="constrained")
    ax = fig.subplots()
    colour = {"g1": SERIES[0], "g2": SERIES[1], "g3": SERIES[2]}
    marker = {0.95: "o", 0.90: "^"}
    labelled = set()
    for gate in sorted(test.gate.unique()):
        fam = _family(gate)
        if fam == "g0":
            continue
        df = test[test.gate == gate].sort_values("threshold").dropna(subset=["recall_retained"])
        thin = fam == "g3"
        x, y = 100 * df.functions_saved.to_numpy(), df.recall_retained.to_numpy()
        style = {
            "color": colour[fam],
            "linewidth": 0.6 if thin else 1.0,
            "alpha": 0.7 if thin else 1.0,
        }
        for i in range(len(x) - 1):
            tied = x[i + 1] - x[i] >= 100 * TIE_GAP
            ax.plot(x[i : i + 2], y[i : i + 2], linestyle=":" if tied else "-", **style)
        ax.plot([], [], label=None if fam in labelled else GATE_NAMES[fam], **style)
        labelled.add(fam)
    for p in points:
        fam = _family(p["gate"])
        if p["policy"] != "safe" or fam == "g0" or "test" not in p:
            continue
        t = p["test"]
        if t["functions_saved"] is None or t["recall_retained"] is None:
            continue
        ax.plot(
            100 * t["functions_saved"],
            t["recall_retained"],
            marker.get(p["target"], "s"),
            color=colour[fam],
            markersize=3.5,
            mec="white",
            mew=0.5,
        )
    ax.plot(0, 1, "D", color=INK, markersize=3.5, label=GATE_NAMES["g0"])
    for target, m in marker.items():
        ax.plot([], [], m, color=MUTED, markersize=3.5, label=f"chosen on val, target {target:.2f}")
    ax.plot([], [], ":", color=MUTED, linewidth=1.0, label="tied scores: no point between")
    ax.set_xlabel("functions not sent to the auditor (%)")
    ax.set_ylabel("recall retained")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=FONT_PT - 2, loc="lower left")
    ax.set_title(f"test, run {run_id}", fontsize=FONT_PT - 1, color=MUTED)
    if mock:
        ax.text(
            0.5,
            0.55,
            "MOCK VERDICTS\nchecks the evaluation code only",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=FONT_PT + 1,
            color=MUTED,
            alpha=0.5,
        )
    _style(ax)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{'MOCK_' if mock else ''}pareto_test.pdf"
    fig.savefig(path)
    return path
