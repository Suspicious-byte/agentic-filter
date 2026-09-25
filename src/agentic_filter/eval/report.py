"""Tables and figures from a run (BUILD_SPEC §9.2)."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.figure import Figure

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
