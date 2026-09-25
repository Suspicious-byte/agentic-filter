"""Trains G3, one seed at a time (BUILD_SPEC §7.4).

Train split only; the stopping epoch is chosen on val AUC-PR; test is refused.
After every epoch the whole training state is saved -- weights, optimiser,
schedule, the global and shuffle random states and the curve -- so a stopped
seed continues from its last epoch and, on CPU, ends bit-identical to one that
never stopped. A finished seed is never trained again.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import time
from pathlib import Path
from typing import Any

import torch
from torch_geometric.loader import DataLoader

from agentic_filter.config import G3Config, GnnConfig, git_sha
from agentic_filter.eval.metrics import auc_pr
from agentic_filter.gates.base import Sample
from agentic_filter.gates.model import GateGCN

log = logging.getLogger(__name__)

BEST = "best.pt"
STATE = "state.pt"
CURVE = "curve.csv"
DONE = "done.json"
CURVE_FIELDS = ("epoch", "lr", "train_loss", "val_loss", "val_auc_pr", "seconds")


def pos_weight(train: list[Sample]) -> float:
    """Negatives per positive in train, the BCE weight on the positive class."""
    pos = sum(s.record.label for s in train)
    if pos == 0:
        raise ValueError("train holds no vulnerable function")
    return (len(train) - pos) / pos


def _graphs(found: list[Sample], split: str) -> list[Any]:
    wrong = [s.record.fid for s in found if s.record.split != split]
    if wrong:
        raise ValueError(
            f"{len(wrong)} functions outside {split} given as {split}, first {wrong[0]}"
        )
    missing = [s.record.fid for s in found if s.graph is None]
    if missing:
        raise ValueError(f"{len(missing)} {split} functions without a graph, first {missing[0]}")
    return [s.graph for s in found]


def _save(obj: Any, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _curve_csv(rows: list[dict[str, float]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CURVE_FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


@torch.no_grad()
def _evaluate(
    model: GateGCN, loader: DataLoader, loss_fn: torch.nn.Module, device: str
) -> tuple[float, float]:
    model.eval()
    logits, labels = [], []
    for b in loader:
        b = b.to(device)
        logits.append(model(b.x, b.edge_index, b.batch).cpu())
        labels.append(b.y.float().cpu())
    z, y = torch.cat(logits), torch.cat(labels)
    return float(loss_fn(z, y)), auc_pr(y.int().tolist(), z.tolist())


def train_seed(
    train: list[Sample],
    val: list[Sample],
    dim: int,
    gnn: GnnConfig,
    g3: G3Config,
    seed: int,
    out: Path,
) -> dict[str, Any]:
    """Train one seed into `out`, or finish or return one already there."""
    if (out / DONE).exists():
        return json.loads((out / DONE).read_text())
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(g3.threads)
    device = g3.device
    commit = git_sha()

    train_graphs, val_graphs = _graphs(train, "train"), _graphs(val, "val")
    pw = pos_weight(train)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=device))
    shuffle = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_graphs, batch_size=g3.batch_size, shuffle=True, generator=shuffle)
    val_loader = DataLoader(val_graphs, batch_size=g3.batch_size)

    torch.manual_seed(seed)
    model = GateGCN(dim, gnn.hidden, gnn.layers, gnn.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=g3.lr, weight_decay=g3.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=g3.epochs)
    st: dict[str, Any] = {"epoch": 0, "best": None, "best_epoch": 0, "since_best": 0, "curve": []}

    if (out / STATE).exists():
        saved = torch.load(out / STATE, weights_only=False)
        if saved["commit"] != commit:
            raise ValueError(
                f"seed {seed} was started at commit {saved['commit']}, not {commit}; "
                f"finish it there or delete {out} to start it again"
            )
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        torch.set_rng_state(saved["rng"])
        shuffle.set_state(saved["shuffle"])
        st = saved["st"]
        log.info("g3 seed %d: resuming after epoch %d", seed, st["epoch"])

    while st["epoch"] < g3.epochs and st["since_best"] < g3.patience:
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for b in loader:
            b = b.to(device)
            opt.zero_grad()
            loss = loss_fn(model(b.x, b.edge_index, b.batch), b.y.float())
            loss.backward()
            opt.step()
            total += float(loss) * b.num_graphs
            n += b.num_graphs
        lr = sched.get_last_lr()[0]
        sched.step()
        val_loss, val_ap = _evaluate(model, val_loader, loss_fn, device)
        st["epoch"] += 1
        # Strictly better only: a tie keeps the earlier, shorter-trained model.
        if st["best"] is None or val_ap > st["best"]:
            st.update(best=val_ap, best_epoch=st["epoch"], since_best=0)
            _save(model.state_dict(), out / BEST)
        else:
            st["since_best"] += 1
        st["curve"].append(
            {
                "epoch": st["epoch"],
                "lr": lr,
                "train_loss": total / n,
                "val_loss": val_loss,
                "val_auc_pr": val_ap,
                "seconds": round(time.time() - t0, 2),
            }
        )
        _save(
            {
                "commit": commit,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "rng": torch.get_rng_state(),
                "shuffle": shuffle.get_state(),
                "st": st,
            },
            out / STATE,
        )
        _write_text(out / CURVE, _curve_csv(st["curve"]))
        log.info(
            "g3 seed %d epoch %d: loss %.4f, val loss %.4f, val auc-pr %.4f (best %.4f at %d)",
            seed,
            st["epoch"],
            total / n,
            val_loss,
            val_ap,
            st["best"],
            st["best_epoch"],
        )

    done = {
        "seed": seed,
        "commit": commit,
        "best_epoch": st["best_epoch"],
        "best_val_auc_pr": st["best"],
        "epochs_run": st["epoch"],
        "stopped": "patience" if st["since_best"] >= g3.patience else "max_epochs",
        "pos_weight": pw,
        "n_train": len(train_graphs),
        "n_val": len(val_graphs),
    }
    # A stop between saving the state and writing the curve, at the last epoch,
    # leaves nothing for the loop to redo: the curve is rebuilt from the state.
    _write_text(out / CURVE, _curve_csv(st["curve"]))
    _write_text(out / DONE, json.dumps(done, indent=1))
    (out / STATE).unlink()
    return done
