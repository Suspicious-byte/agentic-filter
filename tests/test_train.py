import json

import pytest
import torch
from torch_geometric.data import Data

from agentic_filter.config import ROOT, G3Config, GnnConfig
from agentic_filter.data.records import Record
from agentic_filter.eval.metrics import auc_pr
from agentic_filter.eval.report import training_curves
from agentic_filter.gates import train as tr
from agentic_filter.gates.base import Sample
from agentic_filter.gates.g3_trained_gnn import TrainedGNN, sigmoid
from agentic_filter.graphs.features import load_vocab

VOCAB = load_vocab(ROOT / "configs" / "node_labels.yaml", ROOT / "configs" / "risky_tokens.yaml")
GNN = GnnConfig(hidden=16, dropout=0.3, layers=2)


def g3cfg(**kw):
    base = dict(
        lr=1e-2,
        weight_decay=0.01,
        epochs=6,
        patience=100,
        batch_size=8,
        seeds=[0],
        device="cpu",
        threads=2,
    )
    return G3Config(**{**base, **kw})


def planted(i, label, split):
    """A 6-node chain; a vulnerable graph has a risky node, a safe one does not."""
    g = torch.Generator().manual_seed(i)
    x = torch.zeros(6, VOCAB.dim)
    x[torch.arange(6), torch.randint(0, len(VOCAB.labels), (6,), generator=g)] = 1.0
    x[:, VOCAB.column("deref")] = (torch.rand(6, generator=g) < 0.3).float()
    if label:
        x[int(torch.randint(0, 6, (1,), generator=g)), VOCAB.column("risky")] = 1.0
    ei = torch.tensor([[0, 1, 2, 3, 4, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0, 1, 2, 3, 4]])
    graph = Data(x=x, edge_index=ei, y=torch.tensor([label]))
    r = Record(source=f"int f{i}(void) {{ return {i}; }}", label=label, dataset="t", split=split)
    return Sample(r, graph)


TRAIN = [planted(i, int(i % 4 == 0), "train") for i in range(48)]
VAL = [planted(100 + i, int(i % 3 == 0), "val") for i in range(24)]


def run(tmp_path, name="s", seed=0, **kw):
    return tr.train_seed(TRAIN, VAL, VOCAB.dim, GNN, g3cfg(**kw), seed, tmp_path / name)


def curve(out):
    rows = (out / tr.CURVE).read_text().splitlines()
    # Wall time is the one column that may differ between identical runs.
    return [r.rsplit(",", 1)[0] for r in rows]


def weights(out):
    return torch.load(out / tr.BEST, weights_only=True)


def same_weights(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_it_learns_a_planted_signal(tmp_path):
    done = run(tmp_path, epochs=30)
    assert done["best_val_auc_pr"] > 0.9


def test_a_seed_trains_to_the_same_weights_every_time(tmp_path):
    run(tmp_path, "a")
    run(tmp_path, "b")
    assert same_weights(weights(tmp_path / "a"), weights(tmp_path / "b"))
    assert curve(tmp_path / "a") == curve(tmp_path / "b")


def test_seeds_differ(tmp_path):
    run(tmp_path, "a", seed=0)
    run(tmp_path, "b", seed=1)
    assert not same_weights(weights(tmp_path / "a"), weights(tmp_path / "b"))


def interrupt_on(call, monkeypatch):
    real, n = tr._evaluate, {"calls": 0}

    def flaky(*a, **k):
        n["calls"] += 1
        if n["calls"] == call:
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(tr, "_evaluate", flaky)
    return real


def test_a_stopped_seed_resumes_to_the_uninterrupted_result(tmp_path, monkeypatch):
    straight = run(tmp_path, "straight")
    real = interrupt_on(4, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, "resumed")
    assert (tmp_path / "resumed" / tr.STATE).exists()
    monkeypatch.setattr(tr, "_evaluate", real)
    resumed = run(tmp_path, "resumed")
    assert resumed == straight
    assert same_weights(weights(tmp_path / "straight"), weights(tmp_path / "resumed"))
    assert curve(tmp_path / "straight") == curve(tmp_path / "resumed")
    assert not (tmp_path / "resumed" / tr.STATE).exists()


def test_a_finished_seed_is_not_trained_again(tmp_path, monkeypatch):
    done = run(tmp_path)
    monkeypatch.setattr(tr, "_evaluate", lambda *a, **k: pytest.fail("trained again"))
    assert run(tmp_path) == done


def test_resuming_at_another_commit_is_refused(tmp_path, monkeypatch):
    real = interrupt_on(3, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path)
    monkeypatch.setattr(tr, "_evaluate", real)
    monkeypatch.setattr(tr, "git_sha", lambda: "0000000")
    with pytest.raises(ValueError, match="started at commit"):
        run(tmp_path)


def scripted(monkeypatch, aps):
    it = iter(aps)
    monkeypatch.setattr(tr, "_evaluate", lambda *a, **k: (0.5, next(it)))


def test_early_stopping_keeps_the_best_epoch_and_waits_out_patience(tmp_path, monkeypatch):
    scripted(monkeypatch, [0.1, 0.3, 0.2, 0.2, 0.2, 0.9])
    done = run(tmp_path, patience=3)
    assert (done["best_epoch"], done["epochs_run"], done["stopped"]) == (2, 5, "patience")
    assert done["best_val_auc_pr"] == 0.3


def test_a_tie_keeps_the_earlier_epoch(tmp_path, monkeypatch):
    scripted(monkeypatch, [0.3, 0.3, 0.3])
    done = run(tmp_path, patience=2)
    assert (done["best_epoch"], done["epochs_run"]) == (1, 3)


def test_without_patience_running_out_it_stops_at_max_epochs(tmp_path, monkeypatch):
    scripted(monkeypatch, [0.1 * i for i in range(1, 7)])
    done = run(tmp_path, epochs=6, patience=2)
    assert (done["epochs_run"], done["stopped"], done["best_epoch"]) == (6, "max_epochs", 6)


def test_pos_weight_comes_from_train_alone(tmp_path):
    done = run(tmp_path, epochs=1)
    pos = sum(s.record.label for s in TRAIN)
    assert done["pos_weight"] == (len(TRAIN) - pos) / pos
    assert tr.pos_weight(TRAIN) != tr.pos_weight(VAL)


def test_test_functions_are_refused(tmp_path):
    test = [planted(200, 1, "test")]
    with pytest.raises(ValueError, match="outside train"):
        tr.train_seed(TRAIN + test, VAL, VOCAB.dim, GNN, g3cfg(), 0, tmp_path / "s")
    with pytest.raises(ValueError, match="outside val"):
        tr.train_seed(TRAIN, VAL + test, VOCAB.dim, GNN, g3cfg(), 0, tmp_path / "s")
    with pytest.raises(ValueError, match="outside val"):
        tr.train_seed(TRAIN, VAL + TRAIN[:1], VOCAB.dim, GNN, g3cfg(), 0, tmp_path / "s")


def test_g3_scores_with_the_best_checkpoint_in_the_unit_interval(tmp_path):
    gate = TrainedGNN(VOCAB.dim, GNN, g3cfg(), 0, tmp_path / "s")
    with pytest.raises(RuntimeError):
        gate.score(VAL[0])
    gate.fit(TRAIN, VAL)
    assert gate.trained()
    scores = [gate.score(s) for s in VAL + TRAIN]
    assert all(0.0 <= x <= 1.0 for x in scores)
    with pytest.raises(ValueError, match="no graph"):
        gate.score(Sample(VAL[0].record, None))


def test_sigmoid_keeps_large_logits_below_one_and_never_overflows():
    assert sigmoid(0.0) == 0.5
    assert sigmoid(20.0) < 1.0
    assert 0.0 <= sigmoid(-800.0) < 1e-300 or sigmoid(-800.0) == 0.0
    assert sigmoid(800.0) == 1.0


def test_the_training_curves_are_drawn(tmp_path):
    run(tmp_path, "g3/seed0", seed=0, epochs=3)
    run(tmp_path, "g3/seed1", seed=1, epochs=3)
    out = training_curves(tmp_path / "g3", [0, 1], baseline=0.33)
    assert out.read_bytes().startswith(b"%PDF")


def test_auc_pr_of_a_constant_score_is_the_prevalence():
    assert auc_pr([0, 1, 0, 0, 1, 0, 0, 0, 0, 0], [0.5] * 10) == pytest.approx(0.2)
    assert auc_pr([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]) == 1.0
    with pytest.raises(ValueError):
        auc_pr([0, 0], [0.1, 0.2])


def test_done_record_is_json(tmp_path):
    run(tmp_path, epochs=1)
    assert json.loads((tmp_path / "s" / tr.DONE).read_text())["seed"] == 0


def interrupt_curve_write_at_epoch(epoch, monkeypatch):
    """Stop between saving the state and writing the curve, at `epoch`."""
    real = tr._write_text

    def flaky(path, text):
        if path.name == tr.CURVE and text.count("\n") == epoch + 1:
            raise KeyboardInterrupt
        real(path, text)

    monkeypatch.setattr(tr, "_write_text", flaky)
    return real


@pytest.mark.parametrize(
    ("aps", "kw", "last"),
    [
        ([0.1, 0.3, 0.2, 0.2, 0.2], {"patience": 3}, 5),
        ([0.1 * i for i in range(1, 7)], {"epochs": 6, "patience": 10}, 6),
    ],
    ids=["patience", "max_epochs"],
)
def test_a_stop_before_the_last_curve_row_is_repaired_on_resume(
    tmp_path, monkeypatch, aps, kw, last
):
    scripted(monkeypatch, list(aps))
    real = interrupt_curve_write_at_epoch(last, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, **kw)
    monkeypatch.setattr(tr, "_write_text", real)
    done = run(tmp_path, **kw)
    assert done["epochs_run"] == last
    rows = (tmp_path / "s" / tr.CURVE).read_text().splitlines()
    assert [r.split(",")[0] for r in rows[1:]] == [str(e) for e in range(1, last + 1)]
