import json
import math
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from agentic_filter import cli, config, runs
from agentic_filter.auditor import cache as cache_mod
from agentic_filter.config import ROOT
from agentic_filter.data import records as rec_mod
from agentic_filter.data.records import Record, write_jsonl
from agentic_filter.eval import simulate
from agentic_filter.gates import train as tr
from agentic_filter.gates.base import Sample
from agentic_filter.gates.g0_nofilter import NoFilter
from agentic_filter.gates.g1_token import TokenScan, tokens
from agentic_filter.gates.g2_untrained_gnn import UntrainedGNN
from agentic_filter.gates.g3_trained_gnn import TrainedGNN, sigmoid
from agentic_filter.graphs import dot_to_pyg as dp
from agentic_filter.graphs import joern_export as je
from agentic_filter.graphs.features import FLAGS, load_vocab

RISKY = ROOT / "configs" / "risky_tokens.yaml"
VOCAB = load_vocab(ROOT / "configs" / "node_labels.yaml", RISKY)
CHANNELS = {"risky": 1.0, "alloc": 1.0, "deref": 1.0}


def g1(length_normalised=False):
    return TokenScan(RISKY, length_normalised)


def sample(source, graph=None, loc=None):
    r = Record(source=source, label=0, dataset="t")
    if loc:
        r.loc = loc
    return Sample(r, graph)


@pytest.mark.parametrize(
    "src",
    [
        "// strcpy(a, b);\n",
        "/* strcpy(a, b); */\n",
        'x = "strcpy(a, b)";\n',
        "c = 'g'; d = 's';\n",
        'x = L"strcpy";\n',
        'x = R"(strcpy(a, b))";\n',
        'x = R"d( a ")" strcpy(a, b) )d";\n',
        "// note \\\ngets(buf);\n",
        "strcpy_s(a, 4, b);\n",
    ],
)
def test_g1_ignores_names_in_comments_literals_and_longer_identifiers(src):
    assert not g1().matches(src)


@pytest.mark.parametrize(
    "src",
    [
        'x = R"(a " b)"; strcpy(a, b);\n',
        "int n = 1'000; strcpy(a, b);\n",
        "int n = 0x1'F; strcpy(a, b);\n",
        "x = 'a'; strcpy(a, b);\n",
        '/* "unclosed */ strcpy(a, b);\n',
        'x = "unclosed\nstrcpy(a, b);\n',
    ],
)
def test_g1_sees_the_call_after_a_literal_or_number(src):
    assert g1().matches(src) == {"strcpy": 1}


def test_tokens_split_arrow_and_scope():
    assert tokens("p->q; a::b") == ["p", "->", "q", ";", "a", "::", "b"]


@pytest.mark.parametrize(
    ("src", "found"),
    [
        ("p = new char[10];", {"new": 1, "[": 1}),
        ("p = new (buf) T;", {"new": 1}),
        ("p = ::new T;", {"new": 1}),
        ("delete [] p;", {"delete": 1, "[": 1}),
        ("delete p; delete *it; delete(q);", {"delete": 3}),
        ("struct x *new = a; new->c = 1; f(new);", {}),
        ("o.new = 1; p->delete = 2;", {}),
    ],
)
def test_g1_counts_new_and_delete_only_as_operators(src, found):
    assert g1().matches(src) == found


def test_g1_sums_every_occurrence_through_one_minus_exp():
    s = sample("strcpy(a, b); strcpy(c, d); x = a[i];")
    assert g1().score(s) == pytest.approx(1 - math.exp(-(0.9 + 0.9 + 0.2)))


def test_g1_length_normalised_divides_the_sum_by_lines():
    s = sample("strcpy(a, b);", loc=3)
    assert g1(True).score(s) == pytest.approx(1 - math.exp(-0.9 / 3))


def test_g1_scores_zero_without_a_match():
    assert g1().score(sample("return x + y;")) == 0.0


def graph(flag_nodes, n=6, seed=0):
    """A chain of n nodes; flag_nodes maps node -> flags set on it."""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(n, VOCAB.dim)
    x[torch.arange(n), torch.randint(0, len(VOCAB.labels), (n,), generator=g)] = 1.0
    for i, flags in flag_nodes.items():
        for f in flags:
            x[i, VOCAB.column(f)] = 1.0
    src = list(range(n - 1))
    dst = list(range(1, n))
    ei = torch.tensor([src + dst, dst + src])
    return Data(x=x, edge_index=ei, edge_attr=torch.zeros(ei.shape[1], dtype=torch.long))


def g2():
    return UntrainedGNN(VOCAB, CHANNELS, hidden=128, layers=2)


def fitted(train=None):
    gate = g2()
    train = train or [
        sample("", graph({})),
        sample("", graph({2: ["risky", "alloc"], 3: ["deref"]})),
    ]
    gate.fit(train, [])
    return gate


def test_g2_is_deterministic():
    graphs = [graph({i % 5: ["risky"], 1: ["deref"]}, n=8, seed=i) for i in range(20)]
    a = [fitted().score(sample("", g)) for g in graphs]
    b = [fitted().score(sample("", g)) for g in graphs]
    assert a == b


def test_g2_draws_no_random_numbers():
    torch.manual_seed(1)
    a = g2().raw(sample("", graph({1: ["risky"]})))
    torch.manual_seed(2)
    b = g2().raw(sample("", graph({1: ["risky"]})))
    assert a == b


def test_g2_raw_is_zero_without_a_flagged_node_and_positive_with_one():
    gate = g2()
    assert gate.raw(sample("", graph({}))) == 0.0
    assert gate.raw(sample("", graph({3: ["alloc"]}))) > 0.0


def test_g2_ignores_every_feature_outside_its_channels():
    gate = g2()
    base = graph({2: ["risky"], 4: ["deref"]})
    noisy = base.clone()
    unused = [VOCAB.column(f) for f in FLAGS if f not in CHANNELS] + list(
        range(len(VOCAB.labels) + 1)
    )
    noisy.x[:, unused] = torch.rand(noisy.x.shape[0], len(unused))
    assert gate.raw(sample("", noisy)) == gate.raw(sample("", base))


def test_g2_risk_spreads_two_hops_and_no_further():
    gate = g2()
    g = graph({0: ["risky"]}, n=6)
    h = g.x
    with torch.no_grad():
        for conv in gate.model.convs:
            h = conv(h, g.edge_index).relu()
    assert (h[:3, 0] > 0).all()
    assert (h[3:, 0] == 0).all()
    assert (h[:, 1:] == 0).all()


def test_g2_scale_comes_from_train_alone():
    train = [sample("", graph({})), sample("", graph({2: ["risky"]}))]
    a, b = g2(), g2()
    a.fit(train, [sample("", graph({i: ["risky", "alloc", "deref"] for i in range(6)}))])
    b.fit(train, [])
    assert (a.lo, a.hi) == (b.lo, b.hi)


def test_g2_clips_outside_the_train_range():
    gate = fitted([sample("", graph({})), sample("", graph({2: ["risky"]}))])
    hot = sample("", graph({i: ["risky", "alloc", "deref"] for i in range(6)}))
    assert gate.raw(hot) > gate.hi
    assert gate.score(hot) == 1.0


def test_g2_refuses_a_function_without_a_graph():
    with pytest.raises(ValueError, match="no graph"):
        fitted().score(sample("int f(void);"))


def test_g2_refuses_a_train_split_it_cannot_scale_on():
    with pytest.raises(ValueError, match="no scale"):
        g2().fit([sample("", graph({})), sample("", graph({}, seed=1))], [])


def test_gate_score_range():
    """Every gate lands in [0, 1] on a synthetic corpus."""
    gen = torch.Generator().manual_seed(0)
    corpus = []
    for i in range(40):
        flags = {
            int(j): [f for f in CHANNELS if torch.rand(1, generator=gen) < 0.3]
            for j in torch.randint(0, 10, (3,), generator=gen)
        }
        body = " ".join(["strcpy(a, b);"] * (i % 7) + ["x = a[i];"] * (i % 5))
        corpus.append(sample(f"void f{i}(void) {{ {body} }}", graph(flags, n=10, seed=i)))
    corpus.append(sample("void g(void) { " + "gets(b); " * 200 + "}", graph({})))
    for gate in (NoFilter(), g1(), g1(True), g2()):
        gate.fit(corpus[:20], corpus[20:30])
        scores = [gate.score(s) for s in corpus]
        assert all(0.0 <= x <= 1.0 for x in scores), gate.name


DOT = """digraph "f" {
"10" [label = <METHOD, 1<BR/>f> ]
"11" [label = <strcpy, 2<BR/>strcpy(a, b)> ]
"12" [label = <RETURN, 3<BR/>return> ]
  "10" -> "11"  [ label = "DDG: a"]
  "11" -> "12"  [ label = "CDG: "]
}
"""


def sidecar(call):
    def node(nid, label, parent, name=""):
        return {
            "id": nid,
            "label": label,
            "line": 1,
            "name": name,
            "code": "",
            "parent": parent,
            "ctype": "",
            "order": 0,
            "argIndex": -1,
        }

    nodes = [
        node("10", "METHOD", "0", "f"),
        node("11", "CALL", "10", call),
        node("12", "RETURN", "10"),
    ]
    return {"name": "f", "nodes": nodes}


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """A built corpus on disk: train, val and test records, one test record
    without a graph. Returns a function that rebuilds after changes."""
    monkeypatch.setattr(je, "DOT_DIR", tmp_path / "dot")
    monkeypatch.setattr(je, "NODES_DIR", tmp_path / "nodes")
    monkeypatch.setattr(je, "STATUS_JSONL", tmp_path / "export_status.jsonl")
    monkeypatch.setattr(dp, "PT_DIR", tmp_path / "pt")
    for mod in (rec_mod, cli, runs):
        monkeypatch.setattr(mod, "FUNCTIONS_JSONL", tmp_path / "functions.jsonl")
        monkeypatch.setattr(mod, "SPLITS_JSON", tmp_path / "splits.json", raising=False)
    monkeypatch.setattr(config, "WORKDIR", tmp_path)
    (tmp_path / "splits.json").write_text("{}")
    je.DOT_DIR.mkdir()
    je.NODES_DIR.mkdir()

    recs = []
    for i, split in enumerate(["train"] * 4 + ["val"] * 2 + ["test"] * 3):
        body = "strcpy(a, b);" if i % 2 else "return 0;"
        r = Record(source=f"int f{i}(void) {{ {body} }}", label=i % 2, dataset="t", split=split)
        recs.append(r)
        if i == 8:
            je.append_status({r.fid: (je.PARSE_ERROR, "c", None)})
            continue
        (je.DOT_DIR / f"{r.fid}.dot").write_text(DOT)
        (je.NODES_DIR / f"{r.fid}.json").write_text(json.dumps(sidecar("strcpy" if i % 2 else "g")))
        je.append_status({r.fid: (je.OK, "c", 1.0)})

    def rebuild():
        write_jsonl(tmp_path / "functions.jsonl", recs)
        dp.build(recs, VOCAB)

    rebuild()
    return recs, rebuild


def test_gate_score_writes_every_gate_and_the_cohort(corpus, tmp_path):
    recs, _ = corpus
    cli.main(["gate", "score", "--gate", "all"])
    (run,) = (tmp_path / "results" / "runs").iterdir()
    no_graph = recs[8].fid
    scored = {r.fid for r in recs if r.split in ("val", "test")}

    g0 = pd.read_parquet(run / "gate_scores" / "g0.parquet")
    g1s = pd.read_parquet(run / "gate_scores" / "g1.parquet")
    g2s = pd.read_parquet(run / "gate_scores" / "g2.parquet")
    assert set(g0.fid) == set(g1s.fid) == scored
    # A missing graph is left out, never scored as zero risk.
    assert set(g2s.fid) == scored - {no_graph}
    assert list(g0.columns) == ["fid", "score"]

    cohort = json.loads((run / runs.COHORT).read_text())
    assert cohort["outside"]["test"] == {je.PARSE_ERROR: 1}
    assert no_graph not in cohort["members"]["test"]

    manifest = json.loads((run / runs.MANIFEST).read_text())
    assert set(manifest["stages"]) == {"gate_scores/g0", "gate_scores/g1", "gate_scores/g2"}
    assert manifest["stages"]["gate_scores/g2"]["calibration"]["fit_split"] == "train"
    build = json.loads((dp.PT_DIR / dp.MANIFEST).read_text())
    assert manifest["inputs"]["graph_content_digest"] == build["content_digest"]


def test_adding_to_a_run_checks_its_inputs(corpus, tmp_path):
    recs, rebuild = corpus
    cli.main(["gate", "score", "--gate", "g1"])
    (run,) = (tmp_path / "results" / "runs").iterdir()
    cli.main(["gate", "score", "--gate", "g2", "--run-id", run.name])
    stages = json.loads((run / runs.MANIFEST).read_text())["stages"]
    assert set(stages) == {"gate_scores/g1", "gate_scores/g2"}

    # Same code and vocabulary, so the same build key; different graph content.
    (je.NODES_DIR / f"{recs[0].fid}.json").write_text(json.dumps(sidecar("memcpy")))
    rebuild()
    with pytest.raises(ValueError, match="graph_content_digest"):
        cli.main(["gate", "score", "--gate", "g2", "--run-id", run.name])


def test_adding_to_a_run_that_does_not_exist_fails(corpus):
    with pytest.raises(FileNotFoundError):
        cli.main(["gate", "score", "--gate", "g0", "--run-id", "nosuchrun"])


def test_g3_is_not_scored_before_it_is_trained(corpus):
    with pytest.raises(ValueError, match="not trained"):
        cli.main(["gate", "score", "--gate", "g3"])


def small_g3(tmp_path):
    cfg = tmp_path / "small.yaml"
    cfg.write_text(
        f"extends: {cli.DEFAULT_CONFIG}\n"
        "gates:\n  g3: {epochs: 3, patience: 2, seeds: [0, 1], threads: 2}\n"
    )
    return ["--config", str(cfg)]


def test_train_then_score_puts_every_seed_in_the_run(corpus, tmp_path):
    recs, _ = corpus
    small = small_g3(tmp_path)
    cli.main([*small, "gate", "train"])
    (run,) = (tmp_path / "results" / "runs").iterdir()
    for seed in (0, 1):
        assert (run / "g3" / f"seed{seed}" / "done.json").exists()
    assert (run / "g3" / "curves.pdf").exists()

    cli.main([*small, "gate", "score", "--gate", "all", "--run-id", run.name])
    manifest = json.loads((run / runs.MANIFEST).read_text())
    assert {"g3/seed0", "g3/seed1", "gate_scores/g3_s0", "gate_scores/g3_s1"} <= set(
        manifest["stages"]
    )
    g2s = pd.read_parquet(run / "gate_scores" / "g2.parquet")
    for seed in (0, 1):
        g3s = pd.read_parquet(run / "gate_scores" / f"g3_s{seed}.parquet")
        # The same functions as G2: those with a graph; none scored as zero risk.
        assert set(g3s.fid) == set(g2s.fid)
        assert recs[8].fid not in set(g3s.fid)
        assert g3s.score.between(0.0, 1.0).all()
        logits = pd.read_parquet(run / "g3" / f"seed{seed}" / "logits.parquet")
        assert logits.fid.tolist() == g3s.fid.tolist()
        assert [sigmoid(z) for z in logits.logit] == g3s.score.tolist()


def test_training_again_skips_finished_seeds(corpus, tmp_path, monkeypatch):
    small = small_g3(tmp_path)
    cli.main([*small, "gate", "train"])
    (run,) = (tmp_path / "results" / "runs").iterdir()
    before = (run / runs.MANIFEST).read_bytes()
    monkeypatch.setattr(TrainedGNN, "fit", lambda *a: pytest.fail("trained again"))
    cli.main([*small, "gate", "train", "--run-id", run.name])
    stages = json.loads((run / runs.MANIFEST).read_text())["stages"]
    assert stages == json.loads(before)["stages"]


def test_training_into_a_run_under_other_settings_is_refused(corpus, tmp_path):
    cli.main([*small_g3(tmp_path), "gate", "train"])
    (run,) = (tmp_path / "results" / "runs").iterdir()
    with pytest.raises(ValueError, match="config"):
        cli.main(["gate", "train", "--run-id", run.name])


def test_a_stale_graph_build_is_refused(corpus, monkeypatch):
    monkeypatch.setattr(dp, "build_key", lambda vocab: "0000000000000000")
    with pytest.raises(ValueError, match="af graphs build"):
        cli.main(["gate", "score", "--gate", "g0"])


def run_files(run):
    return {
        p.name: p.read_bytes()
        for p in [run / runs.MANIFEST, *sorted((run / "gate_scores").glob("*"))]
    }


def test_a_rejected_rerun_leaves_the_run_as_it_was(corpus, tmp_path, monkeypatch):
    cli.main(["gate", "score", "--gate", "g2"])
    (run,) = (tmp_path / "results" / "runs").iterdir()
    before = run_files(run)
    # Same inputs and config, but code that computes another calibration.
    monkeypatch.setattr(UntrainedGNN, "scale", lambda self, raw: min(1.0, raw / 10.0))
    monkeypatch.setattr(
        UntrainedGNN,
        "fit",
        lambda self, tr, va: setattr(self, "lo", 0.5) or setattr(self, "hi", 10.0),
    )
    with pytest.raises(ValueError):
        cli.main(["gate", "score", "--gate", "g2", "--run-id", run.name])
    assert run_files(run) == before


def test_a_run_keeps_one_scoring_config(corpus, tmp_path, monkeypatch):
    cli.main(["gate", "score", "--gate", "g1"])
    (run,) = (tmp_path / "results" / "runs").iterdir()
    before = run_files(run)
    variant = tmp_path / "variant.yaml"
    variant.write_text(
        f"extends: {cli.DEFAULT_CONFIG}\ngates:\n  g1: {{length_normalised: true}}\n"
    )
    with pytest.raises(ValueError, match="config"):
        cli.main(["--config", str(variant), "gate", "score", "--gate", "g1", "--run-id", run.name])
    assert run_files(run) == before


def test_rescoring_a_stage_must_reproduce_its_scores(corpus, tmp_path, monkeypatch):
    cli.main(["gate", "score", "--gate", "g1"])
    (run,) = (tmp_path / "results" / "runs").iterdir()
    before = run_files(run)
    monkeypatch.setattr(TokenScan, "score", lambda self, s: 0.5)
    with pytest.raises(ValueError, match="differ"):
        cli.main(["gate", "score", "--gate", "g1", "--run-id", run.name])
    assert run_files(run) == before


def test_g1_equal_weight_sums_tie_exactly():
    scores = {
        g1().score(sample(src))
        for src in ("strcpy(a, b);", "memcpy(a, b, n); x = a[i];", "strlen(s); a[i] = b[j] + c[k];")
    }
    assert len(scores) == 1
    normalised = {
        g1(True).score(sample(src, loc=loc))
        for src, loc in (("strcpy(a, b);", 3), ("x = a[i] + b[j] + c[k];", 2))
    }
    assert len(normalised) == 1


def test_audit_passes_are_recorded_in_the_run(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(cache_mod, "CACHE", tmp_path / "cache")
    cli.main(["gate", "score", "--gate", "g0"])
    (run,) = (tmp_path / "results" / "runs").iterdir()
    for _ in range(2):
        cli.main(["audit", "run", "--yes", "--run-id", run.name])
    stages = json.loads((run / runs.MANIFEST).read_text())["stages"]
    first, second = stages["audit/1"], stages["audit/2"]
    # val and test, the no-graph function included: 5 functions.
    assert first["functions"] == 5 and first["audited"] == 5
    assert second["requests"] == 0 and second["provider_calls"] == 0
    assert second["cached_before"] == 5


def test_an_audit_under_other_auditor_settings_is_refused(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(cache_mod, "CACHE", tmp_path / "cache")
    cli.main(["gate", "score", "--gate", "g0"])
    (run,) = (tmp_path / "results" / "runs").iterdir()
    other = tmp_path / "other.yaml"
    other.write_text(f"extends: {cli.DEFAULT_CONFIG}\nauditor:\n  concurrency: 2\n")
    with pytest.raises(ValueError, match="auditor config"):
        cli.main(["--config", str(other), "audit", "run", "--yes", "--run-id", run.name])


def test_evaluation_and_report_end_to_end_on_mock_verdicts(corpus, tmp_path, monkeypatch):
    recs, _ = corpus
    monkeypatch.setattr(cache_mod, "CACHE", tmp_path / "cache")
    cli.main(["gate", "score", "--gate", "all"])
    (run,) = (tmp_path / "results" / "runs").iterdir()
    # Before the audit there is no verdict: refused, never counted safe.
    with pytest.raises(ValueError, match="no verdict"):
        cli.main(["eval", "simulate", "--run-id", run.name])
    cli.main(["audit", "run", "--yes", "--run-id", run.name])
    cli.main(["eval", "simulate", "--run-id", run.name])
    cli.main(["report", "--run-id", run.name])

    stages = json.loads((run / runs.MANIFEST).read_text())["stages"]
    ev = stages["eval"]
    assert ev["mock"] is True and ev["cohort"] == {"val": 2, "test": 2}
    assert ev["no_graph"] == {"val": 0, "test": 1}
    assert ev["ledger"]["requests"] >= 5
    outputs = stages["report"]["outputs"]
    assert outputs and all(Path(o).name.startswith("MOCK_") for o in outputs)
    for o in outputs:
        assert (tmp_path / o).exists()
    tex = next(o for o in outputs if o.endswith("headline_r95.tex"))
    assert "MOCK VERDICTS" in (tmp_path / tex).read_text()
    ops = pd.read_csv(tmp_path / next(o for o in outputs if o.endswith("operating_points.csv")))
    chosen = ops[(ops.split == "test") & ops.threshold.notna() & (ops.policy == "safe")]
    for col in ("recall_ci_lo", "recall_ci_hi", "recall_ci_undefined"):
        assert col in ops.columns
    assert chosen.recall_ci_undefined.notna().all()

    # Flipping every test label changes no chosen threshold: they are read off val.
    points = json.loads((run / "eval" / "points.json").read_text())
    cfg = config.load_config(cli.DEFAULT_CONFIG).model_copy(update={"run_id": run.name})
    flipped = [Record(**{k: getattr(r, k) for k in r.__slots__}) for r in recs]
    for r in flipped:
        if r.split == "test":
            r.label = 1 - r.label
    simulate.evaluate(cfg, run, flipped)
    redone = json.loads((run / "eval" / "points.json").read_text())
    assert [p["threshold"] for p in redone] == [p["threshold"] for p in points]


def test_g3_is_imported_from_a_matching_run_without_training(corpus, tmp_path, monkeypatch):
    small = small_g3(tmp_path)
    cli.main([*small, "gate", "train"])
    (first,) = (tmp_path / "results" / "runs").iterdir()
    cli.main([*small, "gate", "score", "--gate", "g3", "--run-id", first.name])

    # Only a training epoch evaluates on val; a finished seed is just loaded.
    monkeypatch.setattr(tr, "_evaluate", lambda *a, **k: pytest.fail("trained again"))
    # The same settings under another run id: runs made within one second
    # would otherwise share their timestamped id.
    named = tmp_path / "named.yaml"
    named.write_text(f"extends: {small[1]}\nrun_id: imported\n")
    cli.main(["--config", str(named), "gate", "train", "--from-run", first.name])
    second = tmp_path / "results" / "runs" / "imported"
    stages = json.loads((second / runs.MANIFEST).read_text())["stages"]
    for seed in (0, 1):
        s = stages[f"g3/seed{seed}"]
        assert s["imported_from"]["run"] == first.name
        a = (first / "g3" / f"seed{seed}" / "best.pt").read_bytes()
        assert (second / "g3" / f"seed{seed}" / "best.pt").read_bytes() == a

    cli.main(["--config", str(named), "gate", "score", "--gate", "g3", "--run-id", second.name])
    for seed in (0, 1):
        a = pd.read_parquet(first / "gate_scores" / f"g3_s{seed}.parquet")
        assert a.equals(pd.read_parquet(second / "gate_scores" / f"g3_s{seed}.parquet"))
    # The source run is only read.
    assert json.loads((first / runs.MANIFEST).read_text())["stages"].keys() >= {"g3/seed0"}


def test_g3_is_not_imported_from_a_run_with_other_settings(corpus, tmp_path):
    cli.main([*small_g3(tmp_path), "gate", "train"])
    (first,) = (tmp_path / "results" / "runs").iterdir()
    other = tmp_path / "other.yaml"
    other.write_text(
        f"extends: {cli.DEFAULT_CONFIG}\nrun_id: other\n"
        "gates:\n  g3: {epochs: 4, patience: 2, seeds: [0, 1], threads: 2}\n"
    )
    with pytest.raises(ValueError, match=r"gates\.g3"):
        cli.main(["--config", str(other), "gate", "train", "--from-run", first.name])
