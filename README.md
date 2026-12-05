# agentic-filter

Experiment code for the paper *Reducing the Cost of LLM-Based Vulnerability
Detection: A Controlled Comparison of Pre-Filters for C/C++*.

An LLM can review a C/C++ function and say whether it is vulnerable, but every
function sent is a paid request. This project puts a cheap cost gate in front
of the LLM auditor: the gate scores each function, only functions scoring at or
above a threshold are audited, and the rest are predicted safe with no request.
Four gates are compared:

| Gate | Score |
|---|---|
| G0 | no filter: every function is sent |
| G1 | weighted scan for risky API tokens, weights fixed in advance |
| G2 | two-layer GCN over the program dependence graph, with hand-set weights |
| G3 | the same GCN, trained (five seeds) |

Every gate gives a score in [0, 1] and is swept over all thresholds. Each
operating point is chosen on validation and measured on test, as functions not
sent against recall retained (the pipeline's recall as a share of the
auditor's own). Every validation and test function is audited once and cached,
and all gates are simulated offline against the same verdicts.

## Results

Test set, 7,051 functions with a graph (Juliet and PrimeVul); auditor GPT-4.1
mini, whose audit of all 16,116 validation and test functions cost $18.64.
Operating points chosen on validation for a recall-retained target of 0.95:

| Gate | Functions not sent | Recall retained | Recall retained, PrimeVul only |
|---|---|---|---|
| G1 token scan | 61.2% | 0.957 | 0.637 |
| G2 GCN, hand-set | 30.5% | 0.951 | 0.900 |
| G3 GCN, trained | 69.5% ± 1.7 | 0.930 ± 0.005 | 0.530 ± 0.056 |

The trained gate skips the most functions but misses its target on test, and
on PrimeVul's real-world functions both G1 and G3 lose much of what the auditor
finds. `results/findings.md` records every decision, measurement and result of
the primary study in order; the second auditor, GPT-6 Luna, added after the
results, is configured in `configs/candidates/gpt-6-luna.yaml`.

## Requirements

- Linux or WSL2, Python 3.10 or later
- Java 17 or later and [Joern](https://docs.joern.io/installation), for the
  program dependence graphs
- An [OpenRouter](https://openrouter.ai) API key, only for the paid audit

## Setup

```bash
bash setup.sh
source .venv/bin/activate
```

`setup.sh` creates `.venv`, installs the pinned dependencies (PyTorch from the
CUDA 12.1 wheels) and the `af` command, and prints a readiness table for
Python, Java, Joern, the GPU and PyTorch Geometric.

## Data

The datasets are not in this repository.

- **Juliet C/C++ 1.3:** download it from
  [NIST SARD](https://samate.nist.gov/SARD/test-suites) and extract it into
  `data/raw/juliet/`, so that `data/raw/juliet/**/CWE121_*.c` exists.
- **PrimeVul:** download it from
  [github.com/DLVulDet/PrimeVul](https://github.com/DLVulDet/PrimeVul) and place
  its `.jsonl` files in `data/raw/primevul/`, so that
  `data/raw/primevul/primevul_train.jsonl` exists.

## Running

Build the corpus and the graphs:

```bash
af data ingest
af data split
af graphs export
af graphs build
```

Check every stage end to end on 200 functions with a mock auditor. This sends
no requests and writes only to `work/smoke/`:

```bash
af smoke
```

Then run the study. `gate train` starts a run and logs its directory,
`results/runs/RUN_ID`; pass that ID to the later commands. Use the same
`--config` throughout, since a run records its settings and refuses a different
auditor or evaluation setting.

```bash
af --config configs/production.yaml gate train
af --config configs/production.yaml gate score --run-id RUN_ID
af --config configs/production.yaml audit estimate
af --config configs/production.yaml audit run --run-id RUN_ID
af --config configs/production.yaml eval simulate --run-id RUN_ID
af --config configs/production.yaml report --run-id RUN_ID
```

`audit run` is the only step that spends money. It reads the key from
`OPENROUTER_API_KEY`, shows a cost estimate and asks before sending anything,
and stops at the call and dollar ceilings set in the config. Each answer is
cached in `cache/llm/`, one per function, so an interrupted audit resumes
without paying for an answer twice. To run the whole study free, with verdicts
that carry no signal, use `configs/mock.yaml` instead.

`report` writes the tables to `results/tables/RUN_ID/` and the figures to
`results/figures/RUN_ID/`.

## Repository layout

```
configs/
  default.yaml        every setting, validated at load time
  production.yaml     the frozen paid audit: GPT-4.1 mini, prompt v3
  mock.yaml           the full study with mock verdicts
  smoke.yaml          the 200-function check run by af smoke
  candidates/         other auditor models tried, each judged first on training functions
  risky_tokens.yaml   the risky API tokens: G1's weights and a graph node feature
src/agentic_filter/
  data/               ingestion, deduplication, grouped split
  graphs/             Joern export and conversion to PyTorch Geometric
  gates/              G0 to G3, the shared GCN, G3's training
  auditor/            source cleaning, prompt, client, cache, the audit pass
  eval/               threshold sweep, metrics, bootstrap, report
  cli.py              the af command
tests/
results/findings.md   the study's record
```

## Tests

```bash
pytest -q
ruff check . && ruff format --check .
```

CI runs both on every push, with CPU builds of PyTorch. Tests that need Joern
are skipped when it is not installed.
