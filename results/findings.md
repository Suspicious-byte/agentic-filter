# Findings: corpus and graph pipeline

Corpus: `data/processed/functions.jsonl` sha256 `53a6ba9ccb3f599b…`,
`splits.json` sha256 `7a0e202accb64c91…`, 53,636 functions. The PHP macro
profile (§2a) changes only what the parser is told; both hashes are unchanged
by it.

## Full export and build (2026-09-23)

Exported at `0dd0c4d` in 111 shards from `data/graphs/shard_plan.json`
(sha256 `7bddc8dd529b7987…`, rule `calls-v1`), killed with SIGKILL after
1,000 functions and resumed: the resumed run found those 1,000 done, ran the
rest, recorded no function twice, and a further run found nothing to do. The
plan's hash was the same before the kill and after. Logs are in `data/logs/`.

| status | functions | share |
|---|---|---|
| ok | 50,712 | 94.55% |
| parse_error | 2,501 | 4.66% |
| partial_parse | 300 | 0.56% |
| empty_graph | 95 | 0.18% |
| multiple_methods | 28 | 0.05% |

Juliet 9,636 of 9,636 ok; PrimeVul 39,999 of 42,832 (93.39%); PHP 1,077 of
1,168 (92.21%). Of the ok graphs, 10,143 were parsed as C++ and 40,569 as C.
No timeout and no frontend error occurred.

The build holds 50,712 graphs, all 26-dimensional, with labels matching the
corpus. It was first built under key `21ca68a5eae93bb6` (kept in
`baseline/pt-21ca68a5eae93bb6`), rebuilt under `ec464c9ff5cf3ed4` when the
alloc and free flags took in C++ `new` and `delete` (§12, kept in
`baseline/pt-ec464c9ff5cf3ed4`), under `5dcb901516c0bb44` when the risky and
alloc flags took in Juliet's macros and the C++ keywords (§13), and under
`0bf86a09994e3fd8` with the graphs unchanged (content digest
`62177e845311d609` before and after) when the flag columns were named. Nodes per
graph: min 2, median 25, p95 179, p99 422, max 3,560. Edges including
reverse: median 112, p95 986, max 82,988.

Sample figures below come from exports into scratch directories, never from
`data/graphs`:

- **mixed sample** (2026-09-21): 1,200 functions drawn at random (seed 7),
  every PHP function (1,168) and every function whose body is wrapped in one
  `#if…#endif` (273), 2,605 in all; exported twice cleanly (runs A, B) and once
  interrupted and resumed (run C), in production shards.
- **PHP set** (2026-09-23): the 1,168 PHP functions, exported in production
  shards in two different orders, and in conflict-free shards (§3b) without
  the PHP profile, with it, and with it under a second packing.
- **non-PHP sample** (2026-09-23): 1,200 non-PHP functions drawn at random
  (seed 7), with the profile, in conflict-free shards.

Each entry says what was measured, what it does to the experiment, and its
status.

## 1. The split seed picks which of two partitions becomes test

**Measured.** Re-running the group assignment on the current corpus:

| | train | val | test |
|---|---|---|---|
| 10 seeds | 70.0%, 9.39% vuln, every seed | 14.1–15.9%, 8.29–10.55% | 14.1–15.9%, 8.29–10.55% |
| seed 42, 10 corpora each missing 100 random records | 69.9–70.8%, 9.16–9.40% | 15.6–15.9%, 8.27–8.71% | 13.6–14.1%, 10.56–11.30% |

Train does not move with the seed. Val and test swap between two fixed sets of
groups, so test prevalence is either 8.29% or 10.55% depending on the seed.
Removing 100 random records moves it much less (sd 0.28 pp).

**Effect.** Recall retained and calls saved are computed on test, so the
headline numbers depend on which of the two partitions the seed lands on.

**Status.** Open. Options: report under both partitions, or fix the val/test
assignment by a rule rather than the seed's tie-break.

## 2. c2cpg parses without a preprocessor

Nothing is defined when c2cpg parses unless a profile says so, so code that
only compiles after macro expansion either fails to parse or parses thin.

### 2a. php-src macros — resolved by the PHP profile

**Measured before.** PHP functions exported 70.6% ok against 94.6% for the
random non-PHP functions. `TSRMLS_DC`, pasted into a parameter list without a
comma (`int x TSRMLS_DC`), was in the signature of 219 of the PHP parse
errors and of none of the successes; `ZEND_FASTCALL` and `ZEND_API` accounted
for most of the rest. (An earlier note blamed the `PHP_FUNCTION(...)`
definition macros. Those parse, 99.6%.)

**Done.** `configs/parser_macros.yaml` defines 31 macros for functions of the
`php` and `php-src` projects only, each as php-src's own headers define it for
a release build (not ZTS, not ZEND_DEBUG), with the header line cited for
php-5.6.40 and php-7.4.33: the `TSRMLS_*`, `STREAMS_*` and `ZEND_FILE_LINE_*`
argument-list macros, and the linkage and calling-convention macros. Where the
two releases differ (`ZEND_FILE_LINE_D` is empty in 5.6, `void` in 7.4) the
file says which is used. `PHP_IMAP_EXPORT` (2 functions) is not defined in
either release and is left out. Status rows record the profile and a hash of
its definitions, so editing the file re-exports exactly its functions.

**Measured after,** on the PHP set in conflict-free shards:

| | |
|---|---|
| ok without the profile → with it | 825 → 1,077 |
| recovered (parse error → ok) | 252; vulnerable among them 8 (ok vulnerable 36 → 44) |
| regressed (ok → not ok) | 0 |
| still failing | 85 parse error, 6 partial parse |
| recovered graphs exporting the function named in the source | 252 of 252 |
| call coverage of recovered graphs (calls outside `#if` blocks found as call nodes) | median 1.00, as for controls |
| controls with no profile macro in the source | 594 of 594 graphs tensor-identical with and without the profile |
| controls with one | 231; graph changed in 181; call coverage up in 178, down in 0 |

The profile also restores statements in functions that already parsed: the
share of PHP controls missing more than a tenth of their code lines (§6) falls
from 12.1% to 3.4%. Recovered graphs sit at 5.2%.

**Status.** Resolved.

### 2b. Function bodies wrapped whole in `#if…#endif`

**Measured.** 273 PrimeVul functions in the corpus. 91.2% export ok, but the
graphs are thin: median 0.75 AST nodes per source line against 3.07 in the
random sample, and 153 of the 249 ok graphs have fewer AST nodes than source
lines (13 of 1,114 in the random sample).

**Effect.** Every such function in the corpus is in the mixed sample, so this
is the corpus figure: 153 near-empty graphs that still carry their function's
label.

**Status.** Open. A profile would help only where the right symbols can be
named per project.

## 3. Joern output depends on the shard

### 3a. Node ids and dot line order — resolved

**Measured.** Joern allocates node ids per shard, so the same function
exported beside different functions gets different ids: all 825 ok PHP graphs
differed in their ids between two production orders. The dot also lists nodes
and edges in no fixed order (68% of dots between two identical runs).

**Done.** `build_graph` orders nodes by a pre-order walk of the function's AST
with siblings in Joern's ORDER (content breaks ORDER's ties; the whole key
never tied over 825 graphs), and edges by those positions. Neither ids nor
dot line order reach the tensors.

**Status.** Resolved for ordering. This does not make exports reproducible bit
for bit: §3b and §3c are differences in content.

### 3b. A function's edges depend on whether its callees share its shard

**Measured.** With the ordering fixed, 805 of the 825 PHP graphs were
tensor-identical between two production orders and 20 were not: same nodes,
different dependence edges. In 19 of the 20 a function it calls was defined
by another record in its shard in one order and not the other. Joern links a
call to a definition in the same CPG and treats it differently from an
unknown callee. In the production shard plan, 1,107 of 53,636 functions (2.1%)
call a name another function in their shard defines; 1,102 of them PrimeVul.

**Done.** Shards come from a plan over the whole corpus in which no function
sits beside a definition of a name it calls (first fit in fid order, kept in
`shard_plan.json` and reused while the functions and profiles are unchanged):
111 shards against 108 for fixed-size ones. Keeping two definitions of one
name apart as well is not needed and not affordable: 1,989 Juliet records
define `goodG2B`, and that packing grows to 2,206 shards.

**Validated** on a mixed 1,493-function sample (500 Juliet, 793 PrimeVul of
which 400 contain C++ syntax, 200 PHP) under two different conflict-free
packings, with the shard-mates of 1,293 functions changed: 0 differences in
status, language or line coverage, and all 1,430 ok graphs tensor-identical.
On the PHP set, 1,076 of 1,077.

**Status.** Resolved.

### 3c. Same-shard nondeterminism

**Measured.** Two clean exports in identical shards (runs A and B): 0 status
differences, 1 graph with a different edge, 2 sidecars with different nodes.
Across shard compositions the failure category of 2–3 of 1,168 PHP functions
moved between parse error and partial parse; the ok set did not change.

An earlier note put 94 re-run differences among 746 name mismatches down to
nondeterminism. That re-run used the exporter that wrote every method of a
file under its fid, so the method saved depended on write order; it is not
evidence either way.

**Status.** Open, small.

## 4. C parses of C++ code drop statements

**Measured.** In the non-PHP sample, 150 of the 968 ok graphs parsed as C are
missing code lines (§6). Re-parsed as C++, 75 cover more lines, 49 the same, 1
fewer, and 25 yield no whole method. 64 of the 75 are Juliet: C++ testcases
whose C parse resolves a whole method while dropping `delete[]` statements
and reference declarations. They are 64 of the 232 Juliet graphs in the sample.
The exporter only tries C++ when the C pass fails outright, so these keep the
lossy C parse.

**Effect.** Over a quarter of Juliet graphs in the sample lacked statements
the function contains.

**Done.** A C parse that misses code lines is parsed as C++ too, and the more
complete graph kept (one with dependences first, then higher line coverage; a
tie keeps C).

**Validated** on the mixed sample against the old rule: 158 lossy C parses
switched to C++ (137 Juliet, 20 PrimeVul, 1 PHP) and 75 stayed C, C++ being no
more complete. The switched went from median line coverage 0.92 to 1.00, lower
in none, with the exported method unchanged in all 157 that were ok both
ways. They recovered 363 code lines and lost none: all 128 `delete` lines
now carry `<operator>.delete`, all 13 reference declarations a local, all 5
`new` lines `<operator>.new`; of 152 other recovered lines, 151 have every
identifier of the line in that line's nodes. In 128 of the switched, the C
parse had misread `new T[n]` as a local named `new`; no C++ graph has one.

In the full export, 10,143 ok graphs are C++ parses, and no Juliet graph is
below 0.9 line coverage.

**Status.** Resolved.

## 5. PrimeVul records that are not one function

**Measured.** 4 records in the corpus hold more than one top-level function
(by `cfunc`). Diff splices, one function's body with another pasted into it,
are only visible to Joern. The exporter excludes both as `multiple_methods`.
Records whose `/*` is never closed (45 before capping) are excluded at ingest.

**Status.** Handled at export. Could move to ingest.

## 6. Parsed methods can silently lose statements

**Measured.** When c2cpg cannot parse a statement it drops it, and the method
can still span the whole function, which is all the partial-parse check sees.
One PHP function exported a signature and an empty block: its only statement
cast to an unknown type. Measured as line coverage, the share of code lines
outside `#if` blocks carrying at least one AST node (bare `else`/`do` lines
and labels excluded, as they never do):

| ok graphs | below 0.9 | below 0.5 |
|---|---|---|
| non-PHP sample, Juliet (232) | 5 (2.2%) | 0 |
| non-PHP sample, PrimeVul (905) | 51 (5.6%) | 5 (0.6%) |
| PHP, recovered by the profile (252) | 13 (5.2%) | 2 (0.8%) |
| PHP controls, with the profile (825) | 28 (3.4%) | 3 (0.4%) |
| PHP controls, without it (825) | 100 (12.1%) | 4 (0.5%) |

Causes seen: casts to unknown types, `va_arg` (a type as an argument), macros
juxtaposed with string literals, C++ braced returns, and C++ syntax in a C
parse (§4).

In the full export, after the C++ re-parse (§4):

| ok graphs | below 0.9 | below 0.5 |
|---|---|---|
| Juliet (9,636) | 0 | 0 |
| PrimeVul (39,993 with code lines) | 2,144 (5.36%) | 220 (0.55%) |
| PHP (1,077) | 40 (3.71%) | 5 (0.46%) |
| all (50,706) | 2,184 (4.31%) | 225 (0.44%) |

**Effect.** Some graphs lack statements, and their labels still apply.

**Status.** Recorded, not excluded: every status row carries the graph's
`line_coverage`, and the paper reports it as a limitation. No graph is
excluded for it.

## 7. PrimeVul functions `cfunc` cannot name

**Measured.** 1,581 PrimeVul records in the corpus (3.6%) have no name
`cfunc` can resolve. The exporter validates them by structure alone; the name
cross-check covers the other 96.4%.

**Status.** Open, informational.

## 8. The check for unterminated string literals is not used

**Measured.** A naive check flags 48 records; 46 contain C++ raw strings
(`R"(...)"`), which it cannot read. Only unterminated block comments are
excluded.

**Status.** Not acted on.

## 9. Export exclusions raise prevalence

**Measured,** full export:

| split | kept | vulnerable | prevalence |
|---|---|---|---|
| train | 35,380 / 37,520 (94.30%) | 3,524 → 3,472 | 9.39% → 9.81% |
| val | 8,281 / 8,543 (96.93%) | 708 → 704 | 8.29% → 8.50% |
| test | 7,051 / 7,573 (93.11%) | 799 → 767 | 10.55% → 10.88% |

All 2,924 excluded functions come from PrimeVul (PHP included), and 88 of
them (3.0%) are vulnerable against 9.38% of the corpus, so every split's
prevalence rises, by 0.21–0.42 pp.

**Status.** Reported. The gates are compared on the functions with a graph
(val 8,281, test 7,051), all four on identical denominators; the others are
reported apart, and a graph gate's missing score is never a prediction.

## 10. The graph build reuses nothing

**Measured.** Validating a cached build means loading every graph (0.91 ms
each) and hashing its dot and sidecar (0.43 ms), timed on 5,000 graphs and
scaled to 50,670: 68 s. Rebuilding all 50,670 took 58 s.

**Status.** By design. Each build is written into its own directory and
committed by replacing the `pt` symlink.

## 11. Install pins — resolved

`setup.sh` installed torch and torch-geometric unpinned while CI pinned them.
Both now install from `constraints.txt` (torch 2.5.1, torch-geometric
2.8.0.post1): setup.sh from the CUDA 12.1 index, CI from the CPU index.
setup.sh also replaces an importable build at another version.

**Status.** Resolved.

## 12. feat_v1's alloc and free flags miss C++ `new` and `delete`

**Measured.** The flags fire on calls named in `configs/risky_tokens.yaml`'s
`alloc` (`malloc`, `calloc`, `realloc`, `alloca`) and `free` (`free`) lists.
C++ allocation reaches the graph as `<operator>.new` and `<operator>.delete`,
which neither list holds. In the full export `<operator>.new` occurs 3,434
times in 2,923 graphs and `<operator>.delete` 2,648 times in 2,452, against
`malloc` in 3,229 graphs and `free` in 3,792. Seen in the M3 hand-check: a
CWE-122 `bad()` allocating with `new wchar_t[10]` has no alloc flag set.

**Effect.** 6,082 of the corpus's 15,799 allocation and deallocation sites
(38.5%) set no flag. Of the 2,000 vulnerable Juliet CWE-122 functions, 913
allocate with `new`.

**Done.** `alloc` now also holds `<operator>.new` and `free`
`<operator>.delete`. `<operator>.alloc` stays out: Joern emits it beside
`<operator>.new` for `new T[n]`, but also for C stack arrays such as
`wchar_t source[10+1]`. The feature is still `feat_v1` with 26 dimensions;
the vocabulary is part of the build key, which moved from `21ca68a5eae93bb6`
to `ec464c9ff5cf3ed4`.

**Verified** against the previous build, graph by graph: the same 50,712
graphs, identical labels, edges and edge types, all 26-dimensional, and every
column but alloc and free identical. Alloc went from 0 to 1 on 3,433 nodes in
2,923 graphs, free on 2,644 in 2,451, every one of them a `<operator>.new` or
`<operator>.delete` call, and no such PDG node is left unflagged. Five of the
6,082 sites (1 `new`, 4 `delete`) are AST nodes with no PDG node, so no row
carries them. Log: `data/logs/build_2_compare.txt`.

**Status.** Resolved.

## 13. Juliet's macros and C++ keywords set no risky flag

**Measured.** Juliet spells alloca and snprintf `ALLOCA` and `SNPRINTF`, its
own macros (`std_testcase.h:35`; each SNPRINTF testcase defines it). Joern
calls them by those names: 3,670 `ALLOCA` and 624 `SNPRINTF` call nodes, in
2,230 and 624 Juliet functions, none flagged, and G1 would not have counted
them either. The risky flag fired on `malloc` and `free` but not on C++ `new`
and `delete`.

**Done.** Both macros are in the vocabulary at their functions' weights,
`ALLOCA` as an allocation too; `new` and `delete` at malloc's and free's 0.4,
matched by the risky flag through Joern's operator names. Against the
previous build (`data/logs/build_3_compare.txt`): only the risky and alloc
columns changed, risky from 0 to 1 on 3,433 `new`, 2,644 `delete`, 3,670
`ALLOCA` and 624 `SNPRINTF` calls, alloc on the 3,670 `ALLOCA` calls; no such
call is left unflagged; labels, edges and dimensions are unchanged. PrimeVul's
uppercase project macros (`STRLEN` in 91 functions, `FREE` in 84, fewer for
the rest) are left out: their definitions vary by project and were not read.

**Status.** Resolved.

## 14. The corpus lexer misreads three C++ lexical forms

**Measured.** `cfunc.lex`, which function extraction and fids use, ends a raw
string at its first inner `"`, reads a digit separator (`1'000`) as the start
of a character literal, and ends a `//` comment at a newline that a trailing
backslash splices away. Each exposes literal or comment text as code or hides
code, reproduced on small inputs. In the corpus: 52 functions with a raw
string (8 in val or test), 4 with a `//` comment line continued by a
backslash (all test), and at most 2 with a digit separator. Whether it changed
the extraction of any of them was not measured.

**Status.** The corpus stays frozen; fids depend on this lexer. G1 does not use
it: its own tokeniser handles all three, with tests for each.

## 15. Gate scores tie in large blocks

**Measured,** on the scores of run `20260924T123925Z-96d9999`: G1 gives exactly
0 to 51.9% of test and 59.0% of val (no vocabulary name and no `[`), and G2 to
21.3% of test and 36.1% of val (no risky, alloc or deref node). G1 has 112
distinct scores on test, G2 3,279. G1's `1 - exp(-sum)` rounds to exactly 1.0
from a sum of about 37; 3 val or test functions reach that (sums 48.8 and
up) and tie at 1.0.

The first scoring run (`20260924T114252Z-90e0e25`) summed G1's weights in
floats, so equal sums such as strcpy (0.9), memcpy with one `[` (0.7 + 0.2)
and strlen with three `[` scored a rounding error apart: 11 tie groups over
1,030 test functions were split, and G1 had 123 distinct test scores. Weights
now add exactly; in the new run every weight total has one score, 506 G1
scores moved by at most 2.2e-16, and G0 and G2 are identical to the first
run's. The first run is superseded.

**Effect.** At a threshold between the tied score and the next, a whole block
is admitted or rejected at once. A gate may therefore meet a recall target only
by admitting everything.

**Status.** Decided for M7: a tied group is admitted or rejected whole, with no
random tie-breaking or interpolation in the headline table; a gate that meets a
target only by admitting everyone is reported at 0% calls saved.

## 16. G3 on val, and what val is made of

**Measured,** run `20260925T102440Z-b579059` (all four gates; G0–G2 identical
to run `20260924T123925Z-96d9999`), on val. Test functions were scored, as for
every gate, but test was not used for training or checkpoint selection and no
test performance was computed. Five seeds trained on CPU, 10.5–10.7 s an epoch, 66 minutes in all, every seed
stopped by patience:

| seed | best epoch | epochs run | val AUC-PR |
|---|---|---|---|
| 0 | 67 | 82 | 0.6643 |
| 1 | 44 | 59 | 0.6157 |
| 2 | 111 | 126 | 0.6415 |
| 3 | 42 | 57 | 0.5921 |
| 4 | 31 | 46 | 0.5817 |

Mean 0.6190, sd 0.0342, against the majority baseline of 0.0850 (704 of 8,281
val functions vulnerable). These values chose each seed's epoch, so they
favour G3; the comparison is on test.

Val's vulnerable functions are 83.0% Juliet (584 of 704): Juliet is 1,450 val
functions at 40.3% prevalence, PrimeVul 6,831 at 1.8%. A score that only says
which dataset a function comes from reaches 0.3486. By dataset:

| val AUC-PR | all | Juliet | PrimeVul |
|---|---|---|---|
| prevalence | 0.0850 | 0.4028 | 0.0176 |
| G1 | 0.2528 | 0.3992 | 0.0427 |
| G2 | 0.1251 | 0.4060 | 0.0281 |
| G3, seeds 0–4 | 0.58–0.66 | 0.65–0.75 | 0.041–0.053 |

G1 and G2 sit at Juliet's prevalence: its vulnerable and fixed variants call
the same APIs. On PrimeVul every gate is at 1.6–3.0 times prevalence.

Val loss and val AUC-PR part ways: seed 2's lowest weighted val loss was at
epoch 41 (0.5914), its best AUC-PR at epoch 111 with weighted val loss 0.6572.
Weighted val loss worsened while ranking improved; stopping on AUC-PR, as
specified, keeps training through it. Each seed's val and test logits are kept
in `g3/seed{k}/logits.parquet` (range −43.6 to 8.2; no score is exactly 0 or
1).

**Effect.** Pooled figures are carried by Juliet. The per-dataset breakdown
the spec asks for (§9.2) is needed to read any gate's result.

**Status.** Reported.

## 17. Juliet states its label in its source

**Measured.** All 2,962 Juliet functions in val and test carry `FLAW`, `FIX`
or `POTENTIAL FLAW` comments and at least one name that states the label or
the CWE: 944 distinct names such as `CWE121_..._01_bad`, `goodG2B` and
`dataBadBuffer`. An auditor shown the source reads the answer. The gates do
not see it: G1 counts vocabulary names outside comments, and the graph
features carry no names.

**Done.** The auditor is shown a cleaned copy (`auditor/clean.py`, version
`clean-v1`): every comment removed, and Juliet's label and CWE names renamed
consistently, by a lexical rule that never reads the label. Over all 16,116
val and test functions: the token sequence, renames applied, is identical to
the original's; no literal changed; no Juliet name still states a label or CWE.
The corpus, fids, graphs and gate scores are untouched.

**Left in literals, not removed:** `"Benign, fixed string"`, 735 times in
Juliet val and test. It is Juliet's dead-code filler and tracks the label: on
train, 10.8% of Juliet functions containing it are vulnerable against 49.3% of
those without. PrimeVul's residual words are ordinary names (`gf_bad_param`,
`prefix`). Literal contents can decide an overflow, so none is redacted
automatically.

**Done.** All 735 occurrences are `printLine("Benign, fixed string");`. The
cleaner (`clean-v2`) swaps that exact literal, whole, for `"Sample message
text."`, the same length, whatever the label; no other literal is touched.

**Checked,** over all 16,116 val and test functions: `g++ -E` gives the same
output before and after comment removal for 16,044, and fails alike on both for
the other 72 (a missing header, for one), so none differs. Renames applied,
the token sequence is unchanged; no literal but the filler changed; no Juliet
name and no leak word is left in Juliet. Two cleaner bugs no corpus function
triggers were fixed first: a line splice could end a raw string early, and a
multi-line block comment followed by `#` could start a directive; `g++ -E` is
now a test oracle for such cases.

**Status.** Resolved.

## 18. The prompt looks for memory errors; PrimeVul's vulnerabilities are wider

**Measured.** The spec's reasoning steps (§8.2) are about buffers, sizes and
bounds. Of PrimeVul's 836 vulnerable train functions, 278 (33.3%) have an
out-of-bounds CWE (119, 125, 787 and kin); the rest are CWE-200, 20, 416, 476,
264, 399 and others.

**Effect.** A buffer-only prompt steers the auditor away from much of what is
evaluated. The 33.3% is not a ceiling on recall: the other CWEs include memory
errors a buffer-minded reading can still catch, such as use-after-free, and
sharing one auditor across gates does not remove the mismatch.

**Done.** Prompt `v2` widens the steps to allocation, release and access, size
arithmetic, and the handling of input, resources, errors and sensitive data.
Its identity covers the whole protocol, so v1 verdicts can never be reused.

**Status.** Resolved; the wording may still be revised before the paid run,
as a new version.

## 19. The call ceiling is below the audit set

**Measured.** val and test hold 16,116 functions; `auditor.max_calls` is
15,000, and repair requests and re-sends count against it too.

**Status.** Open: set with the production model and priced budget, without
shrinking the audit set to fit.

## 20. The M7 mock run

**Run** `20260926T113717Z-2e3fe6b` (`configs/mock.yaml`), 2026-09-26. The graph
rebuild under the current code kept content digest `62177e845311d609`; only the
build key moved (`50c1151807faeea5`), because M6 changed `dot_to_pyg.py`. G3
retrained on CPU in 66 minutes; all five seeds' model tensors, best epochs,
val AUC-PR and per-epoch curves are identical to the M5 run's, as are all eight
gates' scores. The mock audit covered all 16,116 val and test functions in
17,094 requests (978 repairs, 175 unparseable, no transport failure, $0).
Evaluation, 1,000 bootstrap resamples and the report took under a minute. The
M5 run is untouched.

**What mock numbers mean.** MockProvider's verdicts are pseudo-random and do
not depend on the label, so precision, recall and F1 in these tables mean
nothing. Recall retained, though, then follows each gate's own recall on the
test labels: the mock tables and figure show how the real gates rank real test
functions. Every threshold was chosen on val and nothing was tuned; any change
to a gate, feature, prompt or setting made after seeing these curves would be
fitted to test, and must not happen.

A review then found recall retained was computed from two rounded recalls,
so an operating point meeting a target exactly could be passed over (19/20
gave 0.9499999999999998). It is now counted exactly; re-evaluated, none of
the run's 32 operating points moved, and test recall retained changed by at
most 2.2e-16. Each seed's bootstrap intervals are now exported too.

**Status.** Reported. The paid audit waits on the production model, the priced
budget and `max_calls`.

## 21. GPT-4o mini under prompt v2 calls nearly everything vulnerable

**Measured.** A pilot of prompt v2 on 40 functions drawn at random from val
and test (seeded, label-blind; `af audit run --sample 40`): 39 VULNERABLE, 1
SAFE, against about 9% of val and test that are vulnerable. Only the verdicts
were counted; no val or test label was read. Cost and format were sound: 497
prompt and 639 completion tokens a function, no answer near the 1,024-token
cap, none repaired, $0.0183; the remaining 16,076 functions would cost $7.37
(rough 95% range $6.84-7.89).

**Effect.** An auditor that flags almost everything adds almost nothing after
the gate: end-to-end recall would follow each gate's own recall and precision
would sit near the base rate.

**Done.** Prompt v3 asks for a named line and a concrete triggering condition
before a VULNERABLE verdict. `af audit develop --prompt-version V` judges a
prompt on a seeded, balanced sample of train functions (50 per dataset and
label), in a cache of its own that no evaluation reads, and reports TPR, FPR
and the share of VULNERABLE verdicts to expect on val and test. A prompt is
chosen on train only. The pilot's 40 v2 answers stay cached under v2.

**Selection rule, fixed before any development result:** v2, v3 and v4 (v3
with parameters treated as untrusted instead of excusing defects that need
callers to break the function's assumptions) are each run on the same train
sample. The prompt with the highest expected F1 on val and test, computed from
the train TPR and FPR per dataset, train's prevalence and val and test's
dataset mix, is chosen; within 0.02 of each other, the cheaper one. No val or
test label is used.

**Prompt result** (train, 200 functions each, GPT-4o mini): expected F1 on val
and test 17.7% (v2), 17.7% (v3), 17.6% (v4); all within 0.02, so the rule
takes the cheapest, v4 ($0.0750 against $0.0753 and $0.0923). On PrimeVul no
prompt separates the classes: v4 calls 98% of vulnerable and 94% of safe
functions vulnerable (v3 96% and 98%); expected precision stays at the base
rate, 9.7%.

**Model rule, fixed before any candidate result:** GPT-4.1 mini (pinned to
OpenAI) and Codestral 2508 are run with prompt v4 on the same train sample. The
model with the highest expected F1 on val and test is chosen, provided its
full audit, estimated from its measured tokens, fits the $25 budget; if none
beats GPT-4o mini by more than 0.02, GPT-4o mini is kept.

**Candidate result** (train, prompt v4, 200 functions each): expected F1 on
val and test 24.5% for GPT-4.1 mini and 20.7% for Codestral, against 17.6% for
GPT-4o mini and 17.5% for calling every function vulnerable, so GPT-4o mini
adds nothing over flagging everything. GPT-4.1 mini's gain is on Juliet (it
calls 26% of safe functions vulnerable, against 82%); on PrimeVul it calls 54%
of vulnerable and 62% of safe functions vulnerable, which shows no useful
separation in this sample of 50 per class (not a demonstration that it is at
chance). Its full audit was first put at $24.84, from the sample's 50/50
labels; weighted by train's prevalence, as the performance projection is, it
is $21.35. 20 of its 22 repairs followed answers cut off at 1,024 tokens. 39
of its 44 false alarms on safe train functions invoke a NULL argument, 30
reason about callers or untrusted parameters: v4's "treat parameters as
untrusted" asks for exactly that.

**Decided, before measuring it:** GPT-4.1 mini, pinned to OpenAI, with prompt
v3, chosen on principle rather than on results: a defect needs a named line
and trigger, and a function may rely on what its callers guarantee, which is
what the labels (a function that needed a security fix) describe. The answer
cap rises to 2,048 tokens. This setup is measured once, on 200 fresh train
functions (50 per dataset and label, none in the development sample, drawn
with the config seed and kept with every result, failures included), under a
$1 ceiling, and then frozen: poor accuracy is reported, and only a
demonstrable implementation or protocol failure reopens it. That run is the
last pilot; no further val or test pilot is run. The production budget is
then set from its measurements, as a separate decision.

**Disclosed:** the verdicts (not the labels) of the 40-function pilot on val
and test prompted this development. No val or test label was read, but
held-out outputs did influence the process.

**Limitation:** v3 does not count a defect that needs the function's callers
to break its evident assumptions, so it can miss vulnerabilities whose
exploitability depends on caller context; and a SAFE verdict on a function in
isolation does not show the surrounding program safe.

**Status.** Confirmed and frozen (§23), after a second round of candidates (§22) kept this setup.

## 22. A second round of candidate auditors, before the confirmation

**Why.** Before the confirmation the choice was widened once more, to two
open-weight models, Qwen3-235B-A22B-Instruct-2507 and Qwen3-Coder-480B-A35B-
Instruct, neither of which thinks. Thinking models are left out of this paper:
their hidden reasoning is billed as output and is cut off by the 2,048-token
cap, so they would change the settings, the budget and the protocol. The round
uses train functions only; no val or test function or label is read. The
freeze starts at the confirmation, after it.

**Settings, the same for every candidate:** the production settings, so that
whichever model is chosen was measured in the setup it will run in: prompt v3,
a 2,048-token cap, temperature 0 and the §21 development sample (seed 42, 50
per dataset and label). GPT-4.1 mini is run again under them, because its §21
result was measured with prompt v4 and a 1,024-token cap. Each open-weight
model is pinned to one host, with no fallback. The host is chosen by one rule,
fixed before any result: the cheapest host OpenRouter lists on 2026-10-03
whose precision is fp8 or higher, whose 30-minute uptime is at least 99% and
whose status is operating. For Qwen3-235B that is `gmicloud/fp8` ($0.0875 in,
$0.35 out per 1M tokens; uptime 99.42%); `nebius/fp8` and `parasail/fp8` were
also eligible, `deepinfra/fp8`, `novita/fp8` and `venice/fp8` had uptime under
99%, and `alibaba`, `streamlake` and `google-vertex` list no precision. For
Qwen3-Coder it is `venice/fp8` ($0.35 in, $1.50 out; uptime 100%):
`deepinfra/turbo` is cheaper but fp4, `novita/fp8` lists no uptime, and
`google-vertex` and `alibaba` list no precision.

**Selection rule, fixed before any result:** as in §21. Expected F1 on val and
test is computed from each model's train TPR and FPR per dataset, train's
prevalence and val and test's dataset mix. The model with the highest expected
F1 is chosen, provided every sampled function got a verdict and its full
audit, as projected in the run's report (`expected_full_audit_usd`), fits the
$25 budget. GPT-4.1 mini is kept unless another model beats it by more than
0.02, so a tie keeps it; two challengers within 0.02 of each other: the
cheaper one. If another model is chosen, `configs/production.yaml` is changed
to it before the confirmation, which then runs once on it as in §21.

**Noise.** At 50 functions per dataset and label each rate is uncertain by
roughly 10 to 14 points, so 0.02 is a weak margin and the best of three is
partly luck. The confirmation on fresh functions measures the winner without
that selection. All three models of this round, and the earlier ones, are
reported whatever the outcome.

**Corrections made while setting this up.**
- The candidate configs for GPT-4.1 mini and Codestral extended
  `configs/production.yaml`, so after the freeze they would have run at a
  2,048-token cap, and Codestral pinned to OpenAI. They now stand alone, as
  every second-round candidate does, and both recorded runs are answered
  entirely from the cache under them.
- The full-audit cost had been computed by hand ($21.35 for GPT-4.1 mini,
  after weighting by prevalence). `af audit develop` now projects it in its
  report, and reproduces $21.35 for the recorded GPT-4.1 mini run. For
  Codestral it gives $12.06: the $14.65 quoted earlier weighted each dataset's
  two classes equally, the mistake that first put GPT-4.1 mini at $24.84.
- Qwen3-Coder at its cheapest host, which serves it at fp4, would cost about
  $14 for the full audit at GPT-4.1 mini's token use; at fp8, the host the rule
  picks, about $19.6.

**Results so far** (train, prompt v3, 2,048-token cap, the §21 development
sample; run 2026-10-05):
- GPT-4.1 mini: expected F1 on val and test 33.4% (precision 20.8%, recall
  84.8%, 39.2% called vulnerable). Juliet: 100% of vulnerable and 22% of safe
  functions called vulnerable. PrimeVul: 34% and 36%, still no useful
  separation in this sample. 1 repair, after an answer cut off at 2,048 tokens
  (22 repairs under v4 at 1,024); none unparseable; 201 requests, $0.2482;
  full audit projected at $21.10. Against §21's 24.5% under v4 and a
  1,024-token cap, it calls fewer PrimeVul functions vulnerable (36% of safe
  ones, from 62%; 34% of vulnerable ones, from 54%); prompt and cap changed
  together, so their effects are not told apart. OpenRouter reports the model
  as the alias `openai/gpt-4.1-mini`, served by OpenAI, with no fingerprint;
  its model list gives `openai/gpt-4.1-mini-2025-04-14` as that alias's
  canonical slug, the only snapshot OpenAI lists.
- Qwen3-Coder on `venice/fp8`: expected F1 31.9% (precision 19.6%, recall
  85.6%, 41.9% called vulnerable). Juliet: 98% and 32%. PrimeVul: 44% and 38%.
  12 repairs, all after answers that ended without the verdict line, none cut
  off; none unparseable; 212 requests, $0.2257; full audit projected at
  $16.83. It does not beat GPT-4.1 mini.

**The Qwen3-235B run, stopped part-way** (2026-10-05). With 8 requests in
flight, `gmicloud/fp8` refused 254 of 413 requests with a 429 and answered
about 20 a minute; the run was interrupted with 147 of the 200 functions
answered. Nothing is lost: a resumed run sends only what is missing, and 9 of
the 53 missing functions keep a first answer already paid for. For this
candidate alone, requests in flight drop to 2 and the waits between re-sends
rise to 15, 30 and 60 s. Neither is part of a request's identity, so the
cached answers stand, and no verdict of this run had been compared with a
label when the change was made. A refused request is held at its worst case
against the $1 ceiling, as every transport failure is, although a 429 is not
billed: $0.2558 of the $0.3167 counted so far. If this model is chosen, the
same host limit applies to the full audit: at about 20 requests a minute,
16,116 functions take roughly 14 hours.

**The third result.** Qwen3-235B on `gmicloud/fp8`, resumed at 2 requests in
flight: expected F1 34.2% (precision 21.0%, recall 91.3%, 41.8% called
vulnerable). Juliet: 100% of vulnerable and 40% of safe functions called
vulnerable. PrimeVul: 62% and 36%. 17 repairs, all after answers cut off at
2,048 tokens (its answers are long: median 830 tokens, a tenth above 1,642);
none unparseable; 217 answered requests, $0.0835; 278 more refused with a 429,
24 of them after the slow-down; full audit projected at $6.70. Two cut-off
answers were billed 2,093 and 2,214 completion tokens: this host does not hold
the cap exactly.

**Choice, by the rule.** Expected F1: GPT-4.1 mini 33.4%, Qwen3-235B 34.2%,
Qwen3-Coder 31.9%. Every sampled function got a verdict from all three, and
every projected audit fits $25 ($21.10, $6.70, $16.83). Qwen3-235B leads by
0.7 points, inside the 0.02 margin, so GPT-4.1 mini is kept and
`configs/production.yaml` is unchanged.

**Observed, and not used for the choice.** Of the eight model and prompt
combinations tried on this sample, Qwen3-235B is the only one that calls
clearly more vulnerable than safe PrimeVul functions vulnerable: 31 of 50
against 18 of 50, a difference of 26 points (95% interval 7 to 45; Fisher's
exact p = 0.016, and 0.13 after a Bonferroni correction for the eight). The
other seven lie between -10 and +6 points. That is suggestive, not
established. The rule's measure sets it against Juliet, where Qwen3-235B calls
40% of safe functions vulnerable and GPT-4.1 mini 22%.

**Status.** The second round kept GPT-4.1 mini; its confirmation is §23.

## 23. The confirmation: GPT-4.1 mini with prompt v3 is frozen

**Measured** (2026-10-05; `af audit develop --prompt-version v3 --final`; 200
fresh train functions, seed 42, 50 per dataset and label, none of them in the
development sample; kept under `cache/llm/confirm/`): expected F1 on val and
test 38.7% (precision 24.6%, recall 89.9%, 35.1% called vulnerable), against
17.5% for calling every function vulnerable. Juliet: 100% of vulnerable and
24% of safe functions called vulnerable. PrimeVul: 56% and 30%. No repair,
none unparseable, no answer cut off (the longest 1,688 tokens), no transport
failure; 200 requests, $0.2378. Every request was answered by
`openai/gpt-4.1-mini` through OpenAI.

**Frozen.** No implementation or protocol failure: the pinned model and
provider answered every request, every sampled function has a verdict, and
each verdict is the parsed last line of its answer. `configs/production.yaml`
(GPT-4.1 mini pinned to OpenAI, prompt v3, a 2,048-token cap, temperature 0)
is frozen as of this run, which was the last pilot.

**How far 50 functions go.** The same setup on the development sample (§22)
gave 33.4%: Juliet 100% and 22%, PrimeVul 34% and 36%. Between the two samples
its share of vulnerable PrimeVul functions called vulnerable moved from 17 of
50 to 28 of 50 (Fisher's exact p = 0.044), and the confirmation's PrimeVul
gap, 26 points, is as wide as the one that set Qwen3-235B apart in §22. Rates
from 50 functions move by this much, so §22's differences between models lie
within it. Over both samples (100 vulnerable and 100 safe PrimeVul train
functions) the setup calls 45% and 33% vulnerable, a gap of 12 points (95%
interval -1 to 25): separation on PrimeVul is not established. On Juliet it is
100 of 100 against 23 of 100. The confirmation is the estimate declared in
advance and took part in no choice; the development sample did.

**Budget, from these measurements.** The confirmation's cost per vulnerable
and per safe function in each dataset, at train's prevalence, over the 16,116
val and test functions: $19.25 (95% range $17.56 to $20.94). Cross-checks: the
same setup on the development sample projects $21.10 ($18.39 to $23.80) and
both samples together $20.17 ($18.58 to $21.77); a projection from the val and
test requests' own sizes (measured tokens a character, answer length fitted
on prompt length) gives $20.82. The assumption-based figure of `af audit
estimate`, $14.43, assumes 400 completion tokens a function where about 600
were measured. If every answer used the whole cap the audit would cost $67.28,
so the ceiling bounds the spend, not the worst case; the eight largest
requests reserve $0.09 together. At 4.6 s a request and 8 in flight the audit
takes about 2.6 hours. Spent so far, on the val and test pilot and the train
trials: $1.47.

**Ceiling, decided separately** (2026-10-06): $25, above every projection's
95% range ($23.80 at the widest). `configs/production.yaml` records it, and
its pre-spend estimate now rests on the confirmation's measurements: 3.73
characters a prompt token over val and test's mix of datasets, 615 completion
tokens a function at train's prevalence, and the size of every request rather
than of a sample. That estimate is $19.49. The account may hold less credit
than the audit costs: OpenRouter answers 402 when credit runs out, which
settles at $0 and is not re-sent, so the audit stops short without loss and
resumes once credit is added.

**Status.** Frozen, ceiling set. Open: the paid audit.

## 24. Before the paid audit: one crash fixed, two rules written down

**Found** in a last review of what only a full-size run on the real provider
exercises. OpenRouter documents that when a provider fails after sending its
headers, the reply is `200 OK` holding only an `error` object and no
`choices`. The client read `choices[0]` and would have stopped the whole run
on such a reply, leaving its reservation unsettled. None occurred in the
1,919 real answers so far (1,865 finished, 54 cut off at the cap, none empty,
no request refused).

**Done.** Such a reply is now a transport failure: sent again within the retry
limit, held at its reservation, never a verdict. A refused request now keeps
the provider's own message beside its status code, so that a moderation flag
can be told from a guardrail or a key without permission. Neither changes
what is sent or how an answer is read.

**Rules fixed before the audit.**
- A function whose request the provider refuses for its content (OpenRouter
  moderates this model's input and answers 403) has no auditor verdict. It is
  not dropped: it is evaluated as unparseable (safe in the headline,
  vulnerable in the sensitivity table), and its count and the reasons given
  are reported. A refusal for lack of credit, a bad key or a rate limit is
  never a verdict and is sent again. The record for such a function is
  written only once a refusal of this kind has been seen and read.
- An empty answer is an answer without the verdict line: it takes the one
  repair (BUILD_SPEC §8.2), and the number of empty first answers is reported.

**Rehearsed** at full size with fake, label-blind answers under the production
config's prices and ceilings, in a scratch cache and a copy of the run:
16,116 functions in 17,094 requests, a second pass answered entirely from the
cache, the evaluation, and all 32 report files, none of them labelled mock.
The real cache and the prepared run were not touched.

**Status.** Fixed and recorded. The paid audit has not started.

## 25. Four failure paths found by review before the paid audit

**Reported** by an outside review of the audit code on 2026-10-07. Each was
reproduced against commit 43832e7 in a scratch cache before any change.
1. A choice that ended in an error was read as an answer. A reply with
   `finish_reason: "error"` whose partial text held a verdict line was cached
   as VULNERABLE, for good. OpenRouter's non-streaming choice carries an
   optional `error`; §24 had wrongly taken that for a streaming-only case.
2. The provider's own charge was discarded. OpenRouter returns `usage.cost`,
   the prompt tokens read from its cache and a generation id with every reply;
   only the token counts were kept, priced at the configured list prices. A
   reply with 1,024 of its 1,500 prompt tokens cached was recorded at $0.00076
   against a reported $0.00045.
3. Out of credit, the pass kept sending: four refusals for four functions, no
   verdict, exit status 0. On the full audit each such pass could have used up
   to 16,116 of the 32,232 requests allowed.
4. An unplanned exception in one worker did not stop the others. Leaving the
   thread pool waits for every queued function, so each was still sent while
   the exception surfaced. §24 was wrong to say such a failure "would have
   stopped the whole run": had it come with every answer, every request would
   have been sent and paid for with nothing kept, until unsettled reservations
   reached the cost ceiling.

**Done.**
1. A reply with an `error` object, with or without choices, or a choice that
   carries an `error` or ended in `error`, is a transport failure: sent again
   within the retry limit, held at its reservation, never a verdict.
2. Every answer keeps `reported_cost_usd`, `cached_tokens` and
   `generation_id`; a record sums the reported cost of its attempts and the
   ledger's summary totals it. The ledger, its ceilings and the evaluation stay
   on tokens at the configured list prices, the higher figure whenever cached
   tokens are billed below list; both totals are reported.
3. A 401 or a 402 is a refusal for the account: it settles at $0 and stops the
   sending, one refused request rather than one for every function left. A
   pass that leaves any function without a verdict, for errors, a ceiling or
   the account, exits with status 1 and says how many are left.
4. A worker that fails in an unplanned way stops the sending from its own
   thread before the failure surfaces, and what is queued is cancelled; only
   requests already in flight finish.

**Checked.** A regression test for each (16 new tests, 427 in all), `af
smoke`, and a full-size rehearsal with fake, label-blind answers under the
production config in a scratch cache. Credit running out after 6,000 answers
halted the pass with one refused request and 5,633 functions done; the next
pass audited the other 10,483, sending again 22 answers that ended in an
error; a third sent nothing. 17,094 answers in all with the same verdict
counts as §24's rehearsal, so no function was answered twice, and every
attempt carries a generation id and a reported charge. Nothing in what is sent
or in how a whole answer is read has changed, so the frozen setup and its
confirmation stand.

**Not changed.** A 403 stays a refusal of one request: OpenRouter uses it for a
moderation flag as well as for a blocked account. A long provider or network
outage still holds a reservation for every failed try.

**Status.** Fixed. No config changed, so the prepared run stands. The paid
audit has not started.

## 26. A run of failed requests now halts the pass

**Why.** §25 left one weakness open: while the provider or the connection is
down, every try of every function fails, and each failed try is held at its
reservation (about $0.004, the median request) and counts as a request. With 8
requests in flight and waits of 2, 4 and 8 s, that is about 137 failed tries
and $0.57 held a minute. The audit is expected to cost $19 to $21 under a $25
ceiling, so some 7 to 10 minutes of outage would have filled the ceiling with
reservations for requests that were never billed, and the audit could then
only be finished in a new run with a higher ceiling.

**Done.** `auditor.stop_after_failures` (32: every request in flight failing
every try it has). When that many requests in a row have failed with none
answered in between, the pass halts: nothing more is sent, the wait before a
re-send is cut short, and the pass exits with status 1 naming the last
failure. An answer in between starts the count again, so a throttled provider
that still gets through is not halted. Refused requests count like failed
ones; a refusal for the account (§25) still halts at once.

**Checked.** Four tests (431 in all), `af smoke`, and a full-size rehearsal
with fake, label-blind answers under the production config in a scratch
cache: with the connection gone after 9,000 requests the pass halted after 33
failed requests, $0.1363 held, 8,470 functions done; the next pass audited the
other 7,646. 17,094 answers in all with the same verdict counts as before.

**Effect on the runs.** The setting is part of a run's recorded auditor
config, so the run prepared on 2026-10-06 (`20261006T121241Z-55833e1`) no
longer matches and is superseded by one prepared from this commit; the mock
run `20261001T140157Z-fd0a40f` can no longer be evaluated again under the
current config, as its figures need not be. Nothing in what is sent or in how
an answer is read has changed.

**Status.** Done. The paid audit has not started.

## 27. A second review: the wait a reply asks for, two statuses, refusals

**Reported** by an outside review on 2026-10-07. Each was reproduced against
commit 93afa26 in a scratch cache before any change.
1. A wait named by the provider was ignored: a 429 asking for 6 s was followed
   by the next request 2.0 s later. With §26's guard, a rate limit outlasting
   the three waits (14 s) would have halted the pass for nothing.
2. Two statuses were misread. A 408, the request timing out, was taken for a
   refusal and never sent again. A 402 marked `openrouter_in_flight_budget`,
   credit held for requests still in flight, was taken for credit run out and
   halted the pass with the other functions unsent.
3. A model's own refusal was lost. OpenRouter returns it in `message.refusal`
   with an empty answer and `finish_reason: "content_filter"`; the record kept
   two empty answers and the verdict `unparseable`, without the refusal's
   words.

**Done.**
1. The client passes on a reply's standard `Retry-After`. The pass grants it
   to every thread, since a limit is the key's: no request is sent before it
   is over, up to `auditor.max_wait_s` (300 s). A provider that asks for more
   is asked again after that, until the guard halts the pass; a halt or an
   interrupt cuts the wait short.
2. A 408 is a transport failure: sent again, held at its reservation. So is a
   402 that names a wait or is marked as the in-flight budget; a 402 with
   neither still halts the pass as credit run out, as OpenRouter's guide has
   it. A refused request's record now carries the provider's metadata (its
   error type, a moderation flag's reasons) beside its message.
3. Every attempt keeps `refusal`, and a pass counts them. The verdict policy
   is unchanged (§24): the empty answer takes its one repair, and is
   unparseable if that fails too.

**Checked.** Eleven more tests (442 in all), `af smoke`, and a full-size
rehearsal with fake, label-blind answers under the production config in a
scratch cache. A 12-second rate limit asking for 5 s at a time, one 408 and
eight refusals were absorbed in a single pass: 16,116 functions audited, 20
failed requests sent again, $0.0846 held, nothing halted, every refusal's
words kept.

**Effect on the runs.** `max_wait_s` is part of a run's recorded auditor
config, so the run prepared earlier today (`20261007T114236Z-93afa26`) is
superseded by one prepared from this commit. Nothing in what is sent or in how
an answer becomes a verdict has changed.

**Status.** Fixed. The paid audit has not started.

## 28. A third review, and a read-through of the audit, evaluation and report code

**Reported** by an outside review on 2026-10-07. Each was reproduced against
commit 6321f0a in a scratch cache before any change.
1. A wait a reply asked for could be cut short. A worker waited to the
   deadline it first read, then sent without looking again, though another
   thread's reply had meanwhile moved the deadline. With two requests in
   flight, refused at 0.1 s and 0.6 s and each asking for 1.0 s, the next
   request went out at 1.11 s, not 1.60 s.
2. `af audit develop` lacked the audit's guard on a function begun under
   another request. Stopped between a first answer and its repair, then
   resumed under another endpoint, it sent the function afresh: one function
   under two request digests. The production path was not affected.
3. The figure drew G0 at (0, 1) whatever the data. With an auditor that finds
   no vulnerable function the tables say N/A, and the figure still showed
   recall retained 1.

**Found** by reading the audit, client, cache, evaluation and report code
again after it, and reproduced the same way.
4. A 200 reply that could not be read as an answer was a failure nobody had
   planned for, which stops a whole pass: a body that is not the JSON it
   claims to be (cut off on the way), a reply without `usage`, which
   OpenRouter's schema leaves optional, or one without a message.
5. The ceiling a pass reports was taken from whichever thread reported first,
   not from where the ceiling was met. No wrong label appeared in 150 trials,
   but the order is not guaranteed.
6. A verdict record was renamed into place without being flushed to disk.
   After a power cut it could be left empty, and a record is never replaced.
7. A 409 was read as a refusal; the SDK's own retries hold it worth sending
   again.

**Done.**
1. The wait is read under the lock the reservation is made under, in a loop,
   so a longer one is always seen.
2. Development and confirmation runs refuse a function begun under another
   request, before anything is sent, by the audit's own check.
3. G0 is drawn from the data and only where recall retained is defined;
   otherwise the figure says that it is undefined.
4. All of them are transport failures: sent again, held at their reservation,
   never a verdict and never the end of the pass.
5. The ceiling is kept on the pass, where it is met.
6. The record is flushed before it takes its name.
7. A 409 is sent again.

**Checked.**
- A regression test for each (464 tests in all) and `af smoke`.
- A randomized test: a provider failing at random in every way the client can
  report (dropped connections, rate limits with waits, refusals, the account
  refused, failures nobody planned, answers without a verdict, empty answers),
  pass after pass until every function has a verdict. Over 8 seeds in the
  suite and 400 more in scratch, no attempt was answered twice, no ceiling
  was passed, and every record matched the ledger's answers.
- The evaluation recomputed from the raw files (functions, cached verdicts,
  ledger lines, gate scores, cohort) by a separate script in plain Python that
  shares no code with `eval/`, on rehearsal data: 22 of the 32 operating
  points (every gate under the headline policy; G0, G1 and one G3 seed under
  the other), with the val thresholds found by brute force and the val, test,
  gate-only and per-dataset figures. 992 values, none differing by more than
  1.1e-16.
- A full-size rehearsal through the real client and the SDK's own parsing,
  against a fake HTTP server answering in OpenRouter's documented shapes, in a
  scratch cache: 16,116 functions in one pass and 17,164 requests, of which
  142 failed in eight documented ways (a 429 with a wait, 502, 408, a 200
  holding an error, a choice ending in an error, a cut-off body, held credit,
  no usage) and were sent again; 6 refusals kept; no halt; a second pass sent
  nothing. The server checked on every request that its body carried the
  frozen model, cap, temperature and provider pin.
- Every one of the 16,116 val and test requests encodes as UTF-8 and holds no
  NUL.

**Left as it is.**
- A `Retry-After` given as a date instead of seconds is ignored and the
  ordinary waits apply; OpenRouter documents seconds.
- A function whose every request the provider refuses for its content still
  needs the record §24 describes before the evaluation can run. None has
  occurred.
- An empty first answer takes its repair with an empty assistant turn, which
  the OpenAI reference allows.

**Effect on the runs.** No setting changed, so the run prepared at 6321f0a
(`20261007T130559Z-6321f0a`) stands.

**Status.** Fixed. The paid audit has not started.

## 29. The paid audit

**Run** `20261007T130559Z-6321f0a`, GPT-4.1 mini pinned to OpenAI through
OpenRouter, prompt v3, 2,048-token cap, at commit 2d6c024 throughout. From
2026-10-07 14:34 to 2026-10-08 14:30 UTC, in five passes: stopped by hand at
2,301 functions; halted by the guard at 7,842, when the key's own total limit
refused 126 requests with a 403, at $0; stopped at 10,905 and again at 15,218,
each time with the connection gone, so that the 8 requests in flight timed
out; finished on the fifth. A pass that is interrupted records no stage, so
the manifest holds two (`audit/1`, `audit/2`); the ledger holds every request.

**Measured.** 16,116 functions, each with one verdict: 5,803 VULNERABLE,
10,313 SAFE, none unparseable (val 2,914 and 5,629; test 2,889 and 4,684).
16,270 requests: 16,128 answered, 126 refused for the key's limit, 16 timed
out; none unsettled, no attempt answered twice. 12 repairs: 10 after answers
cut off at 2,048 tokens, 2 after a verdict line in another form
(`**VERDICT: SAFE**`, `Verdict: VULNERABLE`). No refusal by the model, no
empty answer, no request refused for its content, no reply ending in an
error. Every answer came from `openai/gpt-4.1-mini` via OpenAI and carries
its generation id. 541 prompt and 588 completion tokens a function.

**Cost.** $18.64 at list prices ($18.6438), against an estimate of $19.49;
OpenRouter reports $18.63 ($18.6299), having read 46,336 prompt tokens from
its cache. The ledger counts $18.71 with the 16 timed-out requests at their
reservations, under the $25 ceiling.

**Checked before evaluating.** Every record is for the request the frozen
config sends now, with the frozen settings; every verdict is the parsed last
line of its last answer.

**Status.** Done.

## 30. Results, as measured

**How.** `af eval simulate` and `af report` on the run above, at commit
2d6c024. Thresholds are chosen on val and applied unchanged to test; all
figures below are test, on the 7,051 test functions with a graph (1,512
Juliet, 5,539 PrimeVul). Every one of the 32 operating points was recomputed
from the raw files by a script sharing no code with `eval/`: 1,424 values,
none different.

**The auditor alone (G0).**

| | functions | vulnerable | called vulnerable, of vulnerable | of safe | precision | F1 |
|---|---|---|---|---|---|---|
| pooled | 7,051 | 767 (10.9%) | 680, 88.7% | 2,082 of 6,284, 33.1% | 24.6% | 0.385 |
| Juliet | 1,512 | 600 (39.7%) | 600, 100% | 159 of 912, 17.4% | 79.1% | 0.883 |
| PrimeVul | 5,539 | 167 (3.0%) | 80, 47.9% | 1,923 of 5,372, 35.8% | 4.0% | 0.074 |

Pooled precision and recall are what §23's confirmation projected (24.6% and
89.9%). On PrimeVul the auditor calls 47.9% of vulnerable and 35.8% of safe
functions vulnerable, the 12-point gap of §23's two train samples together,
and its precision is 4.0% where 3.0% of functions are vulnerable.

**Headline, pooled.** Mean and standard deviation over G3's five seeds; 95%
bootstrap intervals for the others.

| target | gate | functions saved | recall retained | precision | recall | F1 |
|---|---|---|---|---|---|---|
| 0.95 | G1 token scan | 61.2% [60.1, 62.4] | 0.957 [0.942, 0.972] | 0.484 | 0.849 | 0.617 |
| 0.95 | G2 untrained GNN | 30.5% [29.4, 31.5] | 0.951 [0.935, 0.966] | 0.294 | 0.844 | 0.436 |
| 0.95 | G3 trained GNN | 69.5% ± 1.7 | 0.930 ± 0.005 | 0.572 ± 0.031 | 0.824 ± 0.005 | 0.675 ± 0.022 |
| 0.90 | G1 token scan | 73.0% [72.0, 74.1] | 0.800 [0.769, 0.828] | 0.568 | 0.709 | 0.631 |
| 0.90 | G2 untrained GNN | 34.9% [33.9, 36.0] | 0.929 [0.909, 0.947] | 0.305 | 0.824 | 0.446 |
| 0.90 | G3 trained GNN | 82.8% ± 0.8 | 0.841 ± 0.007 | 0.809 ± 0.016 | 0.745 ± 0.006 | 0.776 ± 0.008 |

G3 saves the most functions at both targets and falls short of both on test
(0.930 and 0.841, having met them on val at 0.951 and 0.900). G1 meets the
0.95 target and falls to 0.800 at the 0.90 one (0.922 on val). G2 meets both
and saves about half as much. Cost saved at the 0.95 points: G1 57.7%, G2
25.0%, G3 65.1% ± 2.6.

**By dataset, at the same thresholds.**

| target | gate | Juliet: saved | recall retained | PrimeVul: saved | recall retained |
|---|---|---|---|---|---|
| 0.95 | G1 | 0.0% | 1.000 | 78.0% [76.8, 79.1] | 0.637 [0.532, 0.740] |
| 0.95 | G2 | 4.6% | 0.958 | 37.5% [36.3, 38.8] | 0.900 [0.833, 0.961] |
| 0.95 | G3 | 15.7% ± 1.6 | 0.983 ± 0.011 | 84.2% ± 2.5 | 0.530 ± 0.056 |
| 0.90 | G1 | 15.5% | 0.858 | 88.7% [87.9, 89.6] | 0.362 [0.247, 0.478] |
| 0.90 | G2 | 6.5% | 0.937 | 42.7% [41.4, 44.0] | 0.875 [0.800, 0.941] |
| 0.90 | G3 | 24.4% ± 2.8 | 0.944 ± 0.006 | 98.7% ± 0.7 | 0.065 ± 0.063 |

The pooled savings are almost all PrimeVul functions not sent, and the pooled
recall retained stays high because 600 of the 680 vulnerable functions the
auditor finds are Juliet's. On PrimeVul alone G1 and G3 keep 64% and 53% of
what the auditor finds at their 0.95 points, and 36% and 7% at their 0.90
points; only G2 keeps about 90%, for less than half the savings. The spec
expected the gates to look better on Juliet (§9.2); the size of the gap is
the finding.

**What the auditor adds to a gate** (the gate alone: every admitted function
called vulnerable), at the 0.95 points. Pooled, F1 rises from 0.397 to 0.617
for G1 and from 0.466 ± 0.016 to 0.675 ± 0.022 for G3. On Juliet precision
rises from 0.397 to 0.791 (G1) and from 0.463 to 0.824 (G3). On PrimeVul it
adds nothing: G1's F1 is 0.135 alone and 0.136 with the auditor, G3's 0.173 ±
0.010 alone and 0.152 ± 0.004 with it.

**Description only: thresholds read off test.** The most a gate could save on
test with test recall retained at or above 0.95 is 64.3% for G1 and 64.1% ±
2.2 for G3; at or above 0.90, 67.3% for G1 and 75.9% ± 2.2 for G3; G2 31.5%
and 36.4%. At equal recall retained the trained gate ties the token scan at
0.95 and leads it by about 9 points at 0.90. No operating point may be chosen
this way.

**Functions without a graph** (522 on test, 32 vulnerable; G0 and G1 only):
the auditor finds 13 of the 32; G1 at its 0.95 threshold saves 82.0% of them
and keeps 5 of the 13.

**Reading.** Pooled, the trained GNN saves more LLM calls than the token scan
(69.5% against 61.2% at the 0.95 target), but it does not hold its recall
target on test, and at equal recall retained on test it does not beat the
token scan at 0.95. Its advantage appears at the looser 0.90 level. On
real-world functions neither gate holds recall while saving, and the auditor
itself barely separates vulnerable from safe functions there, so the pooled
headline mostly measures how well a gate tells Juliet from PrimeVul. That the
learned pre-filter is not clearly worth it over a token scan is a valid
finding (BUILD_SPEC §1).

**Not to be done.** No gate, feature, prompt, threshold or setting is to
change in response to these numbers.

**Status.** Reported. Tables and the figure are under
`results/tables/20261007T130559Z-6321f0a/` and
`results/figures/20261007T130559Z-6321f0a/`, outside the repository.

## 31. Added after the results: two columns, and each dataset at thresholds of its own

**What and when.** Both were added on 2026-10-08, after §30's results had
been seen, at commit 94cfae4. Neither changes a gate, a threshold, the prompt
or any setting, and neither replaces a planned figure.

**Unchanged.** The first report (evaluation outputs, tables, figure and
manifest) was kept, with checksums, under
`baseline/first_report_20261007T130559Z-6321f0a/` before anything was built
again. Every value in it is in the rebuilt outputs unchanged: all 32
operating points, the sweeps, the breakdowns, and every column of the 17
earlier tables. The new numbers were recomputed from the raw files by a
script sharing no code with `eval/`: 944 values, none different.

**The columns**, asked for in review before the audit (§21's reporting
changes): `fpr`, the share of safe functions predicted vulnerable, with a
bootstrap interval like the other rates, and the auditor's charges for the
admitted functions in dollars, beside the share of cost saved. At the 0.95
operating points, pooled on test:

| gate | fpr | cost saved | auditor's charges |
|---|---|---|---|
| G0 no filter | 0.331 [0.319, 0.343] | 0% | $8.62 |
| G1 token scan | 0.110 [0.102, 0.118] | 57.7% [56.5, 59.1] | $3.64 |
| G2 untrained GNN | 0.248 [0.236, 0.258] | 25.0% [24.0, 26.1] | $6.46 |
| G3 trained GNN | 0.076 ± 0.009 | 65.1% ± 2.6 | $3.00 ± $0.22 |

A gate alone, every admitted function called vulnerable, has an fpr of 0.324
(G1) and 0.234 ± 0.018 (G3); the auditor behind it brings that to the figures
above.

**The analysis: each dataset alone, at thresholds chosen on its own val
functions.** Not one of the planned comparisons, and to be read as
exploratory. The planned operating points are chosen on all of val, where
Juliet holds 584 of the 632 vulnerable functions the auditor finds, so a
threshold can meet the target while PrimeVul loses its recall (§30). Here a
gate's threshold is the one saving the most val functions of one dataset
with recall retained at or above the target against the auditor alone on
that dataset, applied unchanged to that dataset's test functions.

PrimeVul (val: 6,831 functions, 120 vulnerable, 48 found by the auditor;
test: 5,539, 167 and 80):

| target | gate | functions saved | recall retained | precision | fpr |
|---|---|---|---|---|---|
| 0.95 | G1 token scan | 0% | 1.000 | 0.040 | 0.358 |
| 0.95 | G2 untrained GNN | 0% | 1.000 | 0.040 | 0.358 |
| 0.95 | G3 trained GNN | 21.6% ± 4.9 | 0.973 ± 0.016 | 0.046 ± 0.002 | 0.302 ± 0.017 |
| 0.90 | G1 token scan | 0% | 1.000 | 0.040 | 0.358 |
| 0.90 | G2 untrained GNN | 27.9% [26.8, 29.1] | 0.988 [0.959, 1.000] | 0.046 | 0.303 |
| 0.90 | G3 trained GNN | 28.8% ± 10.4 | 0.958 ± 0.029 | 0.050 ± 0.006 | 0.277 ± 0.039 |

Tuned for PrimeVul, no threshold of the token scan saves a function while
keeping the target on val, at either level; the untrained GNN saves nothing
at 0.95 and 27.9% at 0.90; the trained GNN saves about a fifth of the
functions at 0.95 and holds its target on test. A 0.95 target on 48 found
functions allows 2 to be lost, so these thresholds rest on a handful of val
functions, and G3's seeds differ by 5 to 10 points.

Juliet (val: 1,450 functions, 584 vulnerable, all found; test: 1,512 and
600):

| target | gate | functions saved | recall retained | precision | fpr |
|---|---|---|---|---|---|
| 0.95 | G1 token scan | 15.5% [13.8, 17.3] | 0.858 [0.830, 0.886] | 0.797 | 0.144 |
| 0.95 | G2 untrained GNN | 6.0% [4.8, 7.2] | 0.943 [0.925, 0.961] | 0.798 | 0.157 |
| 0.95 | G3 trained GNN | 29.3% ± 4.1 | 0.912 ± 0.022 | 0.851 ± 0.016 | 0.105 ± 0.013 |
| 0.90 | G1 token scan | 15.5% [13.8, 17.3] | 0.858 [0.830, 0.886] | 0.797 | 0.144 |
| 0.90 | G2 untrained GNN | 8.5% [7.1, 9.9] | 0.908 [0.886, 0.932] | 0.794 | 0.155 |
| 0.90 | G3 trained GNN | 37.1% ± 4.1 | 0.853 ± 0.052 | 0.874 ± 0.025 | 0.081 ± 0.019 |

On Juliet the thresholds met their targets on val (0.95 to 0.97 at the 0.95
level) and G1 and G3 fall short of them on test.

**Reading.** It qualifies §30's, and does not replace it. At the planned
operating points the gates lose much of PrimeVul's recall because Juliet sets
the threshold. Tuned for PrimeVul, the trained gate keeps the recall and
saves about a fifth of the calls at 0.95, where the token scan and the
untrained GNN save none: on real-world functions the learned gate is the
only one of the three with anything to save at that level, and what it saves
is modest. The auditor behind it is weak there (§30), so the recall kept is
that of an auditor finding 48% of the vulnerable functions at a precision of
4%.

**Status.** Reported, as an addition. The planned results are §30's.
