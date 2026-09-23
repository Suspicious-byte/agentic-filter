# Findings: corpus and graph pipeline

Measured before the full export. Corpus: `data/processed/functions.jsonl`
sha256 `53a6ba9ccb3f599b…`, `splits.json` sha256 `7a0e202accb64c91…`, 53,636
functions. The PHP macro profile (§2a) changes only what the parser is told;
both hashes are unchanged by it.

Joern figures come from samples exported into scratch directories, never from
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

**Fix available.** Conflict-free shards, in which no function sits beside one
that defines a name it calls, need 111 shards for the corpus against 108 now.
Under two different such packings, 1,076 of 1,077 PHP graphs were
tensor-identical. Keeping two definitions of the same name apart as well is
not needed and not affordable: 1,989 Juliet records define `goodG2B`, and the
packing grows to 2,206 shards.

**Status.** Open, awaiting a decision.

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

**Effect.** Over a quarter of Juliet graphs in the sample lack statements the
function contains.

**Status.** Open, awaiting a decision. One fix: when a C parse misses code
lines, also parse as C++ and keep the more complete graph.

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

**Effect.** Some graphs lack statements, and their labels still apply.

**Status.** Open. Options: report line coverage per graph as a limitation, or
exclude graphs below a threshold as a new status.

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

**Measured.** Random 1,200 of the mixed sample: 1,128 kept, prevalence 11.00%
before export and 11.70% after. Juliet 238 of 238 ok; PrimeVul 890 of 962
(92.5%).

**Status.** Corpus-wide figures per split come from the full export.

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
