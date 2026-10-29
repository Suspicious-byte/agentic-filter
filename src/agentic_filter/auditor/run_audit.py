"""The one LLM pass (BUILD_SPEC §8.1), and the only code that sends a provider
a request.

One cached audit result per function, shared by every gate. An answer without
the verdict line gets exactly one repair request; if that has none either, the
function is cached as unparseable. A transport failure is sent again up to
transport_retries times and otherwise left an error, never a verdict. Every
request, repairs and re-sends included, counts against max_calls and
max_cost_usd, across runs, through the ledger.
"""

from __future__ import annotations

import json
import logging
import random
import statistics
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from agentic_filter.auditor import clean, prompt
from agentic_filter.auditor.cache import LOCK, Cache, IncompatibleCache, Ledger, namespace, now
from agentic_filter.auditor.client import (
    AccountError,
    Completion,
    Provider,
    ProviderError,
    TransportError,
)
from agentic_filter.config import AuditorConfig, Config
from agentic_filter.data.records import Record
from agentic_filter.eval.metrics import (
    at_prevalence,
    detection_rates,
    expected_cost,
    expected_mix,
    ratio,
)
from agentic_filter.graphs.joern_export import exclusive

log = logging.getLogger(__name__)


class CeilingReached(Exception):
    pass


def settings(a: AuditorConfig) -> dict[str, Any]:
    """Everything that decides what a request is and where it goes. A provider
    route and a reasoning effort join only when set, so requests without them
    keep their identity."""
    route = {"provider_route": a.provider_route} if a.provider_route else {}
    effort = {"reasoning_effort": a.reasoning_effort} if a.reasoning_effort else {}
    return {
        **route,
        **effort,
        "provider": a.provider,
        "base_url": a.base_url,
        "model": a.model,
        "temperature": a.temperature,
        "max_output_tokens": a.max_output_tokens,
        "prompt_version": a.prompt_version,
        "protocol": prompt.protocol(a.prompt_version),
        "clean_version": clean.VERSION,
    }


def render(r: Record, version: str) -> prompt.Messages:
    return prompt.messages(clean.clean(r.source, r.dataset), version)


def bound(request: prompt.Messages, a: AuditorConfig) -> float:
    """The most one request can cost: every byte of it a token (a token is at
    least a byte), and the full output cap. The mock is free."""
    if a.provider == "mock":
        return 0.0
    n = len(json.dumps(request).encode())
    return (n * a.price_per_1m.input + a.max_output_tokens * a.price_per_1m.output) / 1e6


def cost(c: Completion, a: AuditorConfig) -> float:
    if a.provider == "mock":
        return 0.0
    p = a.price_per_1m
    return (c.prompt_tokens * p.input + c.completion_tokens * p.output) / 1e6


def _begun_elsewhere(ledger: Ledger, fid: str, digest: str) -> bool:
    """Whether a function was sent under another request and never finished.
    It would otherwise be finished under this one, its attempts from two
    different requests."""
    return ledger.digests.get(fid, {digest}) != {digest}


def _refuse(mixed: list[str]) -> None:
    if mixed:
        raise IncompatibleCache(
            f"{len(mixed)} unfinished functions were sent under another request "
            f"(first {mixed[0]}); a changed prompt, cleaner or setting needs a new prompt_version"
        )


def _pending(cfg: Config, records: list[Record]) -> tuple[list, list[dict[str, Any]], int]:
    """What is left to audit, the verdict records already cached, and how many
    functions the audited splits hold."""
    a = cfg.auditor
    prompt.get(a.prompt_version)
    ns = namespace(a.provider, a.model, a.prompt_version)
    cache, ledger, st = Cache(ns), Ledger(ns), settings(a)
    todo, done, n, mixed = [], [], 0, []
    for r in records:
        if r.split not in a.audit_splits:
            continue
        n += 1
        req = render(r, a.prompt_version)
        digest = prompt.digest(req, st)
        record = cache.get(r.fid, digest)
        if record is not None:
            done.append(record)
            continue
        if _begun_elsewhere(ledger, r.fid, digest):
            mixed.append(r.fid)
        todo.append((r, req))
    # Refused before anything is sent.
    _refuse(mixed)
    return todo, done, n


def estimate(cfg: Config, records: list[Record]) -> dict[str, Any]:
    """Tokens and cost of what is not cached yet. Sends nothing.

    Before any answer exists it rests on assumptions (characters per token,
    answer length); once some functions are audited, a pilot say, it also
    extrapolates their measured tokens and cost, repairs included.
    """
    return _estimate(cfg, *_pending(cfg, records))


def _estimate(cfg: Config, todo: list, done: list[dict[str, Any]], n: int) -> dict[str, Any]:
    a = cfg.auditor
    cached = len(done)
    sample = random.Random(cfg.seed).sample(todo, min(a.estimate.sample_n, len(todo)))
    chars = statistics.mean(sum(len(m["content"]) for m in q) for _, q in sample) if sample else 0
    prompt_tokens = chars / a.estimate.chars_per_token * len(todo)
    completion_tokens = a.estimate.completion_tokens * len(todo)
    free = a.provider == "mock"
    p = a.price_per_1m
    ledger = Ledger(namespace(a.provider, a.model, a.prompt_version))
    return {
        "functions": n,
        "cached": cached,
        "to_audit": len(todo),
        "sample": len(sample),
        "mean_request_chars": round(chars, 1),
        "est_prompt_tokens": round(prompt_tokens),
        "est_completion_tokens": completion_tokens,
        "est_cost_usd": 0.0
        if free
        else (prompt_tokens * p.input + completion_tokens * p.output) / 1e6,
        "bound_first_attempts_usd": sum(bound(q, a) for _, q in todo),
        "spent_before_usd": ledger.spent,
        "requests_before": ledger.requests,
        "max_cost_usd": a.max_cost_usd,
        "max_calls": a.max_calls,
        "measured_from": cached,
        **(
            {
                "measured_prompt_tokens": statistics.mean(d["prompt_tokens"] for d in done),
                "measured_completion_tokens": statistics.mean(d["completion_tokens"] for d in done),
                "measured_repair_rate": statistics.mean(d["attempt"] > 1 for d in done),
                "measured_cost_usd": statistics.mean(d["cost_usd"] for d in done) * len(todo),
            }
            if done
            else {}
        ),
    }


class _Pass:
    def __init__(self, cfg: Config, provider: Provider, cache: Cache, ledger: Ledger):
        self.a, self.provider, self.cache, self.ledger = cfg.auditor, provider, cache, ledger
        self.settings = settings(cfg.auditor)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        # Why nothing more is sent, when it is not a ceiling: the account
        # refused, or too many requests in a row failed.
        self.halted: str | None = None
        # Which ceiling stopped the sending, set where it was reached: the
        # order in which threads report it is not the order they met it in.
        self.ceiling: str | None = None
        # Requests that have failed since the last one was answered.
        self.streak = 0
        # No request is sent before this moment (monotonic): a wait the
        # provider asked for holds every thread, since its limit is the key's.
        self.not_before = 0.0
        self.counts: Counter[str] = Counter()
        self.served: Counter[tuple[str, str]] = Counter()

    def _halt(self, why: str) -> None:
        self.halted = self.halted or why
        self.stop.set()

    def _pause(self, seconds: float) -> None:
        """The provider named a wait before the next request: grant it, up to
        the longest the config allows."""
        granted = min(seconds, self.a.max_wait_s)
        now = time.monotonic()
        if now >= self.not_before:
            log.info(
                "audit: asked to wait %.0f s before the next request; waiting %.0f s",
                seconds,
                granted,
            )
        self.not_before = max(self.not_before, now + granted)

    def _failed(self, e: Exception) -> None:
        """One more request failed with none answered since. Past the limit the
        provider, the connection or the account is down, and every further try
        would only hold its reservation and use up a request."""
        self.streak += 1
        if self.streak >= self.a.stop_after_failures:
            self._halt(f"{self.streak} requests in a row failed, the last with: {e}")

    def _reserve(self, fid: str, attempt: int, usd: float, digest: str) -> str:
        """Enter the next request in the ledger, once no wait the provider
        asked for is left. The wait is read under the lock the reservation is
        made under, so one that another thread's reply made longer meanwhile
        is not missed."""
        a = self.a
        while True:
            with self.lock:
                if self.stop.is_set():
                    raise CeilingReached("stopped")
                wait = self.not_before - time.monotonic()
                if wait <= 0:
                    for ceiling, over in (
                        ("max_calls", self.ledger.requests + 1 > a.max_calls),
                        ("max_cost_usd", self.ledger.spent + usd > a.max_cost_usd),
                    ):
                        if over:
                            self.ceiling = self.ceiling or ceiling
                            self.stop.set()
                            raise CeilingReached(ceiling)
                    self.counts["requests"] += 1
                    return self.ledger.reserve(fid, attempt, usd, digest)
            # A halt cuts the wait short.
            self.stop.wait(wait)

    def _send(
        self, fid: str, request: prompt.Messages, attempt: int, digest: str
    ) -> dict[str, Any]:
        a = self.a
        for tries in range(a.transport_retries + 1):
            usd = bound(request, a)
            rid = self._reserve(fid, attempt, usd, digest)
            try:
                c = self.provider.complete(request, fid, attempt)
            except TransportError as e:
                # May have been charged: it stays at its reservation.
                with self.lock:
                    self.ledger.settle(rid, usd, f"transport: {e}")
                    self.counts["transport_failures"] += 1
                    self._failed(e)
                    if e.retry_after:
                        self._pause(e.retry_after)
                if tries == a.transport_retries:
                    raise
                # Cut short by a halt, which the next turn of the loop sees.
                self.stop.wait(a.backoff_s * 2**tries)
                continue
            except ProviderError as e:
                with self.lock:
                    self.ledger.settle(rid, 0.0, f"refused: {e}")
                    if isinstance(e, AccountError):
                        # Every further request would be refused the same way,
                        # each one a request against max_calls.
                        self._halt(str(e))
                    else:
                        self._failed(e)
                raise
            answer = {
                "text": c.text,
                "prompt_tokens": c.prompt_tokens,
                "completion_tokens": c.completion_tokens,
                "cost_usd": cost(c, a),
                "latency_s": round(c.latency_s, 3),
                "finish_reason": c.finish_reason,
                "served_model": c.served_model,
                "served_provider": c.served_provider,
                "fingerprint": c.fingerprint,
                "reported_cost_usd": c.reported_cost_usd,
                "cached_tokens": c.cached_tokens,
                "generation_id": c.generation_id,
                "refusal": c.refusal,
            }
            with self.lock:
                self.ledger.settle(rid, answer["cost_usd"], "ok", answer)
                self.served[(c.served_model, c.served_provider)] += 1
                self.counts["refusals"] += bool(c.refusal)
                self.streak = 0
            return answer
        raise AssertionError("unreachable")

    def _answer(
        self, fid: str, request: prompt.Messages, attempt: int, digest: str
    ) -> dict[str, Any]:
        """This attempt's answer: from the ledger if an earlier, stopped run
        already has it, otherwise from the provider."""
        with self.lock:
            kept = self.ledger.answers.get((fid, digest), {}).get(attempt)
        if kept is not None:
            self.counts["answers_resumed"] += 1
            return kept
        return self._send(fid, request, attempt, digest)

    def _attempt(self, n: int, answer: dict[str, Any], fid: str, digest: str) -> dict[str, Any]:
        with self.lock:
            failures = self.ledger.failures[(fid, digest, n)]
        return {
            "attempt": n,
            "raw_response": answer["text"],
            **{k: v for k, v in answer.items() if k != "text"},
            "transport_failures": failures,
            "timestamp": now(),
        }

    def audit(self, r: Record, request: prompt.Messages) -> str:
        if self.stop.is_set():
            raise CeilingReached("stopped")
        digest = prompt.digest(request, self.settings)
        answer = self._answer(r.fid, request, 1, digest)
        attempts = [self._attempt(1, answer, r.fid, digest)]
        verdict = prompt.parse(answer["text"])
        if verdict is None:
            again = prompt.repair(request, answer["text"], self.a.prompt_version)
            answer = self._answer(r.fid, again, 2, digest)
            attempts.append(self._attempt(2, answer, r.fid, digest))
            verdict = prompt.parse(answer["text"]) or prompt.UNPARSEABLE
        reported = [x.get("reported_cost_usd") for x in attempts]
        record = {
            "fid": r.fid,
            "prompt_version": self.a.prompt_version,
            "prompt_sha": prompt.protocol(self.a.prompt_version),
            "clean_version": clean.VERSION,
            "request_digest": digest,
            "settings": self.settings,
            "model": self.a.model,
            "verdict": verdict,
            "raw_response": answer["text"],
            "prompt_tokens": sum(x["prompt_tokens"] for x in attempts),
            "completion_tokens": sum(x["completion_tokens"] for x in attempts),
            "cost_usd": sum(x["cost_usd"] for x in attempts),
            # The provider's own figure, where every attempt came with one.
            "reported_cost_usd": sum(reported) if None not in reported else None,
            "latency_s": round(sum(x["latency_s"] for x in attempts), 3),
            "timestamp": now(),
            "attempt": len(attempts),
            "attempts": attempts,
        }
        with self.lock:
            self.cache.put(record)
            self.counts[verdict] += 1
            self.counts["repaired"] += len(attempts) - 1
        return verdict


def _execute(p: _Pass, todo: list, concurrency: int) -> tuple[Counter[str], str | None]:
    """Audit `todo` with `concurrency` requests in flight. An error stops its
    function; a ceiling, an account refusal or a run of failures stops the
    sending; an interrupt or an unplanned failure stops everything queued."""
    errors: Counter[str] = Counter()

    def audit(r: Record, q: prompt.Messages) -> str:
        try:
            return p.audit(r, q)
        except (CeilingReached, TransportError, ProviderError):
            raise
        except BaseException:
            # Unplanned, and it may come with every answer: this thread sends
            # nothing more, and no other thread starts another request.
            p.stop.set()
            raise

    with ThreadPoolExecutor(concurrency) as pool:
        futures = {pool.submit(audit, r, q): r for r, q in todo}
        try:
            for f in as_completed(futures):
                try:
                    f.result()
                except CeilingReached:
                    errors[
                        "not sent after the pass halted" if p.halted else "stopped by a ceiling"
                    ] += 1
                except (TransportError, ProviderError) as e:
                    errors[type(e).__name__] += 1
                    log.warning("audit %s: %s", futures[f].fid, e)
        except BaseException:
            # An interrupt, or a failure nobody planned for: leaving this block
            # would otherwise wait while every queued function is still sent.
            p.stop.set()
            pool.shutdown(cancel_futures=True)
            raise
    return errors, p.ceiling


def run(
    cfg: Config,
    records: list[Record],
    provider: Provider,
    yes: bool,
    confirm: Callable[[str], str] = input,
    sample: int | None = None,
) -> dict[str, Any]:
    """Audit every function of the audited splits that is not cached yet, or,
    with `sample`, that many of them drawn at random: a pilot, whose answers
    are the full run's own and are never asked for again."""
    a = cfg.auditor
    ns = namespace(a.provider, a.model, a.prompt_version)
    with exclusive(ns / LOCK, "audit run"):
        todo, done, n = _pending(cfg, records)
        cached = len(done)
        if sample is not None:
            # Seeded and label-blind: the pilot measures cost, it chooses nothing.
            todo = random.Random(cfg.seed).sample(todo, min(sample, len(todo)))
            log.info("audit: a pilot of %d functions drawn at random", len(todo))
        est = _estimate(cfg, todo, done, n)
        log.info(
            "audit: %d functions, %d cached, %d to audit; estimated $%.4f (at most $%.4f for "
            "first attempts); spent before $%.4f in %d requests; ceilings $%.2f, %d requests",
            n,
            cached,
            len(todo),
            est["est_cost_usd"],
            est["bound_first_attempts_usd"],
            est["spent_before_usd"],
            est["requests_before"],
            a.max_cost_usd,
            a.max_calls,
        )
        summary: dict[str, Any] = {
            "functions": n,
            "cached_before": cached,
            "sample": sample,
            "estimate": est,
        }
        if todo and not yes:
            answer = confirm(f"audit {len(todo)} functions with {a.provider}/{a.model}? [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                log.info("audit: not confirmed; nothing sent")
                return {**summary, "confirmed": False, "requests": 0}
        ledger = Ledger(ns)
        spent0 = ledger.spent
        p = _Pass(cfg, provider, Cache(ns), ledger)
        errors, ceiling = _execute(p, todo, a.concurrency)
        c = p.counts
        summary |= {
            "confirmed": True,
            "audited": c[prompt.VULNERABLE] + c[prompt.SAFE] + c[prompt.UNPARSEABLE],
            "verdicts": {v: c[v] for v in (prompt.VULNERABLE, prompt.SAFE, prompt.UNPARSEABLE)},
            "repaired": c["repaired"],
            # Answers in which the model declined, its words kept apart.
            "refusals": c["refusals"],
            "requests": c["requests"],
            "transport_failures": c["transport_failures"],
            "errors": dict(errors),
            "ceiling": ceiling,
            "halted": p.halted,
            "cache_hit_rate": cached / n if n else 1.0,
            "spent_usd": ledger.spent - spent0,
            "spent_total_usd": ledger.spent,
            "requests_total": ledger.requests,
            "unsettled_total": ledger.unsettled,
            "answers_resumed": c["answers_resumed"],
            "served": {f"{m} via {pr}": k for (m, pr), k in p.served.items()},
            # For M7: charges confirmed by the provider's token counts, apart
            # from requests whose outcome is unknown, at their reservation.
            "ledger": ledger.summary(),
        }
        summary["left"] = len(todo) - summary["audited"]
        log.info(
            "audit: %d audited (%s), %d repaired, %d requests, %d transport failures, errors %s, "
            "ceiling %s; cache hits %d of %d; spent $%.4f, $%.4f in all; the provider reports "
            "$%.4f for %d of %d answers",
            summary["audited"],
            ", ".join(f"{k} {v}" for k, v in summary["verdicts"].items()),
            summary["repaired"],
            summary["requests"],
            summary["transport_failures"],
            summary["errors"] or "none",
            ceiling or "not reached",
            cached,
            n,
            summary["spent_usd"],
            summary["spent_total_usd"],
            summary["ledger"]["reported_usd"],
            summary["ledger"]["reported_answers"],
            summary["ledger"]["answered"],
        )
        return summary


def dev_sample(records: list[Record], per_cell: int, seed: int) -> list[Record]:
    """`per_cell` train functions drawn at random from every (dataset, label)
    cell. Train only: a prompt is never chosen on val or test."""
    cells: dict[tuple[str, int], list[Record]] = {}
    for r in records:
        if r.split == "train":
            cells.setdefault((r.dataset, r.label), []).append(r)
    rng = random.Random(seed)
    out = []
    for key in sorted(cells):
        pool = sorted(cells[key], key=lambda r: r.fid)
        out += rng.sample(pool, min(per_cell, len(pool)))
    return out


def develop(
    cfg: Config,
    records: list[Record],
    provider: Provider,
    version: str,
    yes: bool,
    confirm: Callable[[str], str] = input,
    final: bool = False,
) -> dict[str, Any]:
    """Judge prompt `version` on a balanced train sample, in a cache of its own
    that no evaluation reads, and report how it would call val and test.

    With `final`, the one confirmation of a frozen setup: as many fresh train
    functions, none of them in the development sample, in a tree of their own.
    Its sample is written down on the first run and never redrawn.
    """
    prompt.get(version)
    d = cfg.auditor.dev
    a = cfg.auditor.model_copy(
        update={"prompt_version": version, "max_cost_usd": d.max_cost_usd, "max_calls": d.max_calls}
    )
    development = dev_sample(records, d.per_cell, cfg.seed)
    if final:
        used = {r.fid for r in development}
        sample = dev_sample([r for r in records if r.fid not in used], d.per_cell, cfg.seed)
        if used & {r.fid for r in sample}:
            raise AssertionError("the confirmation sample overlaps the development sample")
    else:
        sample = development
    tree = "confirm" if final else "dev"
    ns = namespace(a.provider, a.model, version, tree=tree)
    st = settings(a)
    requests = {r.fid: render(r, version) for r in sample}
    with exclusive(ns / LOCK, "prompt development"):
        drawn = {
            "tree": tree,
            "seed": cfg.seed,
            "per_cell": d.per_cell,
            "fids": sorted(r.fid for r in sample),
        }
        written = ns / "sample.json"
        if written.exists():
            if json.loads(written.read_text()) != drawn:
                raise ValueError(f"{written} holds another sample; it is never redrawn")
        else:
            ns.mkdir(parents=True, exist_ok=True)
            written.write_text(json.dumps(drawn, indent=1), encoding="utf-8")
        cache, ledger = Cache(ns), Ledger(ns)
        todo, mixed = [], []
        for r in sample:
            digest = prompt.digest(requests[r.fid], st)
            if cache.get(r.fid, digest) is not None:
                continue
            if _begun_elsewhere(ledger, r.fid, digest):
                mixed.append(r.fid)
            todo.append((r, requests[r.fid]))
        _refuse(mixed)
        log.info(
            "develop %s: %d train functions, %d per dataset and label; %d to audit, at most "
            "$%.4f for first attempts; ceiling $%.2f",
            version,
            len(sample),
            d.per_cell,
            len(todo),
            sum(bound(q, a) for _, q in todo),
            d.max_cost_usd,
        )
        if todo and not yes:
            answer = confirm(f"audit {len(todo)} train functions with prompt {version}? [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                log.info("develop: not confirmed; nothing sent")
                return {"confirmed": False}
        p = _Pass(cfg.model_copy(update={"auditor": a}), provider, cache, ledger)
        errors, ceiling = _execute(p, todo, a.concurrency)
        verdict = {}
        for r in sample:
            rec = cache.get(r.fid, prompt.digest(requests[r.fid], st))
            if rec is not None:
                verdict[r.fid] = rec

    train = [r for r in records if r.split == "train"]
    target = [r for r in records if r.split in a.audit_splits]
    groups = {}
    for ds in sorted({r.dataset for r in sample}):
        rs = [r for r in sample if r.dataset == ds and r.fid in verdict]
        rates = detection_rates(
            [bool(r.label) for r in rs],
            [verdict[r.fid]["verdict"] == prompt.VULNERABLE for r in rs],
        )
        mine = [r.label for r in train if r.dataset == ds]
        prevalence = sum(mine) / len(mine)
        paid = {y: [verdict[r.fid]["cost_usd"] for r in rs if bool(r.label) == y] for y in (1, 0)}
        groups[ds] = {
            **rates,
            "train_prevalence": prevalence,
            **at_prevalence(rates["tpr"], rates["fpr"], prevalence),
            "share_of_val_test": ratio(sum(r.dataset == ds for r in target), len(target)),
            "val_test_functions": sum(r.dataset == ds for r in target),
            "mean_cost_vulnerable": statistics.mean(paid[1]) if paid[1] else None,
            "mean_cost_safe": statistics.mean(paid[0]) if paid[0] else None,
        }
    rates_known = all(
        g["flag_rate"] is not None and g["share_of_val_test"] is not None for g in groups.values()
    )
    costs_known = bool(groups) and all(
        g["mean_cost_vulnerable"] is not None and g["mean_cost_safe"] is not None
        for g in groups.values()
    )
    done = list(verdict.values())
    report = {
        "prompt_version": version,
        "provider": a.provider,
        "model": a.model,
        "sample": len(sample),
        "audited": len(done),
        "groups": groups,
        # What to expect on val and test, from their dataset mix and train's
        # prevalence and rates; no val or test label is read.
        "expected_val_test": expected_mix(
            [
                (g["share_of_val_test"], g["train_prevalence"], g["tpr"], g["fpr"])
                for g in groups.values()
            ]
        )
        if rates_known
        else None,
        # Each dataset's measured cost per vulnerable and per safe function, at
        # train's prevalence, over the val and test functions: the full audit.
        "expected_full_audit_usd": expected_cost(
            [
                (
                    g["val_test_functions"],
                    g["train_prevalence"],
                    g["mean_cost_vulnerable"],
                    g["mean_cost_safe"],
                )
                for g in groups.values()
            ]
        )
        if costs_known
        else None,
        "unparseable": sum(rec["verdict"] == prompt.UNPARSEABLE for rec in done),
        "repaired": sum(rec["attempt"] > 1 for rec in done),
        "refusals": sum(bool(x.get("refusal")) for rec in done for x in rec["attempts"]),
        "mean_prompt_tokens": statistics.mean(rec["prompt_tokens"] for rec in done)
        if done
        else None,
        "mean_completion_tokens": statistics.mean(rec["completion_tokens"] for rec in done)
        if done
        else None,
        "errors": dict(errors),
        "ceiling": ceiling,
        "halted": p.halted,
        "ledger": ledger.summary(),
        "tree": tree,
        "served": dict(
            Counter(
                f"{x.get('served_model') or '?'} via {x.get('served_provider') or '?'}"
                for rec in done
                for x in rec["attempts"]
            )
        ),
    }
    (ns / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
