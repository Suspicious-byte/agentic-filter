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
from agentic_filter.auditor.client import Completion, Provider, ProviderError, TransportError
from agentic_filter.config import AuditorConfig, Config
from agentic_filter.data.records import Record
from agentic_filter.graphs.joern_export import exclusive

log = logging.getLogger(__name__)


class CeilingReached(Exception):
    pass


def settings(a: AuditorConfig) -> dict[str, Any]:
    """Everything that decides what a request is and where it goes."""
    return {
        "provider": a.provider,
        "base_url": a.base_url,
        "model": a.model,
        "temperature": a.temperature,
        "max_output_tokens": a.max_output_tokens,
        "prompt_version": prompt.VERSION,
        "protocol": prompt.protocol(),
        "clean_version": clean.VERSION,
    }


def render(r: Record) -> prompt.Messages:
    return prompt.messages(clean.clean(r.source, r.dataset))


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


def _pending(cfg: Config, records: list[Record]) -> tuple[list, int, int]:
    a = cfg.auditor
    if a.prompt_version != prompt.VERSION:
        raise ValueError(f"config prompt_version {a.prompt_version}, prompt.py {prompt.VERSION}")
    ns = namespace(a.provider, a.model, a.prompt_version)
    cache, ledger, st = Cache(ns), Ledger(ns), settings(a)
    todo, cached, n, mixed = [], 0, 0, []
    for r in records:
        if r.split not in a.audit_splits:
            continue
        n += 1
        req = render(r)
        digest = prompt.digest(req, st)
        if cache.get(r.fid, digest) is not None:
            cached += 1
            continue
        # A function begun under another request, and not finished, would
        # otherwise be finished under this one: refused before anything is sent.
        if ledger.digests.get(r.fid, {digest}) != {digest}:
            mixed.append(r.fid)
        todo.append((r, req))
    if mixed:
        raise IncompatibleCache(
            f"{len(mixed)} unfinished functions were sent under another request "
            f"(first {mixed[0]}); a changed prompt, cleaner or setting needs a new prompt_version"
        )
    return todo, cached, n


def estimate(cfg: Config, records: list[Record]) -> dict[str, Any]:
    """Tokens and cost of what is not cached yet, from a sample. Sends nothing."""
    return _estimate(cfg, *_pending(cfg, records))


def _estimate(cfg: Config, todo: list, cached: int, n: int) -> dict[str, Any]:
    a = cfg.auditor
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
    }


class _Pass:
    def __init__(self, cfg: Config, provider: Provider, cache: Cache, ledger: Ledger):
        self.a, self.provider, self.cache, self.ledger = cfg.auditor, provider, cache, ledger
        self.settings = settings(cfg.auditor)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.counts: Counter[str] = Counter()

    def _send(
        self, fid: str, request: prompt.Messages, attempt: int, digest: str
    ) -> dict[str, Any]:
        a = self.a
        for tries in range(a.transport_retries + 1):
            usd = bound(request, a)
            with self.lock:
                if self.stop.is_set():
                    raise CeilingReached("stopped")
                if self.ledger.requests + 1 > a.max_calls:
                    self.stop.set()
                    raise CeilingReached("max_calls")
                if self.ledger.spent + usd > a.max_cost_usd:
                    self.stop.set()
                    raise CeilingReached("max_cost_usd")
                rid = self.ledger.reserve(fid, attempt, usd, digest)
                self.counts["requests"] += 1
            try:
                c = self.provider.complete(request, fid, attempt)
            except TransportError as e:
                # May have been charged: it stays at its reservation.
                with self.lock:
                    self.ledger.settle(rid, usd, f"transport: {e}")
                    self.counts["transport_failures"] += 1
                if tries == a.transport_retries:
                    raise
                time.sleep(a.backoff_s * 2**tries)
                continue
            except ProviderError as e:
                with self.lock:
                    self.ledger.settle(rid, 0.0, f"refused: {e}")
                raise
            answer = {
                "text": c.text,
                "prompt_tokens": c.prompt_tokens,
                "completion_tokens": c.completion_tokens,
                "cost_usd": cost(c, a),
                "latency_s": round(c.latency_s, 3),
                "finish_reason": c.finish_reason,
            }
            with self.lock:
                self.ledger.settle(rid, answer["cost_usd"], "ok", answer)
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
            answer = self._answer(r.fid, prompt.repair(request, answer["text"]), 2, digest)
            attempts.append(self._attempt(2, answer, r.fid, digest))
            verdict = prompt.parse(answer["text"]) or prompt.UNPARSEABLE
        record = {
            "fid": r.fid,
            "prompt_version": prompt.VERSION,
            "prompt_sha": prompt.protocol(),
            "clean_version": clean.VERSION,
            "request_digest": digest,
            "settings": self.settings,
            "model": self.a.model,
            "verdict": verdict,
            "raw_response": answer["text"],
            "prompt_tokens": sum(x["prompt_tokens"] for x in attempts),
            "completion_tokens": sum(x["completion_tokens"] for x in attempts),
            "cost_usd": sum(x["cost_usd"] for x in attempts),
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


def run(
    cfg: Config,
    records: list[Record],
    provider: Provider,
    yes: bool,
    confirm: Callable[[str], str] = input,
) -> dict[str, Any]:
    """Audit every function of the audited splits that is not cached yet."""
    a = cfg.auditor
    ns = namespace(a.provider, a.model, a.prompt_version)
    with exclusive(ns / LOCK, "audit run"):
        todo, cached, n = _pending(cfg, records)
        est = _estimate(cfg, todo, cached, n)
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
        summary: dict[str, Any] = {"functions": n, "cached_before": cached, "estimate": est}
        if todo and not yes:
            answer = confirm(f"audit {len(todo)} functions with {a.provider}/{a.model}? [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                log.info("audit: not confirmed; nothing sent")
                return {**summary, "confirmed": False, "requests": 0}
        ledger = Ledger(ns)
        spent0 = ledger.spent
        p = _Pass(cfg, provider, Cache(ns), ledger)
        errors: Counter[str] = Counter()
        ceiling = None
        with ThreadPoolExecutor(a.concurrency) as pool:
            futures = {pool.submit(p.audit, r, q): r for r, q in todo}
            try:
                for f in as_completed(futures):
                    try:
                        f.result()
                    except CeilingReached as e:
                        ceiling = ceiling or str(e)
                        errors["stopped by a ceiling"] += 1
                    except (TransportError, ProviderError) as e:
                        errors[type(e).__name__] += 1
                        log.warning("audit %s: %s", futures[f].fid, e)
            except KeyboardInterrupt:
                p.stop.set()
                pool.shutdown(cancel_futures=True)
                raise
        c = p.counts
        summary |= {
            "confirmed": True,
            "audited": c[prompt.VULNERABLE] + c[prompt.SAFE] + c[prompt.UNPARSEABLE],
            "verdicts": {v: c[v] for v in (prompt.VULNERABLE, prompt.SAFE, prompt.UNPARSEABLE)},
            "repaired": c["repaired"],
            "requests": c["requests"],
            "transport_failures": c["transport_failures"],
            "errors": dict(errors),
            "ceiling": ceiling,
            "cache_hit_rate": cached / n if n else 1.0,
            "spent_usd": ledger.spent - spent0,
            "spent_total_usd": ledger.spent,
            "requests_total": ledger.requests,
            "unsettled_total": ledger.unsettled,
            "answers_resumed": c["answers_resumed"],
            # For M7: charges confirmed by the provider's token counts, apart
            # from requests whose outcome is unknown, at their reservation.
            "ledger": ledger.summary(),
        }
        log.info(
            "audit: %d audited (%s), %d repaired, %d requests, %d transport failures, errors %s, "
            "ceiling %s; cache hits %d of %d; spent $%.4f, $%.4f in all",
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
        )
        return summary
