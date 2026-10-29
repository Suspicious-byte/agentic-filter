"""Providers the auditor sends requests to (BUILD_SPEC §8.4).

Nothing here decides whether a request is sent; run_audit.py does, and is the
only caller. A provider sends one request and reports what came back.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import openai

from agentic_filter.auditor.prompt import SAFE, VULNERABLE, Messages
from agentic_filter.config import AuditorConfig


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    latency_s: float
    # What actually answered: a model alias names no snapshot, a router may
    # pick a provider, and OpenAI's fingerprint changes with its backend.
    served_model: str = ""
    served_provider: str = ""
    fingerprint: str = ""
    # What the provider says it charged, how many prompt tokens it read from
    # its cache (billed below list price), and the id its own records keep the
    # request under. The ledger still counts tokens at the configured prices.
    reported_cost_usd: float | None = None
    cached_tokens: int | None = None
    generation_id: str = ""
    # The model's own words when it declines: they come apart from the answer,
    # which is then empty.
    refusal: str = ""


class TransportError(Exception):
    """Worth sending again: a 408, a 429, a 5xx, a timeout, a dropped
    connection, or credit held for requests in flight. The provider may have
    charged for it. `retry_after` is the wait it asked for, in seconds."""

    def __init__(self, what: str, retry_after: float | None = None):
        super().__init__(what)
        self.retry_after = retry_after


class ProviderError(Exception):
    """Not worth sending again: the request itself was refused."""


class AccountError(ProviderError):
    """Refused for the account, not for the request: no credit left, or a key
    the provider does not accept. Every further request would be refused too."""


# OpenRouter and OpenAI alike: 401 for a key they do not accept, 402 for an
# account or key out of credit.
ACCOUNT = (401, 402)
# Worth sending again besides every 5xx, as the SDK's own retries hold: the
# request timed out on the way, met a lock, or came too soon.
RESEND = (408, 409, 429)
# OpenRouter's 402 for credit it is holding for requests still in flight: over
# once they finish, unlike credit run out.
IN_FLIGHT = "openrouter_in_flight_budget"


class Provider(Protocol):
    def complete(self, request: Messages, fid: str, attempt: int) -> Completion:
        """`fid` is for the mock alone; a real provider never sends it."""
        ...


def _unit(fid: str, purpose: str) -> float:
    h = hashlib.sha256(f"{fid}:{purpose}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


class MockProvider:
    """Deterministic pseudo-random verdicts seeded by fid, for smoke runs and
    tests; free. It never reads the source, so its verdicts carry no signal."""

    def __init__(self, p_vulnerable: float, p_malformed: float, p_unparseable: float):
        self.p_vulnerable, self.p_malformed, self.p_unparseable = (
            p_vulnerable,
            p_malformed,
            p_unparseable,
        )
        self._calls = itertools.count()
        self.calls = 0

    def complete(self, request: Messages, fid: str, attempt: int) -> Completion:
        self.calls = next(self._calls) + 1
        verdict = VULNERABLE if _unit(fid, "verdict") < self.p_vulnerable else SAFE
        unparseable = _unit(fid, "unparseable") < self.p_unparseable
        malformed = unparseable or (attempt == 1 and _unit(fid, "malformed") < self.p_malformed)
        reasoning = "1. Buffers and allocations: listed.\n2. Sizes traced.\n3. Bounds checked.\n"
        text = reasoning + (
            f"Verdict: probably {verdict.lower()}" if malformed else f"VERDICT: {verdict}"
        )
        chars = sum(len(m["content"]) for m in request)
        return Completion(text, chars // 4, len(text) // 4, "stop", 0.0, "mock", "mock")


def _brief(what: object) -> str:
    return " ".join(str(what).split())[:200]


def _field(obj: Any, name: str) -> Any:
    """A field the SDK's types do not declare (it keeps those apart), or one
    of a plain dict."""
    if isinstance(obj, dict):
        return obj.get(name)
    return (getattr(obj, "model_extra", None) or {}).get(name, getattr(obj, name, None))


def _retry_after(e: openai.APIStatusError) -> float | None:
    """The wait a reply asks for, from the standard header, in seconds."""
    asked = e.response.headers.get("retry-after", "")
    return float(asked) if asked.replace(".", "", 1).isdigit() and float(asked) > 0 else None


def _refused(e: openai.APIStatusError) -> Exception:
    """A reply with an error status, as the failure it is. The provider's own
    words go to the ledger: a 403 may be a moderation flag, a guardrail or a
    key without permission, and its metadata says which."""
    body = e.body if isinstance(e.body, dict) else {}
    meta = body.get("metadata") or {}
    what = f"{type(e).__name__} {e.status_code}: {_brief(body.get('message') or e.message)}"
    if meta:
        what += f" {_brief(meta)}"
    wait = _retry_after(e)
    if e.status_code >= 500 or e.status_code in RESEND:
        return TransportError(what, wait)
    if e.status_code == 402 and (wait or meta.get("limit_source") == IN_FLIGHT):
        return TransportError(what, wait)
    return (AccountError if e.status_code in ACCOUNT else ProviderError)(what)


def _fault(r: Any) -> str:
    """Why a 200 reply is not an answer, or "". OpenRouter reports a failure
    after the provider's headers inside the body: an `error` object, with or
    without choices, or a choice that ended in `error` and may hold part of an
    answer. None of them is an answer, and any may have been charged."""
    error, choices = _field(r, "error"), _field(r, "choices")
    if error or not choices:
        return f"no answer in the reply: {_brief(error or 'no choices')}"
    error = _field(choices[0], "error")
    if error or choices[0].finish_reason == "error":
        return f"the answer ended in an error: {_brief(error or 'finish_reason error')}"
    # Both are optional in OpenRouter's reply: without the message there is no
    # answer, without the token counts no cost to settle it at.
    if _field(choices[0], "message") is None:
        return "no answer in the reply: no message"
    if _field(r, "usage") is None:
        return "no token counts in the reply"
    return ""


class OpenAICompatible:
    """Any OpenAI-compatible chat endpoint. The SDK's own retries are off:
    every re-send goes through run_audit's ledger and ceilings."""

    def __init__(self, cfg: AuditorConfig, create: Callable[..., Any] | None = None):
        self.cfg = cfg
        if create is None:
            key = os.environ.get(cfg.api_key_env)
            if not key:
                raise RuntimeError(f"{cfg.api_key_env} is not set")
            client = openai.OpenAI(
                base_url=cfg.base_url, api_key=key, timeout=cfg.timeout_s, max_retries=0
            )
            create = client.chat.completions.create
        self._create = create

    def complete(self, request: Messages, fid: str, attempt: int) -> Completion:
        t0 = time.monotonic()
        try:
            extra: dict[str, Any] = {}
            if self.cfg.provider_route:
                extra["provider"] = {"order": self.cfg.provider_route, "allow_fallbacks": False}
            if self.cfg.reasoning_effort:
                extra["reasoning"] = {"effort": self.cfg.reasoning_effort}
            t = self.cfg.temperature
            temperature = {} if t is None else {"temperature": t}
            r = self._create(
                model=self.cfg.model,
                messages=request,
                max_tokens=self.cfg.max_output_tokens,
                **temperature,
                **({"extra_body": extra} if extra else {}),
            )
        except (openai.APITimeoutError, openai.APIConnectionError) as e:
            raise TransportError(type(e).__name__) from e
        except openai.APIStatusError as e:
            raise _refused(e) from e
        except (openai.APIResponseValidationError, json.JSONDecodeError) as e:
            # A 200 whose body is not the JSON it claims to be: cut off on the
            # way, or a gateway's own page.
            raise TransportError(f"unreadable reply: {type(e).__name__}") from e
        fault = _fault(r)
        if fault:
            raise TransportError(fault)
        choice = r.choices[0]
        return Completion(
            choice.message.content or "",
            r.usage.prompt_tokens,
            r.usage.completion_tokens,
            choice.finish_reason or "",
            time.monotonic() - t0,
            getattr(r, "model", None) or "",
            _field(r, "provider") or "",
            getattr(r, "system_fingerprint", None) or "",
            _field(r.usage, "cost"),
            _field(_field(r.usage, "prompt_tokens_details"), "cached_tokens"),
            getattr(r, "id", None) or "",
            getattr(choice.message, "refusal", None) or "",
        )


def provider_for(cfg: AuditorConfig) -> Provider:
    if cfg.provider == "mock":
        m = cfg.mock
        return MockProvider(m.p_vulnerable, m.p_malformed, m.p_unparseable)
    return OpenAICompatible(cfg)
