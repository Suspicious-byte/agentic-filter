"""Providers the auditor sends requests to (BUILD_SPEC §8.4).

Nothing here decides whether a request is sent; run_audit.py does, and is the
only caller. A provider sends one request and reports what came back.
"""

from __future__ import annotations

import hashlib
import itertools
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


class TransportError(Exception):
    """Worth sending again: a 429, a 5xx, a timeout or a dropped connection.
    The provider may have charged for it."""


class ProviderError(Exception):
    """Not worth sending again: the request itself was refused."""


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
            extra = (
                {"provider": {"order": self.cfg.provider_route, "allow_fallbacks": False}}
                if self.cfg.provider_route
                else {}
            )
            r = self._create(
                model=self.cfg.model,
                messages=request,
                temperature=self.cfg.temperature,
                max_tokens=self.cfg.max_output_tokens,
                **({"extra_body": extra} if extra else {}),
            )
        except (openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError) as e:
            raise TransportError(type(e).__name__) from e
        except openai.APIStatusError as e:
            if e.status_code >= 500:
                raise TransportError(f"{type(e).__name__} {e.status_code}") from e
            # The provider's own words go to the ledger: a 403 may be a
            # moderation flag, a guardrail or a key without permission.
            raise ProviderError(f"{type(e).__name__} {e.status_code}: {_brief(e.message)}") from e
        # OpenRouter answers 200 with only an `error` object when the provider
        # fails after sending its headers: no answer, and possibly a charge.
        if not getattr(r, "choices", None):
            body = (getattr(r, "model_extra", None) or {}).get("error") or getattr(r, "error", "")
            raise TransportError(f"no choices in the reply: {_brief(body)}")
        choice = r.choices[0]
        extra = getattr(r, "model_extra", None) or {}
        return Completion(
            choice.message.content or "",
            r.usage.prompt_tokens,
            r.usage.completion_tokens,
            choice.finish_reason or "",
            time.monotonic() - t0,
            getattr(r, "model", None) or "",
            extra.get("provider") or getattr(r, "provider", None) or "",
            getattr(r, "system_fingerprint", None) or "",
        )


def provider_for(cfg: AuditorConfig) -> Provider:
    if cfg.provider == "mock":
        m = cfg.mock
        return MockProvider(m.p_vulnerable, m.p_malformed, m.p_unparseable)
    return OpenAICompatible(cfg)
