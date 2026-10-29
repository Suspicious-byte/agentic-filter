import json
import shutil
import subprocess
import threading
from dataclasses import replace
from types import SimpleNamespace

import openai

try:
    # openai 3 builds on httpx2; earlier releases on httpx.
    import httpx2 as httpx
except ImportError:
    import httpx
import pytest

from agentic_filter.auditor import cache as cache_mod
from agentic_filter.auditor import clean, prompt, run_audit
from agentic_filter.auditor.cache import LOCK, Cache, IncompatibleCache, Ledger, namespace
from agentic_filter.auditor.client import (
    AccountError,
    Completion,
    MockProvider,
    OpenAICompatible,
    ProviderError,
    TransportError,
)
from agentic_filter.config import ROOT, load_config
from agentic_filter.data.records import Record
from agentic_filter.graphs.joern_export import exclusive

VERSION = load_config(ROOT / "configs" / "default.yaml").auditor.prompt_version


# -- cleaning ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "want"),
    [
        ("x = 1; /* FLAW */ y = 2;", "x = 1;   y = 2;"),
        ("x = 1; // FIX: bounded\ny = 2;", "x = 1; \ny = 2;"),
        ("a/**/b", "a b"),
        ("x;\n/* two\nlines */\ny;", "x;\n\n\ny;"),
        # A trailing backslash splices the next line into the comment.
        ("x; // note \\\ngets(buf);\ny;", "x; \n\ny;"),
        ('s = "/* not a comment */"; // gone', 's = "/* not a comment */"; '),
        ("c = '/'; d = '*'; // gone", "c = '/'; d = '*'; "),
        ('r = R"(// kept )"; // gone', 'r = R"(// kept )"; '),
        ("int n = 1'000; // gone\n", "int n = 1'000; \n"),
        ("x; /* never closed", "x;  "),
    ],
)
def test_comments_go_and_everything_else_stays(src, want):
    assert clean.strip_comments(src) == want


def test_a_block_comment_in_a_directive_does_not_end_it():
    src = "#define N 1 /* a\nb */ + 2\nint x;\n"
    assert clean.strip_comments(src) == "#define N 1   + 2\nint x;\n"


def test_a_line_comment_in_a_directive_leaves_the_directive():
    assert clean.strip_comments("#define N 10 // size\nx;\n") == "#define N 10 \nx;\n"


def test_juliet_names_lose_their_label_consistently():
    src = (
        "void CWE121_Stack__char_01_bad() {\n"
        "  char dataBadBuffer[10]; char dataGoodBuffer[20];\n"
        "  data = dataBadBuffer; goodG2BSink(data); badSink(data);\n"
        '  printLine("bad things");\n}\n'
    )
    out, mapping = clean.rename_labels(src)
    assert mapping == {
        "CWE121_Stack__char_01_bad": "name_1",
        "dataBadBuffer": "dataBuffer",
        "dataGoodBuffer": "dataBuffer_1",
        "goodG2BSink": "sink",
        "badSink": "sink_1",
    }
    assert "data = dataBuffer; sink(data); sink_1(data);" in out
    assert '"bad things"' in out


def test_renaming_is_blind_to_the_label():
    """The vulnerable and the fixed variant rename alike: only their bodies differ."""
    bad = "void bad() { char dataBadBuffer[10]; char dataGoodBuffer[20]; d = dataBadBuffer; }"
    good = "void goodG2B() { char dataBadBuffer[10]; char dataGoodBuffer[20]; d = dataGoodBuffer; }"
    assert (
        clean.rename_labels(bad)[0]
        == "void name_1() { char dataBuffer[10]; char dataBuffer_1[20]; d = dataBuffer; }"
    )
    assert (
        clean.rename_labels(good)[0]
        == "void name_1() { char dataBuffer[10]; char dataBuffer_1[20]; d = dataBuffer_1; }"
    )


def test_renaming_avoids_existing_names_and_keywords():
    _, mapping = clean.rename_labels("int sink; badSink(sink); badStatic = 1; name_1 = 2; bad();")
    assert mapping["badSink"] == "sink_1"
    assert mapping["badStatic"] == "static_1"
    assert mapping["bad"] == "name_2"


def test_only_juliet_is_renamed():
    src = "int bad_frame = 0; // FIX\n"
    assert clean.clean(src, "primevul") == "int bad_frame = 0; \n"
    assert clean.clean(src, "juliet") == "int frame = 0; \n"


def test_residual_counts_leak_words_left_in_literals():
    assert clean.residual('printLine("Benign, fixed string");') == {"benign": 1, "fixed": 1}


# -- prompt -----------------------------------------------------------------


def record(i, split="test", dataset="juliet", source=None):
    src = source or f"void CWE121_x_{i:02d}_bad() {{ /* FLAW */ char dataBadBuffer[{i + 2}]; }}"
    return Record(source=src, label=i % 2, dataset=dataset, split=split, func_name="bad")


def test_the_request_carries_nothing_but_the_cleaned_source():
    r = record(3)
    blob = json.dumps(run_audit.render(r, VERSION))
    for leak in (r.fid, "CWE121", "FLAW", "Bad", "juliet", '"label"'):
        assert leak not in blob


@pytest.mark.parametrize(
    ("answer", "verdict"),
    [
        ("reasoning\nVERDICT: VULNERABLE", "VULNERABLE"),
        ("reasoning\nVERDICT: SAFE  \n\n", "SAFE"),
        ("reasoning, no verdict line", None),
        ("It is clearly VULNERABLE.\nVERDICT: SAFE", "SAFE"),
        ("VERDICT: SAFE\nbut on reflection it is not", None),
        ("verdict: safe", None),
        ("VERDICT: SAFE.", None),
        ("", None),
    ],
    ids=[
        "well-formed",
        "trailing-whitespace",
        "missing",
        "contradictory",
        "not-last",
        "case",
        "punct",
        "empty",
    ],
)
def test_verdict_parser(answer, verdict):
    assert prompt.parse(answer) == verdict


def test_the_digest_moves_with_request_and_settings():
    m = prompt.messages("int f(void);", VERSION)
    base = {"model": "a", "temperature": 0.0}
    assert prompt.digest(m, base) == prompt.digest(m, dict(base))
    assert prompt.digest(m, base) != prompt.digest(prompt.messages("int g(void);", VERSION), base)
    assert prompt.digest(m, base) != prompt.digest(m, {**base, "temperature": 0.5})


# -- running ----------------------------------------------------------------


@pytest.fixture
def cachedir(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_mod, "CACHE", tmp_path / "cache")
    return tmp_path / "cache"


def config(**auditor):
    cfg = load_config(ROOT / "configs" / "default.yaml")
    a = cfg.auditor.model_copy(update={"backoff_s": 0.0, "concurrency": 1, **auditor})
    return cfg.model_copy(update={"auditor": a})


PAID = {"provider": "openai_compatible", "base_url": "http://fake", "max_cost_usd": 10.0}
RECORDS = [record(i) for i in range(6)] + [record(9, split="train")]


class Scripted:
    """A provider whose answers, or failures, are given per call."""

    def __init__(self, *script, tokens=(100, 20)):
        self.script = list(script)
        self.tokens = tokens
        self.calls = 0
        self.lock = threading.Lock()

    def complete(self, request, fid, attempt):
        with self.lock:
            self.calls += 1
            step = self.script.pop(0) if self.script else "VERDICT: SAFE"
        if isinstance(step, BaseException):
            raise step
        return Completion(step, *self.tokens, "stop", 0.01)


def mock(**kw):
    return MockProvider(**{"p_vulnerable": 0.5, "p_malformed": 0.0, "p_unparseable": 0.0, **kw})


def run(cfg, provider, records=RECORDS, **kw):
    return run_audit.run(cfg, records, provider, yes=True, **kw)


def test_cache_roundtrip(cachedir):
    """The second pass makes no provider call."""
    first, second = mock(), mock()
    s1 = run(config(), first)
    s2 = run(config(), second)
    assert first.calls == s1["requests"] == 6
    assert second.calls == s2["requests"] == 0
    assert s2["cached_before"] == s2["functions"] == 6
    assert s2["cache_hit_rate"] == 1.0


def test_train_is_never_audited(cachedir):
    run(config(), mock())
    train_fid = RECORDS[-1].fid
    ns = namespace("mock", "gpt-4o-mini", VERSION)
    assert not (ns / f"{train_fid}.json").exists()


def test_prompt_version_invalidates_cache(cachedir, monkeypatch):
    run(config(), mock())
    monkeypatch.setitem(prompt.PROMPTS, "v9", prompt.PROMPTS[VERSION])
    again = mock()
    run(config(prompt_version="v9"), again)
    assert again.calls == 6


def test_a_changed_request_under_the_same_version_is_refused(cachedir, monkeypatch):
    run(config(), mock())
    p = prompt.PROMPTS[VERSION]
    monkeypatch.setitem(prompt.PROMPTS, VERSION, replace(p, user=p.user + "\nBe brief."))
    with pytest.raises(IncompatibleCache):
        run(config(), mock())


def test_a_config_prompt_version_other_than_the_code_is_refused(cachedir):
    with pytest.raises(ValueError, match="prompt_version"):
        run(config(prompt_version="v0"), mock())


def test_a_cached_verdict_is_never_replaced(tmp_path):
    c = Cache(tmp_path)
    c.put({"fid": "f", "request_digest": "d"})
    with pytest.raises(FileExistsError):
        c.put({"fid": "f", "request_digest": "d"})


def test_no_auditor_code_deletes_anything():
    for path in (ROOT / "src" / "agentic_filter" / "auditor").glob("*.py"):
        text = path.read_text()
        for call in ("unlink(", "rmtree(", "os.remove(", "rmdir(", ".remove("):
            assert call not in text, f"{path.name} calls {call}"


def test_one_repair_attempt_for_a_malformed_answer(cachedir):
    p = Scripted("no verdict here", "VERDICT: VULNERABLE")
    s = run(config(**PAID), p, records=RECORDS[:1])
    rec = json.loads(
        (
            namespace("openai_compatible", "gpt-4o-mini", VERSION) / f"{RECORDS[0].fid}.json"
        ).read_text()
    )
    assert (rec["verdict"], rec["attempt"], len(rec["attempts"])) == ("VULNERABLE", 2, 2)
    assert rec["attempts"][0]["raw_response"] == "no verdict here"
    assert rec["cost_usd"] == pytest.approx(2 * (100 * 0.15 + 20 * 0.60) / 1e6)
    assert s["requests"] == 2 and s["repaired"] == 1


def test_two_malformed_answers_are_cached_as_unparseable(cachedir):
    s = run(config(**PAID), Scripted("nothing", "still nothing"), records=RECORDS[:1])
    assert s["verdicts"]["unparseable"] == 1
    assert s["requests"] == 2


def test_a_transport_failure_is_sent_again_and_counted(cachedir):
    p = Scripted(TransportError("429"), "VERDICT: SAFE")
    s = run(config(**PAID), p, records=RECORDS[:1])
    rec = json.loads(
        (
            namespace("openai_compatible", "gpt-4o-mini", VERSION) / f"{RECORDS[0].fid}.json"
        ).read_text()
    )
    assert rec["attempts"][0]["transport_failures"] == 1
    assert s["requests"] == 2 and s["requests_total"] == 2
    # The failed request stays at its reservation: it may have been charged.
    assert s["spent_total_usd"] > rec["cost_usd"]


def test_a_network_failure_is_an_error_never_a_verdict(cachedir):
    p = Scripted(*[TransportError("timeout")] * 4)
    s = run(config(**PAID), p, records=RECORDS[:1])
    assert s["errors"] == {"TransportError": 1}
    assert s["audited"] == 0
    assert not (
        namespace("openai_compatible", "gpt-4o-mini", VERSION) / f"{RECORDS[0].fid}.json"
    ).exists()
    # Left uncached, it is audited on the next run.
    assert run(config(**PAID), Scripted("VERDICT: SAFE"), records=RECORDS[:1])["audited"] == 1


def test_a_refused_request_is_an_error_and_costs_nothing(cachedir):
    s = run(config(**PAID), Scripted(ProviderError("400")), records=RECORDS[:1])
    assert s["errors"] == {"ProviderError": 1}
    assert s["spent_total_usd"] == 0.0


def test_max_calls_stops_cleanly_and_the_rest_follows_on_the_next_run(cachedir):
    s = run(config(max_calls=4), mock())
    assert (s["audited"], s["requests"], s["ceiling"]) == (4, 4, "max_calls")
    s2 = run(config(max_calls=10), mock())
    assert (s2["cached_before"], s2["audited"], s2["requests_total"]) == (4, 2, 6)


def worst_case(cfg):
    """Tokens that make a request cost exactly its reservation."""
    request = run_audit.render(RECORDS[0], VERSION)
    return len(json.dumps(request).encode()), cfg.auditor.max_output_tokens


def test_max_cost_reserves_the_worst_case_before_sending(cachedir):
    base = config(**PAID)
    one = run_audit.bound(run_audit.render(RECORDS[0], VERSION), base.auditor)
    cfg = config(**{**PAID, "max_cost_usd": 2.5 * one})
    p = Scripted(*["VERDICT: SAFE"] * 6, tokens=worst_case(base))
    s = run(cfg, p)
    assert (s["audited"], p.calls, s["ceiling"]) == (2, 2, "max_cost_usd")
    assert s["spent_total_usd"] <= cfg.auditor.max_cost_usd


def test_a_request_is_not_sent_without_room_for_its_worst_case(cachedir):
    one = run_audit.bound(run_audit.render(RECORDS[0], VERSION), config(**PAID).auditor)
    p = Scripted("VERDICT: SAFE")
    s = run(config(**{**PAID, "max_cost_usd": 0.5 * one}), p, records=RECORDS[:1])
    assert (s["audited"], p.calls, s["ceiling"]) == (0, 0, "max_cost_usd")


def test_a_request_that_never_settled_counts_against_the_budget(cachedir):
    cfg = config(**PAID)
    one = run_audit.bound(run_audit.render(RECORDS[0], VERSION), cfg.auditor)
    ns = namespace("openai_compatible", "gpt-4o-mini", VERSION)
    Ledger(ns).reserve("crashed", 1, cfg.auditor.max_cost_usd - 0.5 * one, "d")
    p = Scripted("VERDICT: SAFE")
    s = run(cfg, p, records=RECORDS[:1])
    assert (s["audited"], p.calls, s["ceiling"]) == (0, 0, "max_cost_usd")
    assert s["unsettled_total"] == 1


def test_an_interrupted_run_resumes_without_repeating_a_verdict(cachedir):
    p = Scripted("VERDICT: SAFE", "VERDICT: SAFE", KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run(config(**PAID), p)
    ns = namespace("openai_compatible", "gpt-4o-mini", VERSION)
    # The worker may take one more function before the interrupt is handled.
    k = len(list(ns.glob("*.json")))
    assert k in (2, 3)
    again = Scripted(*["VERDICT: SAFE"] * 6)
    s = run(config(**PAID), again)
    assert (s["cached_before"], s["audited"], again.calls) == (k, 6 - k, 6 - k)
    # The interrupted request never settled and still counts.
    assert s["unsettled_total"] == 1 and s["requests_total"] == 7


def test_a_second_simultaneous_run_is_refused(cachedir):
    ns = namespace("mock", "gpt-4o-mini", VERSION)
    with exclusive(ns / LOCK, "audit run"), pytest.raises(RuntimeError, match="another audit run"):
        run(config(), mock())


def test_without_confirmation_nothing_is_sent(cachedir):
    p = mock()
    s = run_audit.run(config(), RECORDS, p, yes=False, confirm=lambda q: "n")
    assert s["confirmed"] is False and p.calls == 0


def test_the_estimate_sends_nothing_and_needs_no_key(cachedir, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    est = run_audit.estimate(config(**PAID), RECORDS)
    assert est["to_audit"] == 6 and est["est_cost_usd"] > 0
    assert est["bound_first_attempts_usd"] > est["est_cost_usd"]


def test_mock_verdicts_are_the_same_on_every_run():
    a, b = mock(p_malformed=0.3), mock(p_malformed=0.3)
    req = prompt.messages("x", VERSION)
    for i in range(50):
        assert a.complete(req, f"f{i}", 1) == b.complete(req, f"f{i}", 1)


# -- the OpenAI-compatible client -------------------------------------------


def http_error(cls, status):
    req = httpx.Request("POST", "http://fake")
    return cls("boom", response=httpx.Response(status, request=req), body=None)


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (openai.APITimeoutError(request=httpx.Request("POST", "http://fake")), TransportError),
        (openai.APIConnectionError(request=httpx.Request("POST", "http://fake")), TransportError),
        (http_error(openai.RateLimitError, 429), TransportError),
        (http_error(openai.InternalServerError, 503), TransportError),
        (http_error(openai.APIStatusError, 408), TransportError),
        (http_error(openai.BadRequestError, 400), ProviderError),
        (http_error(openai.AuthenticationError, 401), ProviderError),
    ],
)
def test_client_errors_split_into_resend_and_refused(error, kind):
    def create(**kw):
        raise error

    with pytest.raises(kind):
        OpenAICompatible(config(**PAID).auditor, create=create).complete(
            prompt.messages("x", VERSION), "fid123", 1
        )


def test_a_refusal_keeps_the_providers_own_words():
    def create(**kw):
        raise http_error(openai.PermissionDeniedError, 403)

    with pytest.raises(ProviderError, match="PermissionDeniedError 403: boom"):
        OpenAICompatible(config(**PAID).auditor, create=create).complete(
            prompt.messages("x", VERSION), "fid123", 1
        )


def only_an_error():
    """What the SDK builds from OpenRouter's 200 with an error and no choices."""
    from openai.types.chat import ChatCompletion

    return ChatCompletion.construct(error={"code": 502, "message": "Provider returned error"})


def test_a_reply_holding_only_an_error_is_a_failure_to_send_again():
    with pytest.raises(TransportError, match="Provider returned error"):
        OpenAICompatible(config(**PAID).auditor, create=lambda **kw: only_an_error()).complete(
            prompt.messages("x", VERSION), "fid123", 1
        )


def test_a_reply_holding_only_an_error_is_sent_again_and_never_a_verdict(cachedir):
    good = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content="VERDICT: SAFE"), finish_reason="stop")
        ],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
    )
    replies = [only_an_error(), good]
    cfg = config(**PAID)
    provider = OpenAICompatible(cfg.auditor, create=lambda **kw: replies.pop(0))
    s = run(cfg, provider, records=RECORDS[:1])
    assert (s["requests"], s["transport_failures"], s["errors"]) == (2, 1, {})
    rec = cached_record(RECORDS[0].fid)
    assert rec["verdict"] == "SAFE" and rec["attempts"][0]["transport_failures"] == 1
    # Every try failing leaves the function without a verdict, an error.
    always = OpenAICompatible(cfg.auditor, create=lambda **kw: only_an_error())
    s = run(cfg, always, records=RECORDS[1:2])
    assert s["errors"] == {"TransportError": 1} and s["audited"] == 0


def answering(body, status=200):
    """A client whose provider answers every request with `body`, read by the
    SDK's own parser as a real reply is."""
    transport = httpx.MockTransport(lambda request: httpx.Response(status, json=body))
    sdk = openai.OpenAI(
        base_url="http://fake/v1",
        api_key="k",
        max_retries=0,
        http_client=httpx.Client(transport=transport),
    )
    return OpenAICompatible(config(**PAID).auditor, create=sdk.chat.completions.create)


def reply(content="reasoning\nVERDICT: SAFE", finish="stop", choice=None, **more):
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 1,
        "model": "openai/gpt-4.1-mini",
        "provider": "OpenAI",
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", "content": content},
                **(choice or {}),
            }
        ],
        **more,
    }


CLOSED = {"code": 502, "message": "Upstream connection closed"}
HALF = "1. memcpy with a length from the caller\nVERDICT: VULNERABLE"


@pytest.mark.parametrize(
    "body",
    [
        reply(HALF, "error", {"error": CLOSED}),
        reply(HALF, "error"),
        reply(HALF, "stop", {"error": CLOSED}),
        reply(HALF, "stop", error=CLOSED),
    ],
    ids=["choice-error", "finish-reason-alone", "error-field-alone", "error-beside-choices"],
)
def test_an_answer_that_ended_in_an_error_is_a_failure_to_send_again(body):
    with pytest.raises(TransportError):
        answering(body).complete(prompt.messages("x", VERSION), "fid123", 1)


def test_an_answer_that_ended_in_an_error_is_never_cached_as_a_verdict(cachedir):
    """It held a verdict line; it is a failed request all the same."""
    s = run(config(**PAID), answering(reply(HALF, "error", {"error": CLOSED})), records=RECORDS[:1])
    assert s["errors"] == {"TransportError": 1}
    assert (s["audited"], s["requests"], s["transport_failures"]) == (0, 4, 4)
    ns = namespace("openai_compatible", "gpt-4o-mini", VERSION)
    assert not (ns / f"{RECORDS[0].fid}.json").exists()
    assert "Upstream connection closed" in next(iter(Ledger(ns).outcome.values()))


def test_a_whole_answer_is_still_read(cachedir):
    c = answering(reply()).complete(prompt.messages("x", VERSION), "fid123", 1)
    assert (c.text, c.finish_reason, c.served_provider) == (
        "reasoning\nVERDICT: SAFE",
        "stop",
        "OpenAI",
    )
    cut = answering(reply("still reasoning", "length")).complete(
        prompt.messages("x", VERSION), "fid123", 1
    )
    assert cut.finish_reason == "length"


def test_the_providers_own_charge_cached_tokens_and_id_are_kept(cachedir):
    body = reply(id="gen-abc")
    body["usage"] |= {"cost": 0.0000021, "prompt_tokens_details": {"cached_tokens": 4}}
    c = answering(body).complete(prompt.messages("x", VERSION), "fid123", 1)
    assert (c.reported_cost_usd, c.cached_tokens, c.generation_id) == (0.0000021, 4, "gen-abc")
    s = run(config(**PAID), answering(body), records=RECORDS[:1])
    rec = cached_record(RECORDS[0].fid)
    kept = rec["attempts"][0]
    assert (kept["reported_cost_usd"], kept["cached_tokens"], kept["generation_id"]) == (
        0.0000021,
        4,
        "gen-abc",
    )
    # The ledger and its ceilings stay on tokens at the configured prices.
    listed = (5 * 0.15 + 3 * 0.60) / 1e6
    assert rec["cost_usd"] == pytest.approx(listed) and rec["reported_cost_usd"] == 0.0000021
    assert s["ledger"]["confirmed_usd"] == pytest.approx(listed)
    assert (s["ledger"]["reported_usd"], s["ledger"]["reported_answers"]) == (0.0000021, 1)


def test_an_answer_without_a_reported_charge_says_so(cachedir):
    s = run(config(**PAID), Scripted(), records=RECORDS[:1])
    rec = cached_record(RECORDS[0].fid)
    assert rec["reported_cost_usd"] is None and rec["attempts"][0]["generation_id"] == ""
    assert (s["ledger"]["reported_usd"], s["ledger"]["reported_answers"]) == (0, 0)


@pytest.mark.parametrize(
    ("status", "kind"),
    [(401, AccountError), (402, AccountError), (400, ProviderError), (403, ProviderError)],
)
def test_a_refusal_for_the_account_is_told_from_one_for_the_request(status, kind):
    with pytest.raises(ProviderError) as e:
        answering({"error": {"code": status, "message": "no"}}, status).complete(
            prompt.messages("x", VERSION), "fid123", 1
        )
    assert type(e.value) is kind


def test_a_refusal_for_the_account_stops_the_sending(cachedir):
    """Out of credit: one refused request, not one for every function left."""
    p = Scripted(AccountError("402: no credit"))
    s = run(config(**PAID), p)
    assert p.calls == 1
    assert (s["halted"], s["ceiling"]) == ("402: no credit", None)
    assert s["errors"] == {"AccountError": 1, "not sent after the pass halted": 5}
    assert (s["audited"], s["left"]) == (0, 6)
    assert s["ledger"]["refused"] == 1 and s["spent_total_usd"] == 0
    # With credit again, the same command audits what is left.
    again = run(config(**PAID), Scripted())
    assert (again["audited"], again["left"], again["halted"]) == (6, 0, None)


def test_a_run_of_failed_requests_halts_the_pass(cachedir):
    """The provider or the connection is down: stop, rather than hold a
    reservation and use up a request for every try of every function left."""
    down = Scripted(*[TransportError("APIConnectionError")] * 50)
    cfg = config(**PAID, stop_after_failures=4, transport_retries=1)
    s = run(cfg, down)
    # Two functions, two tries each, and nothing after the fourth failure.
    assert down.calls == 4
    assert s["halted"].startswith("4 requests in a row failed") and s["ceiling"] is None
    assert s["errors"] == {"TransportError": 2, "not sent after the pass halted": 4}
    assert (s["audited"], s["left"], s["transport_failures"]) == (0, 6, 4)
    # Back up, the same command audits everything.
    again = run(cfg, Scripted())
    assert (again["audited"], again["left"], again["halted"]) == (6, 0, None)


def test_an_answer_between_failures_starts_the_count_again(cachedir):
    """Throttled yet getting through: three failures before each answer never
    add up to four in a row."""
    throttled = Scripted(*[TransportError("RateLimitError")] * 3, "VERDICT: SAFE")
    throttled.script *= 6
    s = run(config(**PAID, stop_after_failures=4), throttled)
    assert (s["audited"], s["halted"], s["errors"]) == (6, None, {})
    assert (throttled.calls, s["transport_failures"]) == (24, 18)


def test_refused_requests_in_a_row_halt_the_pass_too(cachedir):
    blocked = Scripted(*[ProviderError("PermissionDeniedError 403: blocked")] * 50)
    s = run(config(**PAID, stop_after_failures=3), blocked)
    assert blocked.calls == 3
    assert s["halted"].startswith("3 requests in a row failed, the last with: PermissionDenied")
    assert s["errors"] == {"ProviderError": 3, "not sent after the pass halted": 3}
    assert s["spent_total_usd"] == 0


def test_a_halt_cuts_a_wait_before_a_re_send_short(cachedir):
    """A worker waiting to try again does not sleep through the halt."""
    import time

    down = Scripted(*[TransportError("APIConnectionError")] * 50)
    cfg = config(**PAID, stop_after_failures=2, concurrency=2, backoff_s=30.0)
    t0 = time.monotonic()
    s = run(cfg, down)
    assert time.monotonic() - t0 < 10
    assert down.calls == 2 and s["halted"].startswith("2 requests in a row failed")


def refusing(status, error, headers=None):
    """A client whose provider refuses every request with this status and body."""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(status, json={"error": error}, headers=headers or {})
    )
    sdk = openai.OpenAI(
        base_url="http://fake/v1",
        api_key="k",
        max_retries=0,
        http_client=httpx.Client(transport=transport),
    )
    return OpenAICompatible(config(**PAID).auditor, create=sdk.chat.completions.create)


def failure(client):
    with pytest.raises((TransportError, ProviderError)) as e:
        client.complete(prompt.messages("x", VERSION), "fid123", 1)
    return e.value


def test_a_reply_names_its_wait_and_the_client_passes_it_on():
    limited = {"code": 429, "message": "Rate limit exceeded"}
    e = failure(refusing(429, limited, {"Retry-After": "60"}))
    assert type(e) is TransportError and e.retry_after == 60
    assert failure(refusing(429, limited)).retry_after is None
    # Not a number of seconds: no wait is taken from it.
    assert failure(refusing(429, limited, {"Retry-After": "soon"})).retry_after is None
    assert (
        failure(refusing(503, {"code": 503, "message": "busy"}, {"Retry-After": "5"})).retry_after
        == 5
    )


def test_credit_held_for_requests_in_flight_is_not_credit_run_out():
    held = {
        "code": 402,
        "message": "Insufficient credits for in-flight requests",
        "metadata": {"limit_source": "openrouter_in_flight_budget"},
    }
    e = failure(refusing(402, held, {"Retry-After": "2"}))
    assert type(e) is TransportError and e.retry_after == 2
    # Marked, without a wait: still over once the requests in flight finish.
    assert type(failure(refusing(402, held))) is TransportError
    # A wait alone marks it too; a 402 with neither is credit run out.
    assert type(failure(refusing(402, {"code": 402, "message": "x"}, {"Retry-After": "2"}))) is (
        TransportError
    )
    assert type(failure(refusing(402, {"code": 402, "message": "Insufficient credits"}))) is (
        AccountError
    )


def test_a_refusal_keeps_what_the_provider_says_about_it():
    flagged = {
        "code": 403,
        "message": "Your input was flagged",
        "metadata": {"reasons": ["violence"], "error_type": "content_policy_violation"},
    }
    e = failure(refusing(403, flagged))
    assert type(e) is ProviderError
    assert "403: Your input was flagged" in str(e) and "content_policy_violation" in str(e)


class Limited:
    """Asks for a wait on its first call, then answers; notes when each call came."""

    def __init__(self, asked):
        self.asked, self.at, self.lock = asked, [], threading.Lock()

    def complete(self, request, fid, attempt):
        import time

        with self.lock:
            self.at.append(time.monotonic())
            first = len(self.at) == 1
        if first:
            raise TransportError("RateLimitError 429", retry_after=self.asked)
        return Completion("VERDICT: SAFE", 100, 20, "stop", 0.01)


def test_the_wait_a_reply_asks_for_is_taken_before_the_next_request(cachedir):
    p = Limited(asked=0.4)
    s = run(config(**PAID), p, records=RECORDS[:1])
    assert (s["audited"], s["transport_failures"], s["errors"]) == (1, 1, {})
    assert p.at[1] - p.at[0] >= 0.4


def test_every_thread_holds_off_for_the_wait(cachedir):
    """The limit is the key's: no other function is sent into the wait."""
    p = Limited(asked=0.4)
    s = run(config(**PAID, concurrency=3), p)
    assert (s["audited"], s["errors"]) == (6, {})
    # Whatever was already in flight with the first call may land before it
    # fails; nothing starts between its failure and the end of the wait.
    late = [t for t in p.at if t - p.at[0] > 0.2]
    assert late and min(late) - p.at[0] >= 0.4


def test_a_wait_is_granted_only_up_to_the_configured_longest(cachedir):
    p = Limited(asked=3600)
    s = run(config(**PAID, max_wait_s=0.3), p, records=RECORDS[:1])
    assert s["audited"] == 1 and 0.3 <= p.at[1] - p.at[0] < 5


def test_a_halt_cuts_a_wait_the_provider_asked_for_short(cachedir):
    import time

    p = Limited(asked=3600)
    t0 = time.monotonic()
    s = run(config(**PAID, stop_after_failures=1, max_wait_s=3600.0), p)
    assert time.monotonic() - t0 < 10
    assert len(p.at) == 1 and s["halted"].startswith("1 requests in a row failed")


def test_a_408_is_sent_again(cachedir):
    replies = [(408, {"error": {"code": 408, "message": "Your request timed out"}}), (200, reply())]

    def handler(request):
        status, body = replies.pop(0) if len(replies) > 1 else replies[0]
        return httpx.Response(status, json=body)

    sdk = openai.OpenAI(
        base_url="http://fake/v1",
        api_key="k",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    cfg = config(**PAID)
    s = run(
        cfg, OpenAICompatible(cfg.auditor, create=sdk.chat.completions.create), records=RECORDS[:1]
    )
    assert (s["audited"], s["requests"], s["transport_failures"], s["errors"]) == (1, 2, 1, {})


def test_the_models_own_refusal_is_kept_and_the_verdict_policy_holds(cachedir):
    """It declines in `message.refusal` and leaves the answer empty: the empty
    answer takes its one repair, as any answer without the verdict line does,
    and what the model said is kept beside both."""
    said = "I can't help with analysing this code."
    declined = reply(None, "content_filter", {"message": {"role": "assistant", "refusal": said}})
    c = answering(declined).complete(prompt.messages("x", VERSION), "fid123", 1)
    assert (c.text, c.refusal, c.finish_reason) == ("", said, "content_filter")
    s = run(config(**PAID), answering(declined), records=RECORDS[:1])
    rec = cached_record(RECORDS[0].fid)
    assert (s["requests"], s["refusals"], rec["verdict"]) == (2, 2, prompt.UNPARSEABLE)
    assert [x["refusal"] for x in rec["attempts"]] == [said, said]
    assert [x["raw_response"] for x in rec["attempts"]] == ["", ""]


def test_an_answer_that_is_not_a_refusal_keeps_none(cachedir):
    s = run(config(**PAID), answering(reply()), records=RECORDS[:1])
    assert s["refusals"] == 0 and cached_record(RECORDS[0].fid)["attempts"][0]["refusal"] == ""


class TwoLimits:
    """Two first calls in flight together: one is refused at 0.1 s asking for
    0.4 s, the other at 0.3 s asking for 0.4 s more. The rest answer."""

    def __init__(self):
        self.at, self.lock = [], threading.Lock()

    def complete(self, request, fid, attempt):
        import time

        with self.lock:
            self.at.append(time.monotonic())
            n = len(self.at)
        if n <= 2:
            time.sleep(0.1 if n == 1 else 0.3)
            raise TransportError("RateLimitError 429", retry_after=0.4)
        return Completion("VERDICT: SAFE", 100, 20, "stop", 0.01)


def test_a_wait_made_longer_by_another_reply_is_not_cut_short(cachedir):
    """The worker already waiting for 0.5 s must see the wait now runs to 0.7 s."""
    p = TwoLimits()
    s = run(config(**PAID, concurrency=2), p)
    assert (s["audited"], s["errors"]) == (6, {})
    assert p.at[1] - p.at[0] < 0.05
    assert p.at[2] - p.at[0] >= 0.69


def test_develop_refuses_to_finish_a_function_begun_under_another_request(cachedir):
    """Stopped between a first answer and its repair, then resumed with another
    endpoint: the audit refuses this, and prompt development must too."""

    class NoVerdictFirst:
        calls = 0

        def complete(self, request, fid, attempt):
            NoVerdictFirst.calls += 1
            text = "no verdict here" if attempt == 1 else "VERDICT: SAFE"
            return Completion(text, 100, 20, "stop", 0.0)

    def cfg_for(base_url, max_calls):
        cfg = config(**{**PAID, "base_url": base_url})
        dev = cfg.auditor.dev.model_copy(update={"per_cell": 1, "max_calls": max_calls})
        return cfg.model_copy(update={"auditor": cfg.auditor.model_copy(update={"dev": dev})})

    first = run_audit.develop(cfg_for("http://fake", 1), DEV, NoVerdictFirst(), VERSION, yes=True)
    assert (first["audited"], first["ceiling"]) == (0, "max_calls")
    sent = NoVerdictFirst.calls
    with pytest.raises(IncompatibleCache, match="sent under another request"):
        run_audit.develop(cfg_for("http://other", 50), DEV, NoVerdictFirst(), VERSION, yes=True)
    assert NoVerdictFirst.calls == sent
    ns = namespace("openai_compatible", "gpt-4o-mini", VERSION, tree="dev")
    assert all(len(d) == 1 for d in Ledger(ns).digests.values())
    # Under the request it was begun with, it resumes with the repair alone.
    again = run_audit.develop(cfg_for("http://fake", 50), DEV, NoVerdictFirst(), VERSION, yes=True)
    assert again["audited"] == 4 and again["ledger"]["requests"] == 8


def raw(status=200, **kw):
    transport = httpx.MockTransport(lambda request: httpx.Response(status, **kw))
    sdk = openai.OpenAI(
        base_url="http://fake/v1",
        api_key="k",
        max_retries=0,
        http_client=httpx.Client(transport=transport),
    )
    return OpenAICompatible(config(**PAID).auditor, create=sdk.chat.completions.create)


JSON = {"content-type": "application/json"}
WHOLE = reply()


@pytest.mark.parametrize(
    "client_kw",
    [
        {"text": "<html>gateway</html>", "headers": {"content-type": "text/html"}},
        {"content": b"upstream reset", "headers": JSON},
        {"content": b'{"id": "gen-1", "choices": [{"index": 0, "mess', "headers": JSON},
        {"content": b"null", "headers": JSON},
        {"content": b"", "headers": JSON},
        {"json": {k: v for k, v in WHOLE.items() if k != "usage"}},
        {"json": WHOLE | {"usage": None}},
        {"json": WHOLE | {"choices": [{"index": 0, "finish_reason": "stop", "message": None}]}},
    ],
    ids=[
        "a-page-not-json",
        "not-json-at-all",
        "json-cut-off",
        "null",
        "empty",
        "no-usage",
        "usage-null",
        "message-null",
    ],
)
def test_a_reply_that_cannot_be_read_as_an_answer_is_sent_again(client_kw):
    """None is a failure nobody planned for, which would stop the whole pass."""
    with pytest.raises(TransportError):
        raw(**client_kw).complete(prompt.messages("x", VERSION), "fid123", 1)


def test_a_409_is_sent_again():
    e = failure(refusing(409, {"code": 409, "message": "conflict"}))
    assert type(e) is TransportError


def test_the_ceiling_reported_is_the_one_that_was_hit(cachedir, tmp_path, monkeypatch):
    """With several threads the first to report is not always the one that
    met the ceiling: the reason is kept where it was met."""
    for i in range(25):
        monkeypatch.setattr(cache_mod, "CACHE", tmp_path / f"cache{i}")
        s = run(config(**PAID, concurrency=6, max_calls=3), Scripted())
        assert (s["ceiling"], s["requests"]) == ("max_calls", 3)
        assert s["errors"] == {"stopped by a ceiling": 3}


def test_a_record_is_whole_on_disk_before_it_takes_its_name(tmp_path):
    cache = Cache(tmp_path)
    cache.put({"fid": "abc", "request_digest": "d", "verdict": "SAFE"})
    assert cache.get("abc", "d")["verdict"] == "SAFE"
    assert [p.name for p in tmp_path.iterdir()] == ["abc.json"]
    with pytest.raises(FileExistsError):
        cache.put({"fid": "abc", "request_digest": "d", "verdict": "VULNERABLE"})


class Chaos:
    """Fails in every way the client can report, at random, and otherwise
    answers: with a verdict, without one, or with nothing at all."""

    def __init__(self, seed):
        import random

        self.rng, self.lock = random.Random(seed), threading.Lock()

    def complete(self, request, fid, attempt):
        with self.lock:
            x = self.rng.random()
        if x < 0.10:
            raise TransportError("APIConnectionError")
        if x < 0.16:
            raise TransportError("RateLimitError 429", retry_after=0.002)
        if x < 0.20:
            raise ProviderError("PermissionDeniedError 403: flagged")
        if x < 0.22:
            raise AccountError("APIStatusError 402: no credit")
        if x < 0.24:
            raise AttributeError("nobody planned for this")
        if x < 0.36:
            return Completion("reasoning without a verdict", 100, 20, "stop", 0.0)
        if x < 0.40:
            return Completion("", 100, 0, "content_filter", 0.0, refusal="No.")
        verdict = "VULNERABLE" if int(fid, 16) % 2 else "SAFE"
        return Completion(f"reasoning\nVERDICT: {verdict}", 100, 20, "stop", 0.0)


@pytest.mark.parametrize("seed", range(8))
def test_whatever_fails_the_ledger_and_the_cache_stay_consistent(seed, cachedir):
    """Pass after pass against a provider that fails at random, until every
    function has a verdict: nothing is paid for twice, no ceiling is passed,
    and every record is what its answers say."""
    records = [record(i) for i in range(14)]
    cfg = config(**PAID, concurrency=4, stop_after_failures=5, max_calls=4000)
    provider = Chaos(seed)
    for _ in range(300):
        try:
            s = run(cfg, provider, records=records)
        except AttributeError:
            continue
        if s["left"] == 0 and not s["errors"]:
            break
    else:
        pytest.fail("never finished")
    ns = namespace("openai_compatible", "gpt-4o-mini", VERSION)
    ledger = Ledger(ns)
    answered = [ledger._meta[i] for i, o in ledger.outcome.items() if o == "ok"]
    # One answer at most for each attempt of each function: none paid for twice.
    assert len(answered) == len(set(answered))
    summary = ledger.summary()
    assert summary["requests"] == (
        summary["answered"]
        + summary["refused"]
        + summary["transport_failures"]
        + summary["unsettled"]
    )
    assert ledger.requests <= cfg.auditor.max_calls and ledger.spent <= cfg.auditor.max_cost_usd
    for r in records:
        rec = cached_record(r.fid)
        texts = [x["raw_response"] for x in rec["attempts"]]
        kept = ledger.answers[(r.fid, rec["request_digest"])]
        assert texts == [kept[n]["text"] for n in sorted(kept)]
        first = prompt.parse(texts[0])
        assert len(texts) == (1 if first else 2)
        assert rec["verdict"] == (first or prompt.parse(texts[-1]) or prompt.UNPARSEABLE)
        assert rec["cost_usd"] == pytest.approx(sum(kept[n]["cost_usd"] for n in kept))


class Crashes:
    """Fails on its first call in a way nobody planned for."""

    def __init__(self):
        self.calls, self.lock = 0, threading.Lock()

    def complete(self, request, fid, attempt):
        with self.lock:
            self.calls += 1
            first = self.calls == 1
        if first:
            raise AttributeError("'NoneType' object has no attribute 'prompt_tokens'")
        return Completion("VERDICT: SAFE", 100, 20, "stop", 0.01)


def test_an_unplanned_failure_stops_what_is_queued(cachedir):
    p = Crashes()
    with pytest.raises(AttributeError):
        run(config(**PAID), p)
    assert p.calls == 1
    s = Ledger(namespace("openai_compatible", "gpt-4o-mini", VERSION)).summary()
    # Sent, and never settled: counted at its reservation until it is known.
    assert (s["requests"], s["answered"], s["unsettled"]) == (1, 0, 1)


def test_an_unplanned_failure_lets_only_requests_in_flight_finish(cachedir):
    p = Crashes()
    with pytest.raises(AttributeError):
        run(config(**PAID, concurrency=3), p)
    assert p.calls <= 3


def test_the_client_never_sends_the_fid():
    sent = {}

    reply = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content="VERDICT: SAFE"), finish_reason="stop")
        ],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
    )

    def create(**kw):
        sent.update(kw)
        return reply

    c = OpenAICompatible(config(**PAID).auditor, create=create).complete(
        prompt.messages("x", VERSION), "fid123", 1
    )
    assert "fid123" not in json.dumps(sent)
    assert sent["max_tokens"] == 1024 and sent["temperature"] == 0.0
    assert (c.text, c.prompt_tokens, c.completion_tokens) == ("VERDICT: SAFE", 5, 3)


def test_a_model_without_temperature_is_sent_none_and_told_its_reasoning_effort():
    sent = {}
    reply = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content="VERDICT: SAFE"), finish_reason="stop")
        ],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
    )

    def create(**kw):
        sent.update(kw)
        return reply

    a = config(**PAID, temperature=None, reasoning_effort="none", provider_route=["openai"]).auditor
    OpenAICompatible(a, create=create).complete(prompt.messages("x", VERSION), "f", 1)
    assert "temperature" not in sent
    assert sent["extra_body"] == {
        "provider": {"order": ["openai"], "allow_fallbacks": False},
        "reasoning": {"effort": "none"},
    }


def test_an_unset_reasoning_effort_leaves_every_identity_as_it_was():
    plain = config(**PAID).auditor
    told = config(**PAID, reasoning_effort="none").auditor
    assert "reasoning_effort" not in plain.model_dump(mode="json")
    assert "reasoning_effort" not in run_audit.settings(plain)
    assert run_audit.settings(told) == {**run_audit.settings(plain), "reasoning_effort": "none"}
    assert config(**PAID, temperature=None).auditor.model_dump()["temperature"] is None


def test_the_client_needs_its_key():
    with pytest.raises(RuntimeError, match="is not set"):
        OpenAICompatible(config(**PAID, api_key_env="AF_TEST_NO_SUCH_KEY").auditor)


# -- review fixes --------------------------------------------------------------


def cached_record(fid, provider="openai_compatible"):
    return json.loads((namespace(provider, "gpt-4o-mini", VERSION) / f"{fid}.json").read_text())


def test_a_stop_before_the_repair_resumes_with_the_repair_alone(cachedir):
    first = Scripted("no verdict here")
    s = run(config(**PAID, max_calls=1), first, records=RECORDS[:1])
    assert s["ceiling"] == "max_calls" and first.calls == 1
    again = Scripted("VERDICT: SAFE")
    run(config(**PAID, max_calls=10), again, records=RECORDS[:1])
    rec = cached_record(RECORDS[0].fid)
    assert again.calls == 1
    assert [x["attempt"] for x in rec["attempts"]] == [1, 2]
    assert rec["attempts"][0]["raw_response"] == "no verdict here"


def test_an_interrupt_after_the_repair_answer_resumes_without_a_request(cachedir, monkeypatch):
    real = Cache.put

    def interrupted(self, record):
        raise KeyboardInterrupt

    monkeypatch.setattr(Cache, "put", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(config(**PAID), Scripted("no verdict", "VERDICT: VULNERABLE"), records=RECORDS[:1])
    monkeypatch.setattr(Cache, "put", real)
    again = Scripted()
    s = run(config(**PAID), again, records=RECORDS[:1])
    rec = cached_record(RECORDS[0].fid)
    assert again.calls == 0 and s["requests_total"] == 2
    assert [x["attempt"] for x in rec["attempts"]] == [1, 2]
    assert rec["verdict"] == "VULNERABLE"


@pytest.mark.parametrize("change", ["base_url", "repair"])
def test_the_cache_identity_covers_the_endpoint_and_the_repair_prompt(
    cachedir, monkeypatch, change
):
    run(config(**PAID), Scripted(), records=RECORDS[:1])
    cfg = config(**PAID)
    if change == "base_url":
        cfg = config(**{**PAID, "base_url": "http://elsewhere"})
    else:
        p = prompt.PROMPTS[VERSION]
        monkeypatch.setitem(prompt.PROMPTS, VERSION, replace(p, repair=p.repair + " Now."))
    with pytest.raises(IncompatibleCache):
        run(cfg, Scripted(), records=RECORDS[:1])


def test_a_torn_last_ledger_line_is_recovered(tmp_path):
    ledger = Ledger(tmp_path)
    rid = ledger.reserve("f", 1, 0.5, "d")
    with ledger.path.open("a") as f:
        f.write('{"event": "settle", "id": "' + rid + '", "us')
    again = Ledger(tmp_path)
    # The settlement never finished: the request counts at its reservation.
    assert (again.requests, again.unsettled, again.spent) == (1, 1, 0.5)
    again.settle(rid, 0.1, "ok", {"text": "VERDICT: SAFE"})
    assert Ledger(tmp_path).spent == pytest.approx(0.1)


def test_a_corrupt_ledger_line_elsewhere_is_an_error(tmp_path):
    ledger = Ledger(tmp_path)
    ledger.reserve("f", 1, 0.5, "d")
    text = ledger.path.read_text()
    ledger.path.write_text("not json\n" + text)
    with pytest.raises(ValueError, match="corrupt"):
        Ledger(tmp_path)


def test_splicing_cannot_end_a_raw_string_early():
    # The compiler reverts line splices inside a raw string, so its delimiter
    # is the last )" here, and the /* */ belongs to the string.
    src = 'x = R"()\\\n" /* in */ )"; // c\n'
    assert clean.strip_comments(src) == 'x = R"()\\\n" /* in */ )"; \n'


def test_removing_a_comment_never_starts_a_directive():
    out = clean.strip_comments("x; /* a\nb */ #define Y 1\nz;\n")
    assert not any(line.lstrip().startswith("#") for line in out.splitlines())


def test_juliet_filler_is_swapped_whole_and_nothing_else_is():
    src = 'f("Benign, fixed string"); f("Benign, fixed string!"); x = "Benign, fixed string";'
    want = 'f("Sample message text."); f("Benign, fixed string!"); x = "Sample message text.";'
    assert clean.clean(src, "juliet") == want
    assert clean.clean(src, "primevul") == src
    assert len(clean.FILLER[0]) == len(clean.FILLER[1])


def preprocessed(src):
    """The compiler's own view: g++ -E removes comments as the standard says."""
    r = subprocess.run(
        ["g++", "-E", "-P", "-x", "c++", "-std=c++17", "-w", "-"],
        input=src,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    return " ".join(r.stdout.split())


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ as the oracle")
@pytest.mark.parametrize(
    "src",
    [
        "#define CAT(a, b) a/**/b\nint CAT(x, y);\n",
        "#define N 1 // c \\\n + 2\nint v = N;\n",
        "#define M 1 /* a\n b */ + 2\nint w = M;\n",
        "int x; /* a\nb */ #define Y 1\nint Y;\n",
        'const char *s = R"()\\\n" /* in */ )"; int after;\n',
        'const char *t = R"d(// not /* a */ comment)d"; // gone\nint u;\n',
        "int n = 1'000; // c\nint m = 2'0; /* c */ int k;\n",
        "char c = '/'; char d = '*'; // x\nint e;\n",
        "int a/**/b;\n",
        'const char *s2 = "/* x */ // y"; // real\n',
        "#if 0 /* c */\nint dead;\n#endif // c\nint live;\n",
        "/* lead */ #define Z 3\nint z = Z;\n",
        "int q; // one \\\n two \\\n three\nint r;\n",
        "/* lead */ #define M 1 /* multi\nline */ + 2\nint m = M;\n",
        "x; /* a\nb */ /* c */ #define Y2 1\nint Y2;\n",
        "/* a */ /* b */ # /* c\n */ define P 4 // d\nint p = P;\n",
    ],
)
def test_cleaning_changes_nothing_the_compiler_sees(src):
    assert preprocessed(clean.strip_comments(src)) == preprocessed(src)


def test_a_half_audited_function_under_another_identity_is_refused(cachedir):
    first = Scripted("no verdict here")
    run(config(**PAID, max_calls=1), first, records=RECORDS[:1])
    again = Scripted("VERDICT: SAFE")
    with pytest.raises(IncompatibleCache):
        run(config(**{**PAID, "base_url": "http://elsewhere"}), again, records=RECORDS[:1])
    assert again.calls == 0


def test_an_interrupted_ledger_repair_is_itself_repaired(tmp_path):
    ledger = Ledger(tmp_path)
    rid = ledger.reserve("f", 1, 0.5, "d")
    with ledger.path.open("a") as f:
        f.write('{"event": "settle", "id": "' + rid + '", "us')
        # The next append's repair, cut short in turn.
        f.write('\n{"event": "torn", "li')
    again = Ledger(tmp_path)
    assert (again.requests, again.unsettled, again.spent) == (1, 1, 0.5)
    again.settle(rid, 0.1, "ok", {"text": "VERDICT: SAFE"})
    final = Ledger(tmp_path)
    assert (final.requests, final.unsettled) == (1, 0)
    assert final.spent == pytest.approx(0.1)


def test_a_ledger_repair_stopped_at_any_byte_is_recovered(tmp_path):
    """The repair of a torn tail, cut short at every possible point."""
    base = tmp_path / "base"
    ledger = Ledger(base)
    rid = ledger.reserve("f", 1, 0.5, "d")
    with ledger.path.open("a") as f:
        f.write('{"event": "settle", "id": "' + rid + '", "us')
    torn = ledger.path.read_bytes()
    Ledger(base).settle(rid, 0.1, "ok", {"text": "VERDICT: SAFE"})
    repair = ledger.path.read_bytes()[len(torn) :]
    for k in range(len(repair)):
        d = tmp_path / f"cut{k}"
        d.mkdir()
        (d / ledger.path.name).write_bytes(torn + repair[:k])
        cut = Ledger(d)
        assert cut.requests == 1, k
        cut.settle(rid, 0.1, "ok", {"text": "VERDICT: SAFE"})
        final = Ledger(d)
        assert (final.requests, final.unsettled) == (1, 0), k
        assert final.spent == pytest.approx(0.1), k


def test_a_pilot_audits_a_seeded_sample_and_the_full_run_reuses_it(cachedir):
    pilot = mock()
    s = run(config(), pilot, sample=3)
    assert (s["audited"], pilot.calls, s["sample"]) == (3, 3, 3)
    ns = namespace("mock", "gpt-4o-mini", VERSION)
    first = sorted(p.stem for p in ns.glob("*.json"))
    rest = mock()
    s2 = run(config(), rest)
    assert (s2["cached_before"], s2["audited"], rest.calls) == (3, 3, 3)
    assert set(first) < {r.fid for r in RECORDS}


def test_the_pilot_draw_is_the_same_every_time(cachedir, tmp_path, monkeypatch):
    run(config(), mock(), sample=3)
    ns = namespace("mock", "gpt-4o-mini", VERSION)
    first = sorted(p.stem for p in ns.glob("*.json"))
    monkeypatch.setattr(cache_mod, "CACHE", tmp_path / "other")
    run(config(), mock(), sample=3)
    again = namespace("mock", "gpt-4o-mini", VERSION)
    assert sorted(p.stem for p in again.glob("*.json")) == first


def test_after_a_pilot_the_estimate_is_measured(cachedir):
    run(config(**PAID), Scripted(*["VERDICT: SAFE"] * 2, tokens=(1000, 300)), sample=2)
    est = run_audit.estimate(config(**PAID), RECORDS)
    per_function = (1000 * 0.15 + 300 * 0.60) / 1e6
    assert est["measured_from"] == 2 and est["to_audit"] == 4
    assert (est["measured_prompt_tokens"], est["measured_completion_tokens"]) == (1000, 300)
    assert est["measured_repair_rate"] == 0
    assert est["measured_cost_usd"] == pytest.approx(4 * per_function)


# -- prompt development on train ------------------------------------------------

DEV = [
    Record(
        source=f"int {ds}_{y}_{i}(int x) {{ return x + {i}; }}",
        label=y,
        dataset=ds,
        split="train",
    )
    for ds in ("juliet", "primevul")
    for y in (0, 1)
    for i in range(5)
] + [record(i) for i in range(4)]


class Oracle:
    """Calls every vulnerable function vulnerable, and the safe functions
    listed in `wrong` too."""

    def __init__(self, wrong=()):
        self.label = {r.fid: r.label for r in DEV}
        self.wrong, self.calls = set(wrong), 0

    def complete(self, request, fid, attempt):
        self.calls += 1
        v = VULNERABLE_ if self.label[fid] or fid in self.wrong else SAFE_
        return Completion(f"VERDICT: {v}", 100, 20, "stop", 0.0)


VULNERABLE_, SAFE_ = prompt.VULNERABLE, prompt.SAFE


def dev_config():
    cfg = config()
    a = cfg.auditor.model_copy(update={"dev": cfg.auditor.dev.model_copy(update={"per_cell": 3})})
    return cfg.model_copy(update={"auditor": a})


def test_the_dev_sample_is_train_only_per_cell_and_seeded():
    sample = run_audit.dev_sample(DEV, 3, seed=42)
    assert all(r.split == "train" for r in sample)
    cells = {(r.dataset, r.label) for r in sample}
    assert cells == {("juliet", 0), ("juliet", 1), ("primevul", 0), ("primevul", 1)}
    assert len(sample) == 12
    assert [r.fid for r in sample] == [r.fid for r in run_audit.dev_sample(DEV, 3, seed=42)]


def test_develop_measures_the_prompt_on_train_in_its_own_cache(cachedir):
    sample = run_audit.dev_sample(DEV, 3, seed=42)
    wrong = next(r.fid for r in sample if r.dataset == "juliet" and not r.label)
    report = run_audit.develop(dev_config(), DEV, Oracle([wrong]), VERSION, yes=True)
    j, p = report["groups"]["juliet"], report["groups"]["primevul"]
    assert (j["tpr"], j["fpr"], j["positives"], j["negatives"]) == (1.0, 1 / 3, 3, 3)
    assert (p["tpr"], p["fpr"]) == (1.0, 0.0)
    # train prevalence is 1/2 in both datasets here
    assert j["flag_rate"] == pytest.approx(0.5 + 0.5 / 3)
    assert j["precision"] == pytest.approx(0.5 / (0.5 + 0.5 / 3))
    dev_ns = namespace("mock", "gpt-4o-mini", VERSION, tree="dev")
    assert (dev_ns / "report.json").exists()
    # 12 verdicts, the report and the sample's ids
    assert len(list(dev_ns.glob("*.json"))) == 12 + 2
    # The evaluation's own cache never sees a development verdict.
    assert not namespace("mock", "gpt-4o-mini", VERSION).exists()


def test_develop_resumes_from_its_cache(cachedir):
    run_audit.develop(dev_config(), DEV, Oracle(), VERSION, yes=True)
    again = Oracle()
    run_audit.develop(dev_config(), DEV, again, VERSION, yes=True)
    assert again.calls == 0


def test_develop_refuses_an_unknown_prompt_and_sends_nothing_unconfirmed(cachedir):
    with pytest.raises(ValueError, match="prompt_version"):
        run_audit.develop(dev_config(), DEV, Oracle(), "v0", yes=True)
    o = Oracle()
    report = run_audit.develop(dev_config(), DEV, o, VERSION, yes=False, confirm=lambda q: "n")
    assert report == {"confirmed": False} and o.calls == 0


def test_every_prompt_version_renders_and_has_its_own_identity():
    ids = {prompt.protocol(v) for v in prompt.PROMPTS}
    assert len(ids) == len(prompt.PROMPTS)
    for v in prompt.PROMPTS:
        m = prompt.messages("int f(void);", v)
        assert "int f(void);" in m[1]["content"] and "VERDICT: VULNERABLE" in m[1]["content"]


def test_the_expected_mix_weighs_each_dataset_by_its_share():
    from agentic_filter.eval.metrics import expected_mix

    # Half the mix at prevalence 0.5 with TPR 1 and FPR 0, half at 0.1 with
    # TPR 0.5 and FPR 0.1.
    e = expected_mix([(0.5, 0.5, 1.0, 0.0), (0.5, 0.1, 0.5, 0.1)])
    tp, fp, fn = 0.25 + 0.025, 0.045, 0.025
    assert e["flag_rate"] == pytest.approx(tp + fp)
    assert e["precision"] == pytest.approx(tp / (tp + fp))
    assert e["recall"] == pytest.approx(tp / (tp + fn))
    assert e["f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn))


def test_expected_cost_weighs_each_dataset_by_its_functions_and_prevalence():
    from agentic_filter.eval.metrics import expected_cost

    # 100 functions at prevalence 0.5 costing 2 if vulnerable and 1 if safe,
    # 50 at 0.1 costing 4 and 1.
    assert expected_cost([(100, 0.5, 2.0, 1.0), (50, 0.1, 4.0, 1.0)]) == pytest.approx(
        100 * 1.5 + 50 * 1.3
    )


def paid_dev_config():
    cfg = config(**PAID)
    a = cfg.auditor.model_copy(update={"dev": cfg.auditor.dev.model_copy(update={"per_cell": 3})})
    return cfg.model_copy(update={"auditor": a})


def test_develop_projects_the_full_audit_from_what_the_sample_cost(cachedir):
    report = run_audit.develop(paid_dev_config(), DEV, Oracle(), VERSION, yes=True)
    each = (100 * 0.15 + 20 * 0.60) / 1e6
    j, p = report["groups"]["juliet"], report["groups"]["primevul"]
    assert j["mean_cost_vulnerable"] == pytest.approx(each)
    assert j["mean_cost_safe"] == pytest.approx(each)
    # DEV holds four val or test functions, all Juliet.
    assert (j["val_test_functions"], p["val_test_functions"]) == (4, 0)
    assert report["expected_full_audit_usd"] == pytest.approx(4 * each)


def test_develop_projects_nothing_where_a_cell_is_missing(cachedir):
    one_sided = [r for r in DEV if not (r.dataset == "primevul" and r.label)]
    report = run_audit.develop(paid_dev_config(), one_sided, Oracle(), VERSION, yes=True)
    assert report["groups"]["primevul"]["mean_cost_vulnerable"] is None
    assert report["expected_full_audit_usd"] is None
    assert report["expected_val_test"] is None


def test_v4_differs_from_v3_in_how_it_treats_callers_alone():
    v3, v4 = prompt.PROMPTS["v3"], prompt.PROMPTS["v4"]
    assert v3.system == v4.system and v3.repair == v4.repair
    a, b = v3.user.split(), v4.user.split()
    assert (
        "callers" in " ".join(a) and "untrusted unless the function itself checks them" in v4.user
    )
    assert a[:60] == b[:60] and a[-60:] == b[-60:]


def test_a_provider_route_is_sent_and_is_part_of_the_identity():
    sent = {}
    reply = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content="VERDICT: SAFE"), finish_reason="stop")
        ],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
    )

    def create(**kw):
        sent.update(kw)
        return reply

    pinned = config(**PAID, provider_route=["openai"]).auditor
    OpenAICompatible(pinned, create=create).complete(prompt.messages("x", VERSION), "f", 1)
    assert sent["extra_body"] == {"provider": {"order": ["openai"], "allow_fallbacks": False}}
    sent.clear()
    OpenAICompatible(config(**PAID).auditor, create=create).complete(
        prompt.messages("x", VERSION), "f", 1
    )
    assert "extra_body" not in sent
    plain = run_audit.settings(config(**PAID).auditor)
    assert "provider_route" not in plain
    assert run_audit.settings(pinned)["provider_route"] == ["openai"]


def test_the_first_round_candidates_keep_the_settings_their_results_ran_under():
    # Their recorded answers were measured with prompt v4 and a 1,024-token cap,
    # and Codestral was not pinned to a provider; production.yaml has moved on.
    for name, model, route in (
        ("gpt-4.1-mini", "openai/gpt-4.1-mini", ["openai"]),
        ("codestral-2508", "mistralai/codestral-2508", None),
    ):
        a = load_config(ROOT / "configs" / "candidates" / f"{name}.yaml").auditor
        assert (a.model, a.prompt_version, a.provider) == (model, "v4", "openai_compatible")
        assert (a.max_output_tokens, a.provider_route) == (1024, route)
        prompt.get(a.prompt_version)


def test_the_second_round_candidates_run_under_the_production_settings_on_pinned_hosts():
    prod = load_config(ROOT / "configs" / "production.yaml").auditor
    for name, model, route in (
        ("qwen3-235b-a22b-2507", "qwen/qwen3-235b-a22b-2507", ["gmicloud/fp8"]),
        ("qwen3-coder", "qwen/qwen3-coder", ["venice/fp8"]),
    ):
        a = load_config(ROOT / "configs" / "candidates" / f"{name}.yaml").auditor
        assert (a.model, a.provider_route) == (model, route)
        # The same prompt, cap, provider and endpoint as the audit would use.
        assert (a.prompt_version, a.max_output_tokens) == (prod.prompt_version, 2048)
        assert (a.provider, a.base_url, a.api_key_env, a.temperature) == (
            prod.provider,
            prod.base_url,
            prod.api_key_env,
            prod.temperature,
        )


DEV_BIG = [
    Record(
        source=f"int {ds}_{y}_{i}(int x) {{ return x * {i}; }}", label=y, dataset=ds, split="train"
    )
    for ds in ("juliet", "primevul")
    for y in (0, 1)
    for i in range(8)
]


class Always:
    calls = 0

    def complete(self, request, fid, attempt):
        Always.calls += 1
        return Completion("VERDICT: SAFE", 100, 20, "stop", 0.0, "model-snapshot-1", "SomeProvider")


def test_the_confirmation_sample_is_fresh_fixed_and_kept_apart(cachedir):
    cfg = dev_config()
    dev = run_audit.develop(cfg, DEV_BIG, Always(), VERSION, yes=True)
    fin = run_audit.develop(cfg, DEV_BIG, Always(), VERSION, yes=True, final=True)
    dev_ns = namespace("mock", "gpt-4o-mini", VERSION, tree="dev")
    fin_ns = namespace("mock", "gpt-4o-mini", VERSION, tree="confirm")
    first = set(json.loads((dev_ns / "sample.json").read_text())["fids"])
    second = set(json.loads((fin_ns / "sample.json").read_text())["fids"])
    assert len(first) == len(second) == 12 and not first & second
    assert (dev["tree"], fin["tree"]) == ("dev", "confirm")
    assert fin["served"] == {"model-snapshot-1 via SomeProvider": 12}
    # The same draw every time; a different one is refused, never written over.
    Always.calls = 0
    run_audit.develop(cfg, DEV_BIG, Always(), VERSION, yes=True, final=True)
    assert Always.calls == 0
    more = [
        *DEV_BIG,
        Record(source="int extra(void) { return 1; }", label=0, dataset="juliet", split="train"),
    ]
    with pytest.raises(ValueError, match="never redrawn"):
        run_audit.develop(cfg, more, Always(), VERSION, yes=True, final=True)


def test_the_served_model_and_provider_are_recorded(cachedir):
    run(config(**PAID), Scripted(), records=RECORDS[:1])
    rec = cached_record(RECORDS[0].fid)
    assert {"served_model", "served_provider", "fingerprint"} <= rec["attempts"][0].keys()


def test_the_client_reads_what_actually_answered():
    reply = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content="VERDICT: SAFE"), finish_reason="stop")
        ],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
        model="openai/gpt-4.1-mini-2025-04-14",
        system_fingerprint="fp_abc",
        model_extra={"provider": "OpenAI"},
    )
    c = OpenAICompatible(config(**PAID).auditor, create=lambda **kw: reply).complete(
        prompt.messages("x", VERSION), "f", 1
    )
    assert (c.served_model, c.served_provider, c.fingerprint) == (
        "openai/gpt-4.1-mini-2025-04-14",
        "OpenAI",
        "fp_abc",
    )
