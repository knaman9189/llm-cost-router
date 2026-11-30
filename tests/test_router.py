import pytest
from fastapi.testclient import TestClient

from llm_router import (AllTiersFailed, ExactCache, HeuristicGate, JudgeGate, Ledger, MockProvider,
                        Price, ProviderError, Router, SemanticCache, Tier)
from llm_router.providers import Completion
from llm_router.server import create_app

CHEAP = Price(0.1, 0.4)
PREMIUM = Price(5.0, 15.0)


def msg(text):
    return [{"role": "user", "content": text}]


def make_router(cheap_skill=0.5, cheap_fail=0.0, **kw):
    cheap = MockProvider("cheap", skill=cheap_skill, fail_rate=cheap_fail)
    premium = MockProvider("premium", skill=1.0)
    tiers = [Tier("small", cheap, "small-model", CHEAP, max_retries=1),
             Tier("premium", premium, "big-model", PREMIUM)]
    return Router(tiers, backoff_base=0, **kw), cheap, premium


async def test_easy_prompt_served_by_cheap_tier():
    router, cheap, premium = make_router()
    r = await router.chat(msg("What is a vector index? [difficulty=0.2]"))
    assert r.completion.model == "small-model"
    assert premium.calls == 0
    assert r.cost_usd < r.baseline_cost_usd


async def test_hard_prompt_escalates_after_quality_gate():
    router, cheap, premium = make_router()
    r = await router.chat(msg("Design a sharded ledger [difficulty=0.9]"))
    assert r.completion.model == "big-model"
    assert [a.tier for a in r.attempts] == ["small", "premium"]
    assert r.attempts[0].outcome.startswith("rejected")
    assert r.cost_usd > r.baseline_cost_usd  # we paid for the rejected cheap attempt too


async def test_provider_errors_fall_back_to_next_tier():
    router, cheap, premium = make_router(cheap_fail=1.0)
    r = await router.chat(msg("hello there, explain caching [difficulty=0.1]"))
    assert r.completion.model == "big-model"
    assert cheap.calls == 2  # 1 try + 1 retry
    assert r.attempts[0].outcome.startswith("error")


async def test_all_tiers_failing_raises_and_is_recorded():
    bad = MockProvider("bad", fail_rate=1.0)
    router = Router([Tier("only", bad, "m", CHEAP, max_retries=0)], backoff_base=0)
    with pytest.raises(AllTiersFailed):
        await router.chat(msg("x"))
    assert router.ledger.stats()["requests"] == 1
    assert router.ledger.stats()["succeeded"] == 0


async def test_non_retryable_errors_are_not_retried():
    class AuthFail:
        name = "authfail"
        calls = 0

        async def complete(self, messages, model, **p):
            self.calls += 1
            raise ProviderError("401", retryable=False, status=401)

    p = AuthFail()
    router = Router([Tier("a", p, "m", CHEAP, max_retries=3),
                     Tier("b", MockProvider(), "m2", PREMIUM)], backoff_base=0)
    r = await router.chat(msg("hi [difficulty=0.1]"))
    assert p.calls == 1 and r.completion.model == "m2"


async def test_exact_cache_hit_is_free():
    router, cheap, _ = make_router(exact_cache=ExactCache())
    await router.chat(msg("What is RAG? [difficulty=0.2]"))
    r = await router.chat(msg("  what is   RAG? [difficulty=0.2]"))  # normalized match
    assert r.cache == "exact" and r.cost_usd == 0 and cheap.calls == 1


async def test_semantic_cache_catches_reordered_prompt():
    router, cheap, _ = make_router(semantic_cache=SemanticCache(threshold=0.9))
    await router.chat(msg("explain how vector search ranks documents [difficulty=0.2]"))
    r = await router.chat(msg("Vector search: explain how it ranks documents? [difficulty=0.2]"))
    assert r.cache == "semantic" and cheap.calls == 1


async def test_min_tier_hint_skips_cheap_models():
    router, cheap, premium = make_router()
    r = await router.chat(msg("legal review [difficulty=0.1]"), x_min_tier="premium")
    assert cheap.calls == 0 and r.completion.model == "big-model"


async def test_heuristic_gate_rejects_invalid_json():
    gate = HeuristicGate()
    c = Completion("this is definitely not json at all", "m", "p", 1, 1)
    v = await gate.check(msg("give json"), c, {"response_format": {"type": "json_object"}})
    assert not v.ok and "JSON" in v.reason


async def test_judge_gate_escalates_low_scores():
    class Judge:
        name = "judge"

        async def complete(self, messages, model, **p):
            return Completion('{"score": 3, "reason": "vague"}', model, "judge", 50, 10)

    router, _, premium = make_router(cheap_skill=1.0,
                                     gates=[HeuristicGate(), JudgeGate(Judge(), "judge-m", 7)],
                                     judge_price=CHEAP)
    r = await router.chat(msg("explain [difficulty=0.1]"))
    assert r.completion.model == "big-model" and "vague" in r.attempts[0].outcome


async def test_ledger_reports_savings():
    router, _, _ = make_router()
    for i in range(10):
        await router.chat(msg(f"easy question number {i} [difficulty=0.1]"))
    s = router.ledger.stats()
    assert s["requests"] == 10 and s["savings_pct"] > 90


def test_openai_compatible_endpoint():
    router, _, _ = make_router()
    client = TestClient(create_app(router))
    r = client.post("/v1/chat/completions",
                    json={"model": "auto", "messages": msg("what is pgvector? [difficulty=0.2]")})
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"]["content"]
    assert body["x_router"]["served_by"] == "small-model"
    assert client.get("/stats").json()["requests"] == 1
    assert "LLM Cost Router" in client.get("/").text


def test_models_endpoint_lists_auto_and_tiers():
    router, _, _ = make_router()
    ids = [m["id"] for m in TestClient(create_app(router)).get("/v1/models").json()["data"]]
    assert ids == ["auto", "small-model", "big-model"]


def test_stream_requests_are_rejected_clearly():
    router, _, _ = make_router()
    r = TestClient(create_app(router)).post("/v1/chat/completions",
                                            json={"messages": msg("hi"), "stream": True})
    assert r.status_code == 400 and "streaming" in r.text
