"""The cascade router.

Request flow:
    exact cache -> semantic cache -> tier 1 (cheapest) -> quality gate
        pass -> return
        fail -> tier 2 -> quality gate -> ... -> last tier (always accepted)
    Provider errors are retried with exponential backoff + jitter, then fall back to the
    next tier. Every dollar spent - including on rejected answers - is recorded.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from .cache import ExactCache, SemanticCache, cache_key
from .ledger import Ledger, Price
from .providers import Completion, Message, Provider, ProviderError
from .quality import HeuristicGate, JudgeGate, QualityGate


@dataclass
class Tier:
    name: str
    provider: Provider
    model: str
    price: Price
    max_retries: int = 2


@dataclass
class Attempt:
    tier: str
    model: str
    outcome: str  # "accepted" | "rejected: <reason>" | "error: <msg>"
    cost_usd: float = 0.0


@dataclass
class RouteResult:
    completion: Completion | None
    cost_usd: float
    baseline_cost_usd: float
    cache: str | None = None  # "exact" | "semantic" | None
    attempts: list[Attempt] = field(default_factory=list)
    latency_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.completion is not None

    def summary(self) -> dict[str, Any]:
        return {
            "cache": self.cache,
            "served_by": self.completion.model if self.completion else None,
            "cost_usd": round(self.cost_usd, 8),
            "baseline_cost_usd": round(self.baseline_cost_usd, 8),
            "attempts": [asdict(a) for a in self.attempts],
            "latency_ms": round(self.latency_ms, 1),
        }


class AllTiersFailed(Exception):
    def __init__(self, result: RouteResult):
        super().__init__("all tiers failed: " + "; ".join(a.outcome for a in result.attempts))
        self.result = result


class Router:
    def __init__(self, tiers: list[Tier], *, gates: list[QualityGate] | None = None,
                 exact_cache: ExactCache | None = None, semantic_cache: SemanticCache | None = None,
                 ledger: Ledger | None = None, judge_price: Price | None = None,
                 backoff_base: float = 0.25):
        if not tiers:
            raise ValueError("at least one tier is required")
        self.tiers = tiers
        self.gates = gates if gates is not None else [HeuristicGate()]
        self.exact_cache = exact_cache
        self.semantic_cache = semantic_cache
        self.ledger = ledger or Ledger()
        self.judge_price = judge_price
        self.backoff_base = backoff_base

    @property
    def baseline_tier(self) -> Tier:
        return self.tiers[-1]

    def _baseline(self, c: Completion) -> float:
        return self.baseline_tier.price.cost(c.input_tokens, c.output_tokens)

    async def _call_with_retries(self, tier: Tier, messages: list[Message], params: dict) -> Completion:
        last: ProviderError | None = None
        for attempt in range(tier.max_retries + 1):
            try:
                return await tier.provider.complete(messages, tier.model, **params)
            except ProviderError as e:
                last = e
                if not e.retryable or attempt == tier.max_retries:
                    break
                delay = self.backoff_base * (2 ** attempt) * (0.5 + random.random())
                await asyncio.sleep(delay)
        assert last is not None
        raise last

    async def _gate(self, messages: list[Message], c: Completion, params: dict) -> tuple[bool, str, float]:
        extra_cost = 0.0
        for gate in self.gates:
            verdict = await gate.check(messages, c, params)
            if isinstance(gate, JudgeGate) and self.judge_price:
                extra_cost += self.judge_price.cost(*gate.last_cost_tokens)
            if not verdict.ok:
                return False, verdict.reason, extra_cost
        return True, "", extra_cost

    def _start_index(self, params: dict) -> int:
        """Callers can skip cheap tiers with ``x_min_tier`` (name or index)."""
        hint = params.pop("x_min_tier", None)
        if hint is None:
            return 0
        if isinstance(hint, int):
            return max(0, min(hint, len(self.tiers) - 1))
        for i, t in enumerate(self.tiers):
            if t.name == hint:
                return i
        return 0

    async def chat(self, messages: list[Message], **params: Any) -> RouteResult:
        started = time.perf_counter()
        params = dict(params)
        use_cache = params.pop("x_cache", True)
        start = self._start_index(params)
        key = cache_key(messages, params)

        if use_cache and self.exact_cache and (hit := self.exact_cache.get(key)):
            return self._finish(RouteResult(Completion(**hit["completion"]), 0.0, hit["baseline"],
                                            cache="exact"), started)
        if use_cache and self.semantic_cache and (sem_hit := self.semantic_cache.get(messages)):
            hit, _score = sem_hit
            return self._finish(RouteResult(Completion(**hit["completion"]), 0.0, hit["baseline"],
                                            cache="semantic"), started)

        result = RouteResult(None, 0.0, 0.0)
        candidates = self.tiers[start:]
        for i, tier in enumerate(candidates):
            is_last = i == len(candidates) - 1
            try:
                c = await self._call_with_retries(tier, messages, params)
            except ProviderError as e:
                result.attempts.append(Attempt(tier.name, tier.model, f"error: {e}"))
                continue
            spent = tier.price.cost(c.input_tokens, c.output_tokens)
            result.cost_usd += spent
            ok, reason, judge_cost = (True, "", 0.0) if is_last else await self._gate(messages, c, params)
            result.cost_usd += judge_cost
            if ok:
                result.attempts.append(Attempt(tier.name, tier.model, "accepted", spent + judge_cost))
                result.completion = c
                result.baseline_cost_usd = self._baseline(c)
                break
            result.attempts.append(Attempt(tier.name, tier.model, f"rejected: {reason}", spent + judge_cost))

        if result.completion is None:
            self._finish(result, started)
            raise AllTiersFailed(result)

        if use_cache:
            payload = {"completion": asdict(result.completion), "baseline": result.baseline_cost_usd}
            if self.exact_cache:
                self.exact_cache.put(key, payload)
            if self.semantic_cache:
                self.semantic_cache.put(messages, payload)
        return self._finish(result, started)

    def _finish(self, result: RouteResult, started: float) -> RouteResult:
        result.latency_ms = (time.perf_counter() - started) * 1000
        self.ledger.record(
            final_model=result.completion.model if result.completion else None,
            path=[a.tier for a in result.attempts], cache=result.cache,
            cost=result.cost_usd, baseline=result.baseline_cost_usd,
            latency_ms=result.latency_ms, ok=result.ok)
        return result
