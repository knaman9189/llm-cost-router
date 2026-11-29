"""Simulated benchmark: cascade routing vs sending everything to the premium model.

Runs fully offline with mock providers, so anyone can reproduce it in seconds:

    python bench/run_bench.py

The workload mimics a typical SaaS AI feature: mostly easy requests, some medium,
a few hard ones, and a share of repeated / near-duplicate prompts. Prices are
illustrative placeholders - edit TIERS to match your providers' current price sheets.
Real savings depend on your traffic mix; run it against a sample of your own logs.
"""

from __future__ import annotations

import asyncio
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_router import (ExactCache, HeuristicGate, MockProvider, Price, Router,  # noqa: E402
                        SemanticCache, Tier)

TIERS = [  # (name, skill, $/1M input, $/1M output) - illustrative only
    ("small", 0.40, 0.15, 0.60),
    ("mid", 0.70, 1.00, 4.00),
    ("premium", 1.00, 5.00, 15.00),
]
MIX = [(0.60, 0.20), (0.25, 0.55), (0.15, 0.85)]  # (share, difficulty)
TOPICS = ["invoice", "refund", "pgvector", "onboarding", "webhook", "pricing", "churn", "sso",
          "rate limit", "export", "dashboard", "migration", "embedding", "retention", "audit log"]
ASKS = ["summarise the ticket about", "draft a reply about", "classify this message about",
        "extract fields from the note on", "explain to a customer the", "write release notes for"]


def workload(n: int = 400, dup_share: float = 0.25, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    prompts: list[str] = []
    for i in range(n):
        if prompts and rng.random() < dup_share:
            base = rng.choice(prompts)
            variant = base.upper() if rng.random() < 0.5 else "  " + base.replace(" ", "  ")
            prompts.append(variant)
            continue
        r, acc, diff = rng.random(), 0.0, MIX[-1][1]
        for share, d in MIX:
            acc += share
            if r < acc:
                diff = d
                break
        prompts.append(f"{rng.choice(ASKS)} {rng.choice(TOPICS)} #{i} for account "
                       f"{rng.randint(1000, 9999)} [difficulty={diff}]")
    return prompts


def build(cascade: bool) -> Router:
    tiers = [Tier(n, MockProvider(n, skill=s), f"{n}-model", Price(i, o))
             for n, s, i, o in TIERS]
    if not cascade:
        return Router(tiers[-1:], gates=[HeuristicGate()])
    return Router(tiers, gates=[HeuristicGate()], exact_cache=ExactCache(),
                  semantic_cache=SemanticCache(threshold=0.97))


async def run(router: Router, prompts: list[str]) -> dict:
    for p in prompts:
        await router.chat([{"role": "user", "content": p}])
    return router.ledger.stats()


async def main() -> None:
    prompts = workload()
    base = await run(build(cascade=False), prompts)
    casc = await run(build(cascade=True), prompts)
    saved = 100 * (base["cost_usd"] - casc["cost_usd"]) / base["cost_usd"]
    print(f"Requests:                 {len(prompts)}")
    print(f"Premium-only cost:        ${base['cost_usd']:.4f}")
    print(f"Cascade + cache cost:     ${casc['cost_usd']:.4f}")
    print(f"Saved:                    {saved:.1f}%")
    print(f"Served by model:          {casc['served_by_model']}")
    print(f"Cache hits:               {casc['cache_hits']}")
    print(f"Escalated requests:       {casc['escalated_requests']}")
    print(f"Unanswered requests:      {casc['requests'] - casc['succeeded']}")


if __name__ == "__main__":
    asyncio.run(main())
