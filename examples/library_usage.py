"""Use the router in-process as a Python library (no server)."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_router import ExactCache, HeuristicGate, MockProvider, Price, Router, Tier  # noqa: E402

router = Router(
    tiers=[
        Tier("small", MockProvider("small", skill=0.4), "small-model", Price(0.15, 0.60)),
        Tier("premium", MockProvider("premium", skill=1.0), "premium-model", Price(5.0, 15.0)),
    ],
    gates=[HeuristicGate()],
    exact_cache=ExactCache(),
)


async def main() -> None:
    for prompt in ["Classify this ticket as billing or bug [difficulty=0.2]",
                   "Design a multi-region failover plan [difficulty=0.9]",
                   "Classify this ticket as billing or bug [difficulty=0.2]"]:
        r = await router.chat([{"role": "user", "content": prompt}])
        print(f"{r.summary()['served_by'] or 'cache'}  cache={r.cache}  "
              f"cost=${r.cost_usd:.6f}  path={[a.tier for a in r.attempts]}")
    print(router.ledger.stats())


asyncio.run(main())
