# LLM Cost Router

**Cut your LLM API bill without making answers worse.** It's a drop-in, OpenAI-compatible proxy. Every request goes to the cheapest model that can handle it, and only escalates to a premium model when a quality gate says the cheap answer isn't good enough. Exact and semantic caching, retries with backoff, and automatic provider fallback are built in. Every request's real cost is logged next to what it would have cost on the premium model, so savings are measured rather than guessed.

```
Simulated benchmark (400 requests, offline, reproducible)
Premium-only cost:      $0.2646
Cascade + cache cost:   $0.0485
Saved:                  81.7%
Unanswered requests:    0
```

> I used this pattern in production on a company-enrichment pipeline: a cost-tiered multi-provider cascade with caching cut per-lookup cost by about **82% ($0.34 → $0.06)**. This repo is a clean, generic, open-source version of that idea for LLM calls.

---

## Why

Most AI features send every request to the most capable (and most expensive) model. Real traffic is mostly easy: classification, extraction, short summaries, FAQ-style answers. A small model handles these fine. You only need the premium model for the hard tail, so you can pay premium prices only for that tail.

## How it works

```mermaid
flowchart LR
    A[Request] --> B{Exact cache}
    B -- hit, $0 --> Z[Response]
    B -- miss --> C{Semantic cache}
    C -- hit, $0 --> Z
    C -- miss --> D[Tier 1: cheap model]
    D --> E{Quality gate}
    E -- pass --> Z
    E -- fail --> F[Tier 2: mid model]
    F --> G{Quality gate}
    G -- pass --> Z
    G -- fail --> H[Premium model<br/>always accepted]
    H --> Z
    D -. 429 / 5xx / timeout .-> R[Retry with backoff<br/>then next tier]
    R -.-> F
    Z --> L[(Cost ledger<br/>actual vs premium-only)]
```

| Piece | What it does |
|---|---|
| **Cascade** (`router.py`) | Tries tiers from cheapest to most expensive. Callers can skip cheap tiers for sensitive requests with `x_min_tier`. |
| **Quality gates** (`quality.py`) | `HeuristicGate` is free: it catches empty answers, hedging or refusals, and invalid JSON when JSON was requested. `JudgeGate` is optional: an LLM-as-judge scores the answer from 1 to 10 and escalates below a threshold. |
| **Caching** (`cache.py`) | An exact cache on normalized prompts, plus a semantic cache that matches near-duplicates by embedding similarity. Both run on SQLite, so there's no extra infrastructure. You can plug in a real embedding model. |
| **Resilience** | Retries only what's worth retrying (429/5xx/timeouts, not 401s), then falls back to the next provider. |
| **Ledger + dashboard** (`ledger.py`, `/`) | Tracks spend, premium-only baseline, savings %, cache hits, escalations and which model served each request. |
| **Providers** (`providers.py`) | OpenAI and any OpenAI-compatible API (Gemini, Groq, Together, Ollama, vLLM, …), Anthropic, and a deterministic mock for tests. |

## Quick start (runs offline, no API keys)

```bash
git clone <this repo> && cd llm-cost-router
pip install -e ".[dev]"

pytest                       # 12 tests
python bench/run_bench.py    # reproduce the numbers above
uvicorn llm_router.server:create_app --factory --port 8000
# open http://localhost:8000 for the live savings dashboard
```

Send a request:

```bash
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "auto",
  "messages": [{"role": "user", "content": "Summarise this refund ticket [difficulty=0.2]"}]
}' | jq .x_router
```

```json
{
  "cache": null,
  "served_by": "small-model",
  "cost_usd": 1.7e-05,
  "baseline_cost_usd": 0.000395,
  "attempts": [{ "tier": "small", "model": "small-model", "outcome": "accepted", "cost_usd": 1.7e-05 }],
  "latency_ms": 0.4
}
```

## Use with real providers

```bash
cp config.example.yaml config.yaml      # set your models + current prices
export OPENAI_API_KEY=... GEMINI_API_KEY=... ANTHROPIC_API_KEY=...
uvicorn llm_router.server:create_app --factory --port 8000
```

Existing code needs only a new `base_url`:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
client.chat.completions.create(model="auto", messages=[...])
```

Or use it in-process as a library (see `examples/library_usage.py`):

```python
router = Router(tiers=[Tier("small", ...), Tier("premium", ...)], gates=[HeuristicGate()],
                exact_cache=ExactCache())
result = await router.chat(messages)
```

Per-request controls (extra body fields):

| Field | Effect |
|---|---|
| `x_min_tier: "premium"` | Skip cheaper tiers (for example legal or medical text, or VIP customers). |
| `x_cache: false` | Bypass the caches for this request. |

## About the benchmark

`bench/run_bench.py` uses mock providers so anyone can reproduce it in seconds. The traffic mix is 60% easy, 25% medium and 15% hard requests, with about 25% repeated prompts. The per-token prices are placeholders. **Your savings depend on your traffic.** The honest way to know is to replay a sample of your own logs through the router and read `/stats`.

## Design choices and trade-offs

- **The last tier is always accepted.** This guarantees an answer and avoids escalation loops.
- **Rejected attempts are counted as cost.** Escalation isn't free, and the ledger shows it. If many requests escalate, tighten the routing or start at a higher tier for that route.
- **The semantic cache threshold is conservative (0.97).** A wrong cached answer costs more than a cache miss.
- **The judge fails open.** If the judge model is down, the answer passes instead of blocking the request.
- **SQLite by default.** Swap in Postgres or Redis behind the same interfaces when you scale horizontally.

## Roadmap

- [ ] Streaming responses
- [ ] Learned router: a small classifier predicts the right starting tier from the prompt
- [ ] Real embedding model for the semantic cache (OpenAI or Gemini embeddings, pgvector)
- [ ] Per-route / per-customer budgets and alerts
- [ ] Prometheus metrics

## Need this for your product?

I'm Naman Kaushik, a backend and applied-AI engineer with 15 years of experience building production RAG, semantic search, LLM-as-judge pipelines and multi-provider LLM systems. I help startups cut LLM spend and make AI features reliable.

**→ [namankaushik.me](https://namankaushik.me)**

## License

MIT
