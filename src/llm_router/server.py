"""OpenAI-compatible HTTP server.

Point any OpenAI SDK at ``http://localhost:8000/v1`` and it goes through the router -
no application code changes.
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict

from .router import AllTiersFailed, Router


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    messages: list[dict[str, Any]]
    model: str | None = None  # ignored: the router picks the model


DASHBOARD = """<!doctype html><html><head><meta charset="utf-8"><title>LLM Cost Router</title>
<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:40px auto;padding:0 16px;color:#1a1a1a}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.card{border:1px solid #ddd;border-radius:10px;padding:14px}
.n{font-size:26px;font-weight:600}.l{color:#666;font-size:13px}pre{background:#f6f6f6;padding:12px;border-radius:8px}</style>
</head><body><h1>LLM Cost Router</h1><div class="grid" id="g"></div><h3>Detail</h3><pre id="d"></pre>
<script>
async function load(){const s=await (await fetch('stats')).json();
const cards=[['Requests',s.requests],['Spent',`$${s.cost_usd.toFixed(4)}`],
['Premium-only cost',`$${s.baseline_cost_usd.toFixed(4)}`],['Saved',`${s.savings_pct}%`]];
document.getElementById('g').innerHTML=cards.map(([l,n])=>`<div class="card"><div class="n">${n}</div><div class="l">${l}</div></div>`).join('');
document.getElementById('d').textContent=JSON.stringify(s,null,2);}
load();setInterval(load,3000);
</script></body></html>"""


def create_app(router: Router | None = None) -> FastAPI:
    if router is None:
        from .config import load_router
        router = load_router(os.getenv("ROUTER_CONFIG", "config.yaml"))

    app = FastAPI(title="LLM Cost Router", version="0.1.0")
    app.state.router = router

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        """Lets OpenAI SDKs and tools that list models before calling work unchanged."""
        tiers = app.state.router.tiers
        data = [{"id": "auto", "object": "model", "owned_by": "llm-cost-router"}]
        data += [{"id": t.model, "object": "model", "owned_by": t.name} for t in tiers]
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest) -> dict[str, Any]:
        extra = req.model_extra or {}
        if extra.get("stream"):
            # Previously `stream` was silently dropped and clients waited for SSE that never came.
            raise HTTPException(400, detail={"error": "streaming is not supported yet; send stream=false"})
        params = {k: v for k, v in extra.items() if k != "stream"}
        try:
            result = await app.state.router.chat(req.messages, **params)
        except AllTiersFailed as e:
            raise HTTPException(502, detail={"error": str(e), "x_router": e.result.summary()})
        c = result.completion
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": c.model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": c.text}}],
            "usage": {"prompt_tokens": c.input_tokens, "completion_tokens": c.output_tokens,
                      "total_tokens": c.input_tokens + c.output_tokens},
            "x_router": result.summary(),
        }

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        return app.state.router.ledger.stats()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> str:
        return DASHBOARD

    return app
