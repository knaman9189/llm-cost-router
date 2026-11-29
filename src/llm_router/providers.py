"""Provider adapters.

Every provider turns a list of chat messages into a ``Completion``. Adapters are
deliberately thin: routing, retries, caching and cost accounting live elsewhere.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

Message = dict[str, str]


@dataclass
class Completion:
    text: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    latency_ms: float = 0.0


class ProviderError(Exception):
    """Raised by a provider. ``retryable`` tells the router whether to retry."""

    def __init__(self, message: str, *, retryable: bool = True, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class Provider(Protocol):
    name: str

    async def complete(self, messages: list[Message], model: str, **params: Any) -> Completion: ...


def _classify_http_error(status: int) -> bool:
    """Return True if an HTTP status is worth retrying."""
    return status == 429 or status >= 500


class OpenAICompatibleProvider:
    """Works with OpenAI and any OpenAI-compatible API (Groq, Together, Ollama, vLLM, ...)."""

    def __init__(self, name: str, base_url: str, api_key_env: str | None = None,
                 timeout: float = 60.0, client: httpx.AsyncClient | None = None):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = os.getenv(api_key_env) if api_key_env else None
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def complete(self, messages: list[Message], model: str, **params: Any) -> Completion:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body = {"model": model, "messages": messages, **params}
        started = time.perf_counter()
        try:
            r = await self._client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
        except httpx.TransportError as e:
            raise ProviderError(f"{self.name}: transport error: {e}") from e
        if r.status_code >= 400:
            raise ProviderError(f"{self.name}: HTTP {r.status_code}: {r.text[:200]}",
                                retryable=_classify_http_error(r.status_code), status=r.status_code)
        data = r.json()
        usage = data.get("usage") or {}
        return Completion(
            text=data["choices"][0]["message"].get("content") or "",
            model=model,
            provider=self.name,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency_ms=(time.perf_counter() - started) * 1000,
        )


class AnthropicProvider:
    """Anthropic Messages API adapter."""

    def __init__(self, name: str = "anthropic", base_url: str = "https://api.anthropic.com",
                 api_key_env: str = "ANTHROPIC_API_KEY", timeout: float = 60.0,
                 client: httpx.AsyncClient | None = None):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = os.getenv(api_key_env)
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def complete(self, messages: list[Message], model: str, **params: Any) -> Completion:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        chat = [m for m in messages if m["role"] != "system"]
        body: dict[str, Any] = {"model": model, "messages": chat,
                                "max_tokens": params.pop("max_tokens", 1024), **params}
        if system:
            body["system"] = system
        headers = {"x-api-key": self.api_key or "", "anthropic-version": "2023-06-01"}
        started = time.perf_counter()
        try:
            r = await self._client.post(f"{self.base_url}/v1/messages", json=body, headers=headers)
        except httpx.TransportError as e:
            raise ProviderError(f"{self.name}: transport error: {e}") from e
        if r.status_code >= 400:
            raise ProviderError(f"{self.name}: HTTP {r.status_code}: {r.text[:200]}",
                                retryable=_classify_http_error(r.status_code), status=r.status_code)
        data = r.json()
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage") or {}
        return Completion(text=text, model=model, provider=self.name,
                          input_tokens=usage.get("input_tokens", 0),
                          output_tokens=usage.get("output_tokens", 0),
                          latency_ms=(time.perf_counter() - started) * 1000)


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token). Good enough for mocks and budgeting."""
    return max(1, len(text) // 4)


class MockProvider:
    """Deterministic offline provider for tests, demos and benchmarks.

    ``skill`` (0-1) controls how hard a prompt the model can answer. Prompts may carry a
    difficulty marker like ``[difficulty=0.8]``; if difficulty > skill the mock returns a
    weak, hedging answer that the quality gate should catch. ``fail_rate`` simulates
    transient 5xx/429 errors.
    """

    def __init__(self, name: str = "mock", skill: float = 1.0, fail_rate: float = 0.0,
                 latency_ms: float = 0.0, seed: int = 7):
        self.name = name
        self.skill = skill
        self.fail_rate = fail_rate
        self.latency_ms = latency_ms
        self._rng = random.Random(seed)
        self.calls = 0

    @staticmethod
    def difficulty(messages: list[Message]) -> float:
        text = messages[-1]["content"] if messages else ""
        marker = "[difficulty="
        if marker in text:
            try:
                return float(text.split(marker, 1)[1].split("]", 1)[0])
            except ValueError:
                pass
        return 0.3

    async def complete(self, messages: list[Message], model: str, **params: Any) -> Completion:
        self.calls += 1
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)
        if self._rng.random() < self.fail_rate:
            raise ProviderError(f"{self.name}: simulated 503", retryable=True, status=503)
        prompt = messages[-1]["content"] if messages else ""
        digest = hashlib.sha1(prompt.encode()).hexdigest()[:8]
        if self.difficulty(messages) > self.skill:
            text = "I'm not sure."
        else:
            text = (f"[{model}] Answer {digest}: here is a complete, specific response to the "
                    f"question, with the reasoning laid out step by step and a clear conclusion.")
        prompt_text = " ".join(m["content"] for m in messages)
        return Completion(text=text, model=model, provider=self.name,
                          input_tokens=estimate_tokens(prompt_text),
                          output_tokens=estimate_tokens(text),
                          latency_ms=self.latency_ms)
