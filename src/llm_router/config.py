"""Build a Router from a YAML config file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .cache import ExactCache, SemanticCache
from .ledger import Ledger, Price
from .providers import AnthropicProvider, MockProvider, OpenAICompatibleProvider, Provider
from .quality import HeuristicGate, JudgeGate, QualityGate
from .router import Router, Tier


def _provider(name: str, spec: dict[str, Any]) -> Provider:
    kind = spec.get("type", "openai")
    if kind == "openai":
        return OpenAICompatibleProvider(name, spec.get("base_url", "https://api.openai.com/v1"),
                                        spec.get("api_key_env"), spec.get("timeout", 60))
    if kind == "anthropic":
        return AnthropicProvider(name, spec.get("base_url", "https://api.anthropic.com"),
                                 spec.get("api_key_env", "ANTHROPIC_API_KEY"), spec.get("timeout", 60))
    if kind == "mock":
        return MockProvider(name, skill=spec.get("skill", 1.0), fail_rate=spec.get("fail_rate", 0.0))
    raise ValueError(f"unknown provider type: {kind}")


def _price(spec: dict[str, Any]) -> Price:
    return Price(float(spec["input_per_mtok"]), float(spec["output_per_mtok"]))


def load_router(path: str | Path) -> Router:
    cfg = yaml.safe_load(Path(path).read_text())
    providers = {n: _provider(n, s) for n, s in cfg["providers"].items()}

    tiers = [Tier(name=t["name"], provider=providers[t["provider"]], model=t["model"],
                  price=_price(t["price"]), max_retries=t.get("max_retries", 2))
             for t in cfg["tiers"]]

    gates: list[QualityGate] = []
    qcfg = cfg.get("quality", {})
    if qcfg.get("heuristics", True):
        gates.append(HeuristicGate(min_chars=qcfg.get("min_chars", 20)))
    judge_price = None
    if j := qcfg.get("judge"):
        gates.append(JudgeGate(providers[j["provider"]], j["model"], j.get("threshold", 7)))
        judge_price = _price(j["price"])

    ccfg = cfg.get("cache", {})
    storage = cfg.get("storage", {}).get("sqlite_path", ":memory:")
    exact = ExactCache(storage, ccfg.get("ttl_seconds", 86_400)) if ccfg.get("exact", True) else None
    semantic = (SemanticCache(path=storage, threshold=ccfg.get("semantic_threshold", 0.95),
                              ttl_seconds=ccfg.get("ttl_seconds", 86_400))
                if ccfg.get("semantic", True) else None)

    return Router(tiers, gates=gates, exact_cache=exact, semantic_cache=semantic,
                  ledger=Ledger(storage), judge_price=judge_price)
