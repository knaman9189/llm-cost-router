"""LLM Cost Router - cut LLM spend with a cascade of cheap-to-premium models,
quality gates, caching and automatic fallback."""

from .cache import ExactCache, SemanticCache, hashing_embedder
from .ledger import Ledger, Price
from .providers import (AnthropicProvider, Completion, MockProvider, OpenAICompatibleProvider,
                        ProviderError)
from .quality import HeuristicGate, JudgeGate, Verdict
from .router import AllTiersFailed, RouteResult, Router, Tier

__all__ = [
    "AllTiersFailed", "AnthropicProvider", "Completion", "ExactCache", "HeuristicGate",
    "JudgeGate", "Ledger", "MockProvider", "OpenAICompatibleProvider", "Price", "ProviderError",
    "RouteResult", "Router", "SemanticCache", "Tier", "Verdict", "hashing_embedder",
]
__version__ = "0.1.0"
