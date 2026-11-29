"""Quality gates decide whether a cheap model's answer is good enough to return.

Gates are composable: the router asks each gate in order and escalates to the next
tier on the first failure. Start with ``HeuristicGate`` (free); add ``JudgeGate`` where
quality matters more than a few extra cents.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

from .providers import Completion, Message, Provider

REFUSAL_PATTERNS = [
    r"\bi'?m not sure\b", r"\bi (?:do not|don't) know\b", r"\bas an ai\b",
    r"\bi (?:can(?:no|')t)(?: help| assist| answer)\b", r"\bunable to (?:help|answer)\b",
]


@dataclass
class Verdict:
    ok: bool
    reason: str = ""
    score: float | None = None


class QualityGate(Protocol):
    async def check(self, messages: list[Message], completion: Completion, params: dict) -> Verdict: ...


class HeuristicGate:
    """Free checks: empty/short answers, hedging/refusals, invalid JSON when JSON was asked for."""

    def __init__(self, min_chars: int = 20, refusal_patterns: list[str] | None = None):
        self.min_chars = min_chars
        self._refusal = re.compile("|".join(refusal_patterns or REFUSAL_PATTERNS), re.I)

    async def check(self, messages: list[Message], completion: Completion, params: dict) -> Verdict:
        text = completion.text.strip()
        if len(text) < self.min_chars:
            return Verdict(False, f"too short ({len(text)} chars)")
        if self._refusal.search(text[:300]):
            return Verdict(False, "hedging/refusal detected")
        fmt = params.get("response_format") or {}
        if isinstance(fmt, dict) and fmt.get("type") in {"json_object", "json_schema"}:
            try:
                json.loads(text)
            except ValueError:
                return Verdict(False, "invalid JSON")
        return Verdict(True)


JUDGE_PROMPT = """You are grading an AI assistant's answer.
Question:
{question}

Answer:
{answer}

Score the answer from 1 (useless or wrong) to 10 (complete and correct).
Reply with JSON only: {{"score": <int>, "reason": "<short reason>"}}"""


class JudgeGate:
    """LLM-as-judge: a cheap model scores the answer; below ``threshold`` escalates."""

    def __init__(self, provider: Provider, model: str, threshold: float = 7.0):
        self.provider = provider
        self.model = model
        self.threshold = threshold
        self.last_cost_tokens: tuple[int, int] = (0, 0)

    async def check(self, messages: list[Message], completion: Completion, params: dict) -> Verdict:
        question = messages[-1]["content"] if messages else ""
        prompt = JUDGE_PROMPT.format(question=question[:4000], answer=completion.text[:4000])
        try:
            judged = await self.provider.complete([{"role": "user", "content": prompt}],
                                                  self.model, temperature=0)
            self.last_cost_tokens = (judged.input_tokens, judged.output_tokens)
            match = re.search(r"\{.*\}", judged.text, re.S)
            data: dict[str, Any] = json.loads(match.group(0)) if match else {}
            score = float(data.get("score", 0))
        except Exception as e:  # a broken judge should never block an answer
            return Verdict(True, f"judge unavailable: {e}")
        return Verdict(score >= self.threshold, str(data.get("reason", "")), score)
