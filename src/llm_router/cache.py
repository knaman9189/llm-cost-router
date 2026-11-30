"""Exact and semantic response caches backed by SQLite (zero infrastructure)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from typing import Callable, Sequence

from .providers import Message

Embedder = Callable[[str], Sequence[float]]


def content_text(content) -> str:
    """Message content as plain text. OpenAI clients may send a list of parts or None."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in content if isinstance(p, dict))


def _normalize(messages: list[Message]) -> str:
    return json.dumps([{"role": m["role"], "content": " ".join(content_text(m.get("content")).split()).lower()}
                       for m in messages], sort_keys=True)


def cache_key(messages: list[Message], params: dict) -> str:
    relevant = {k: params[k] for k in sorted(params) if k in {"temperature", "response_format", "tools"}}
    raw = _normalize(messages) + json.dumps(relevant, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


class _SQLiteStore:
    def __init__(self, path: str):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()


class ExactCache(_SQLiteStore):
    """Returns a stored answer when the normalized prompt matches exactly."""

    def __init__(self, path: str = ":memory:", ttl_seconds: int = 86_400):
        super().__init__(path)
        self.ttl = ttl_seconds
        with self._lock:
            self._conn.execute("CREATE TABLE IF NOT EXISTS exact (k TEXT PRIMARY KEY, v TEXT, ts REAL)")

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT v, ts FROM exact WHERE k=?", (key,)).fetchone()
        if not row or time.time() - row[1] > self.ttl:
            return None
        return json.loads(row[0])

    def put(self, key: str, value: dict) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO exact VALUES (?,?,?)",
                               (key, json.dumps(value), time.time()))
            self._conn.commit()


def hashing_embedder(dim: int = 512) -> Embedder:
    """Offline bag-of-words embedder using the hashing trick.

    Good for catching near-duplicate prompts (reordered words, punctuation, casing).
    Swap in a real embedding model for paraphrase-level matching.
    """

    def embed(text: str) -> list[float]:
        vec = [0.0] * dim
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % dim] += 1.0 if (h >> 1) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    return embed


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # inputs are L2-normalized


class SemanticCache(_SQLiteStore):
    """Returns a stored answer when a new prompt is close enough to an old one."""

    def __init__(self, embedder: Embedder | None = None, path: str = ":memory:",
                 threshold: float = 0.95, max_entries: int = 5_000, ttl_seconds: int = 86_400):
        super().__init__(path)
        self.embed = embedder or hashing_embedder()
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl = ttl_seconds
        with self._lock:
            self._conn.execute("CREATE TABLE IF NOT EXISTS sem (id INTEGER PRIMARY KEY, "
                               "vec TEXT, v TEXT, ts REAL)")

    @staticmethod
    def _text(messages: list[Message]) -> str:
        return " ".join(content_text(m.get("content")) for m in messages if m["role"] != "assistant")

    def get(self, messages: list[Message]) -> tuple[dict, float] | None:
        q = self.embed(self._text(messages))
        cutoff = time.time() - self.ttl
        with self._lock:
            rows = self._conn.execute("SELECT vec, v FROM sem WHERE ts > ? ORDER BY id DESC LIMIT ?",
                                      (cutoff, self.max_entries)).fetchall()
        best, best_score = None, 0.0
        for vec, v in rows:
            score = _cosine(q, json.loads(vec))
            if score > best_score:
                best, best_score = v, score
        if best is not None and best_score >= self.threshold:
            return json.loads(best), best_score
        return None

    def put(self, messages: list[Message], value: dict) -> None:
        vec = self.embed(self._text(messages))
        with self._lock:
            self._conn.execute("INSERT INTO sem (vec, v, ts) VALUES (?,?,?)",
                               (json.dumps(list(vec)), json.dumps(value), time.time()))
            self._conn.execute("DELETE FROM sem WHERE id NOT IN "
                               "(SELECT id FROM sem ORDER BY id DESC LIMIT ?)", (self.max_entries,))
            self._conn.commit()
