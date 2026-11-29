"""Cost ledger: every request is recorded with its real cost and a baseline cost
(what it would have cost sent straight to the premium model), so savings are measured,
not guessed."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass


@dataclass
class Price:
    input_per_mtok: float   # USD per 1M input tokens
    output_per_mtok: float  # USD per 1M output tokens

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1_000_000


class Ledger:
    def __init__(self, path: str = ":memory:"):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, ts REAL, "
                "final_model TEXT, path TEXT, cache TEXT, cost REAL, baseline REAL, "
                "latency_ms REAL, ok INTEGER)")

    def record(self, *, final_model: str | None, path: list[str], cache: str | None,
               cost: float, baseline: float, latency_ms: float, ok: bool) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO requests (ts, final_model, path, cache, cost, baseline, latency_ms, ok) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (time.time(), final_model, json.dumps(path), cache, cost, baseline, latency_ms, int(ok)))
            self._conn.commit()

    def stats(self) -> dict:
        with self._lock:
            n, cost, base, lat, ok = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(cost),0), COALESCE(SUM(baseline),0), "
                "COALESCE(AVG(latency_ms),0), COALESCE(SUM(ok),0) FROM requests").fetchone()
            by_model = dict(self._conn.execute(
                "SELECT COALESCE(final_model,'(failed)'), COUNT(*) FROM requests "
                "WHERE cache IS NULL GROUP BY final_model").fetchall())
            by_cache = dict(self._conn.execute(
                "SELECT cache, COUNT(*) FROM requests WHERE cache IS NOT NULL GROUP BY cache").fetchall())
            escalated = self._conn.execute(
                "SELECT COUNT(*) FROM requests WHERE json_array_length(path) > 1").fetchone()[0]
        return {
            "requests": n,
            "succeeded": ok,
            "cost_usd": round(cost, 6),
            "baseline_cost_usd": round(base, 6),
            "saved_usd": round(base - cost, 6),
            "savings_pct": round(100 * (base - cost) / base, 1) if base else 0.0,
            "avg_latency_ms": round(lat, 1),
            "served_by_model": by_model,
            "cache_hits": by_cache,
            "escalated_requests": escalated,
        }
