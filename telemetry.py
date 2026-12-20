"""Monotonic Latency Telemetry & p50/p95 Profiler for Greeny."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import threading
import time
from pathlib import Path
from typing import Any

from config import DATA_DIR

TELEMETRY_LOG = DATA_DIR / "telemetry.jsonl"


@dataclass
class TurnMetrics:
    task_id: int
    route: str = ""  # "reflex" | "live_click" | "predicted_click" | "antigravity" | "stop" | "negated"
    transcript: str = ""
    speech_start_ts: float = 0.0
    last_speech_ts: float = 0.0
    endpoint_ts: float = 0.0
    target_ready_ts: float = 0.0
    final_stt_ts: float = 0.0
    action_start_ts: float = 0.0
    action_done_ts: float = 0.0
    predicted_hit: bool = False
    outcome: str = "ok"  # "ok" | "cancelled" | "negated" | "ambiguous" | "error"
    extra: dict[str, Any] = field(default_factory=dict)

    def summary_ms(self) -> dict[str, float | None]:
        def _diff(a: float, b: float) -> float | None:
            if a > 0 and b > 0:
                return round((b - a) * 1000.0, 1)
            return None

        return {
            "vad_ms": _diff(self.last_speech_ts, self.endpoint_ts),
            "stt_residual_ms": _diff(self.endpoint_ts, self.final_stt_ts),
            "target_lead_ms": _diff(self.target_ready_ts, self.last_speech_ts),  # >0 means ready BEFORE speech ended!
            "actuation_ms": _diff(self.action_start_ts, self.action_done_ts),
            "e2e_from_last_speech_ms": _diff(self.last_speech_ts, self.action_done_ts),
            "e2e_from_endpoint_ms": _diff(self.endpoint_ts, self.action_done_ts),
        }


class TelemetryRecorder:
    """Thread-safe recorder logging per-turn latency breakdowns and live p50/p95 stats."""

    def __init__(self, log_path: Path = TELEMETRY_LOG) -> None:
        self.log_path = log_path
        self._lock = threading.Lock()
        self._recent: list[dict[str, Any]] = []

    def record(self, metrics: TurnMetrics) -> dict[str, float | None]:
        summary = metrics.summary_ms()
        entry = {
            "ts": time.time(),
            "task_id": metrics.task_id,
            "route": metrics.route,
            "outcome": metrics.outcome,
            "predicted_hit": metrics.predicted_hit,
            "transcript": metrics.transcript[:80],
            **summary,
        }
        with self._lock:
            self._recent.append(entry)
            self._recent = self._recent[-200:]
            try:
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception:
                pass
        return summary

    def percentiles(self, route_filter: str | None = None) -> dict[str, float]:
        with self._lock:
            vals = [
                r["e2e_from_last_speech_ms"]
                for r in self._recent
                if r.get("outcome") == "ok"
                and r.get("e2e_from_last_speech_ms") is not None
                and (route_filter is None or r.get("route") == route_filter)
            ]
        if not vals:
            return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0}
        vals.sort()
        n = len(vals)
        p50 = vals[int(0.50 * (n - 1))]
        p95 = vals[int(0.95 * (n - 1))]
        return {"count": n, "p50_ms": round(p50, 1), "p95_ms": round(p95, 1)}
