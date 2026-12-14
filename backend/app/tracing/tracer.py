"""F15 — Traçabilité : un identifiant par requête, événements JSON persistés localement."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.logging_utils import new_id


class Trace:
    def __init__(self, question: str, config: str, trace_id: str | None = None):
        self.trace_id = trace_id or new_id()
        self.started = time.time()
        self.t0 = time.perf_counter()
        self.question, self.config = question, config
        self.events: list[dict[str, Any]] = []
        self.errors: list[str] = []

    def event(self, node: str, kind: str, data: Any = None, duration_ms: int | None = None) -> None:
        self.events.append({"t_ms": int((time.perf_counter() - self.t0) * 1000), "node": node, "kind": kind,
                            "duration_ms": duration_ms, "data": data})

    def error(self, node: str, message: str) -> None:
        self.errors.append(f"{node}: {message}")
        self.event(node, "error", {"message": message})

    def to_dict(self, final: dict | None = None) -> dict:
        return {"trace_id": self.trace_id, "question": self.question, "config": self.config,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.started)),
                "duration_ms": int((time.perf_counter() - self.t0) * 1000),
                "errors": self.errors, "events": self.events, "final": final}


class TraceStore:
    def __init__(self, settings: Settings | None = None, directory: Path | None = None):
        self.dir = directory or (settings or get_settings()).traces_dir
        self._lock = threading.Lock()

    def save(self, trace: Trace, final: dict | None = None) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"{trace.trace_id}.json"
        data = trace.to_dict(final)
        with self._lock:
            path.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
            with (self.dir / "index.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"trace_id": trace.trace_id, "question": trace.question,
                                    "config": trace.config, "started_at": data["started_at"],
                                    "duration_ms": data["duration_ms"], "n_errors": len(trace.errors),
                                    "non_answer": (final or {}).get("non_answer")}, ensure_ascii=False) + "\n")
        return path

    def get(self, trace_id: str) -> dict | None:
        if not trace_id.isalnum():  # protection contre le path traversal
            return None
        path = self.dir / f"{trace_id}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def list(self, limit: int = 50) -> list[dict]:
        idx = self.dir / "index.jsonl"
        if not idx.exists():
            return []
        rows = [json.loads(line) for line in idx.read_text(encoding="utf-8").splitlines() if line.strip()]
        return rows[-limit:][::-1]
