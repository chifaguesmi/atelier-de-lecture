"""Petit gestionnaire de tâches longues (ingestion, évaluation) exécutées dans un thread."""
from __future__ import annotations

import threading
import time
import traceback
from collections.abc import Callable
from typing import Any

from app.logging_utils import new_id


class JobManager:
    def __init__(self):
        self.jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, fn: Callable[[], Any], sync: bool = False) -> dict:
        jid = new_id()
        job = {"job_id": jid, "kind": kind, "status": "running", "started_at": time.time(), "result": None,
               "error": None}
        with self._lock:
            self.jobs[jid] = job

        def run():
            try:
                job["result"] = fn()
                job["status"] = "finished"
            except Exception as exc:  # noqa: BLE001
                job["status"] = "failed"
                job["error"] = f"{type(exc).__name__}: {exc}"
                job["trace"] = traceback.format_exc(limit=5)
            job["finished_at"] = time.time()

        t = threading.Thread(target=run, daemon=True)
        t.start()
        if sync:
            t.join()
        return job

    def get(self, jid: str) -> dict | None:
        return self.jobs.get(jid)

    def list(self) -> list[dict]:
        return sorted(({k: v for k, v in j.items() if k != "trace"} for j in self.jobs.values()),
                      key=lambda j: -j["started_at"])
