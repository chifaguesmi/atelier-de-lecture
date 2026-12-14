"""Stockage local persistant du corpus (JSON Lines) — source de vérité des index."""
from __future__ import annotations

import threading
from pathlib import Path

from app.config import Settings, get_settings
from app.schemas import Paper


class CorpusStore:
    def __init__(self, settings: Settings | None = None, path: Path | None = None):
        self.s = settings or get_settings()
        self.path = path or self.s.corpus_path
        self._lock = threading.Lock()
        self._cache: dict[str, Paper] | None = None

    def _load(self) -> dict[str, Paper]:
        if self._cache is None:
            self._cache = {}
            if self.path.exists():
                with self.path.open(encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            p = Paper.model_validate_json(line)
                            self._cache[p.paper_id] = p
        return self._cache

    def all(self) -> list[Paper]:
        return list(self._load().values())

    def get(self, paper_id: str) -> Paper | None:
        return self._load().get(paper_id)

    def count(self) -> int:
        return len(self._load())

    def upsert(self, papers: list[Paper]) -> tuple[int, int]:
        """Retourne (ajoutés, mis à jour). Idempotent : relancer l'ingestion ne duplique rien."""
        with self._lock:
            data = self._load()
            added = updated = 0
            for p in papers:
                if p.paper_id in data:
                    updated += 1
                else:
                    added += 1
                data[p.paper_id] = p
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as f:
                for p in data.values():
                    f.write(p.model_dump_json() + "\n")
            tmp.replace(self.path)
            return added, updated

    def search(self, q: str = "", category: str | None = None, year_min: int | None = None,
               year_max: int | None = None, limit: int = 50, offset: int = 0) -> tuple[int, list[Paper]]:
        ql = q.lower().strip()
        res = []
        for p in self._load().values():
            if ql and ql not in p.title.lower() and ql not in p.abstract.lower() \
                    and not any(ql in a.lower() for a in p.authors):
                continue
            if category and category not in p.categories:
                continue
            if year_min and p.year < year_min:
                continue
            if year_max and p.year > year_max:
                continue
            res.append(p)
        res.sort(key=lambda p: p.published, reverse=True)
        return len(res), res[offset: offset + limit]
