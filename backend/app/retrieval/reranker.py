"""Reranking local par cross-encoder (BAAI/bge-reranker-v2-m3)."""
from __future__ import annotations

import re
import threading

from app.config import Settings, get_settings
from app.schemas import Candidate


class Reranker:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(self.s.reranker_model, device=self.s.device)
        return self._model

    @staticmethod
    def _lexical(query: str, text: str) -> float:  # backend de test uniquement
        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        t = set(re.findall(r"[a-z0-9]+", text.lower()))
        return len(q & t) / (len(q) or 1)

    def rerank(self, query: str, candidates: list[Candidate], top_k: int) -> list[Candidate]:
        if not candidates:
            return []
        texts = [f"{c.title}. {c.abstract}" for c in candidates]
        if self.s.reranker_backend == "lexical":
            scores = [self._lexical(query, t) for t in texts]
        else:
            scores = [float(x) for x in self._load().predict([(query, t) for t in texts])]
        for c, sc in zip(candidates, scores, strict=False):
            c.rerank_score = sc
        return sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)[:top_k]


_reranker: Reranker | None = None


def get_reranker() -> Reranker:
    global _reranker
    if _reranker is None:
        _reranker = Reranker()
    return _reranker
