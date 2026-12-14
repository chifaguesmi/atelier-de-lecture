"""Embeddings locaux (BAAI/bge-base-en-v1.5, 768 dimensions) avec cache.

Backend "hash" : uniquement pour les tests hors ligne (aucun téléchargement).
Il n'est JAMAIS utilisé par défaut.
"""
from __future__ import annotations

import hashlib
import re
import threading

import numpy as np

from app.config import Settings, get_settings

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self.dim = self.s.embedding_dim
        self._model = None
        self._lock = threading.Lock()
        self._cache: dict[str, np.ndarray] = {}

    # -- chargement paresseux (téléchargement unique des poids depuis Hugging Face) --
    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.s.embedding_model, device=self.s.device)
        return self._model

    def _hash_embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 20) & 1 else -1.0
            vec[(h >> 8) % self.dim] += 0.5
        n = np.linalg.norm(vec)
        return vec / n if n else vec

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        keys = [("q:" if is_query else "d:") + t for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing:
            todo = [(QUERY_PREFIX + texts[i]) if is_query else texts[i] for i in missing]
            if self.s.embedding_backend == "hash":
                vecs = np.stack([self._hash_embed(t) for t in todo])
            else:
                vecs = self._load().encode(todo, batch_size=self.s.embedding_batch_size,
                                           normalize_embeddings=True, show_progress_bar=False)
            for i, v in zip(missing, vecs, strict=False):
                self._cache[keys[i]] = np.asarray(v, dtype=np.float32)
            if len(self._cache) > 50_000:
                self._cache.clear()
        return np.stack([self._cache[k] for k in keys])

    def embed_text(self, text: str, *, is_query: bool = False) -> np.ndarray:
        return self.embed_texts([text], is_query=is_query)[0]

    def info(self) -> dict:
        return {"backend": self.s.embedding_backend, "model": self.s.embedding_model, "dim": self.dim,
                "loaded": self._model is not None or self.s.embedding_backend == "hash"}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder
