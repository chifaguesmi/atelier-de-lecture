"""F6/F7 — Recherche dense, lexicale, fusion RRF et reranking."""
from __future__ import annotations

from app.config import Settings, get_settings
from app.indexes.bm25_index import BM25Index
from app.indexes.vector_store import VectorStore
from app.retrieval.reranker import Reranker
from app.schemas import Candidate


def reciprocal_rank_fusion(rankings: list[list[Candidate]], k: int = 60) -> list[Candidate]:
    """score(d) = Σ 1 / (k + rank(d)) sur chaque liste où d apparaît."""
    fused: dict[str, Candidate] = {}
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, c in enumerate(ranking, 1):
            scores[c.paper_id] = scores.get(c.paper_id, 0.0) + 1.0 / (k + rank)
            if c.paper_id not in fused:
                fused[c.paper_id] = c.model_copy()
            else:
                f = fused[c.paper_id]
                f.dense_rank = f.dense_rank or c.dense_rank
                f.bm25_rank = f.bm25_rank or c.bm25_rank
                f.dense_score = f.dense_score if f.dense_score is not None else c.dense_score
                f.bm25_score = f.bm25_score if f.bm25_score is not None else c.bm25_score
    for pid, c in fused.items():
        c.score = scores[pid]
    return sorted(fused.values(), key=lambda c: c.score, reverse=True)


class Retriever:
    def __init__(self, vector: VectorStore, bm25: BM25Index, reranker: Reranker,
                 settings: Settings | None = None):
        self.s = settings or get_settings()
        self.vector, self.bm25, self.reranker = vector, bm25, reranker

    def vector_only(self, query: str, top_k: int | None = None) -> list[Candidate]:
        """Configuration 1 : recherche dense uniquement."""
        return self.vector.search(query, limit=top_k or self.s.top_k)

    def hybrid(self, query: str, top_k: int | None = None, rerank: bool = True) -> list[Candidate]:
        """Configurations 2-4 : dense + BM25 + RRF + reranking local."""
        top_k = top_k or self.s.top_k
        dense = self.vector.search(query, limit=self.s.dense_candidates)
        lexical = self.bm25.search(query, limit=self.s.bm25_candidates)
        fused = reciprocal_rank_fusion([dense, lexical], k=self.s.rrf_k)
        pool = fused[: self.s.rerank_candidates]
        return self.reranker.rerank(query, pool, top_k) if rerank else pool[:top_k]
