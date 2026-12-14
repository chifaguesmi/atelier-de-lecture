"""F3 — Index vectoriel Qdrant (embeddings BGE locaux)."""
from __future__ import annotations

import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import Settings, get_settings
from app.embeddings import Embedder, get_embedder
from app.errors import StoreUnavailableError
from app.ingestion.text_prep import truncate_to_tokens
from app.schemas import Candidate, Paper

_NS = uuid.UUID("6f1c2f0e-1b7a-4d58-9f3e-0a5b9a3f1c11")


def point_id(paper_id: str) -> str:
    return str(uuid.uuid5(_NS, paper_id))  # déterministe -> pas de doublons à la réindexation


class VectorStore:
    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None,
                 client: QdrantClient | None = None):
        self.s = settings or get_settings()
        self.embedder = embedder or get_embedder()
        if client is not None:
            self.client = client
        elif self.s.qdrant_url == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(url=self.s.qdrant_url, timeout=30)
        self.collection = self.s.qdrant_collection

    def ping(self) -> dict:
        try:
            cols = [c.name for c in self.client.get_collections().collections]
            return {"ok": True, "collections": cols, "points": self.count() if self.collection in cols else 0}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}

    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                self.collection, vectors_config=VectorParams(size=self.s.embedding_dim, distance=Distance.COSINE))

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection, exact=True).count

    def validate(self) -> dict:
        if not self.client.collection_exists(self.collection):
            return {"ok": False, "reason": "collection absente"}
        info = self.client.get_collection(self.collection)
        size = info.config.params.vectors.size  # type: ignore[union-attr]
        return {"ok": size == self.s.embedding_dim, "dim": size, "points": self.count()}

    def index_papers(self, papers: list[Paper]) -> int:
        self.ensure_collection()
        bs = self.s.embedding_batch_size
        n = 0
        for i in range(0, len(papers), bs):
            batch = papers[i:i + bs]
            vecs = self.embedder.embed_texts([truncate_to_tokens(p.text) for p in batch])
            points = [PointStruct(id=point_id(p.paper_id), vector=v.tolist(), payload={
                "paper_id": p.paper_id, "title": p.title, "abstract": p.abstract, "authors": p.authors,
                "year": p.year, "categories": p.categories}) for p, v in zip(batch, vecs, strict=False)]
            self.client.upsert(self.collection, points=points, wait=True)
            n += len(points)
        return n

    def search(self, query: str, limit: int = 20) -> list[Candidate]:
        if not self.client.collection_exists(self.collection):
            return []
        qv = self.embedder.embed_text(query, is_query=True)
        try:
            res = self.client.query_points(self.collection, query=qv.tolist(), limit=limit,
                                           with_payload=True).points
        except Exception as exc:
            raise StoreUnavailableError(f"Qdrant indisponible: {exc}") from exc
        out = []
        for rank, pt in enumerate(res, 1):
            pl = pt.payload or {}
            out.append(Candidate(paper_id=pl["paper_id"], title=pl.get("title", ""), abstract=pl.get("abstract", ""),
                                 authors=pl.get("authors", []), year=pl.get("year", 0),
                                 categories=pl.get("categories", []), dense_rank=rank,
                                 dense_score=float(pt.score), score=float(pt.score)))
        return out
