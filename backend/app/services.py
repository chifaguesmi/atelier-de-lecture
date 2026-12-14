"""Conteneur de dépendances (injection) — assemble tous les composants locaux."""
from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings, get_settings
from app.embeddings import Embedder, get_embedder
from app.graph import get_graph_store
from app.graph.base import GraphStore
from app.indexes.bm25_index import BM25Index
from app.indexes.vector_store import VectorStore
from app.ingestion.corpus_store import CorpusStore
from app.llm.ollama_client import OllamaClient
from app.retrieval.hybrid import Retriever
from app.retrieval.reranker import Reranker, get_reranker
from app.tracing.tracer import TraceStore


@dataclass
class Services:
    settings: Settings
    llm: OllamaClient
    embedder: Embedder
    vector: VectorStore
    bm25: BM25Index
    reranker: Reranker
    retriever: Retriever
    graph: GraphStore
    corpus: CorpusStore
    traces: TraceStore


def build_services(settings: Settings | None = None, **overrides) -> Services:
    s = settings or get_settings()
    embedder = overrides.get("embedder") or get_embedder()
    llm = overrides.get("llm") or OllamaClient(s)
    vector = overrides.get("vector") or VectorStore(s, embedder)
    bm25 = overrides.get("bm25") or BM25Index(s)
    if not bm25.ids:
        bm25.load()
    reranker = overrides.get("reranker") or get_reranker()
    graph = overrides.get("graph") or get_graph_store()
    corpus = overrides.get("corpus") or CorpusStore(s)
    traces = overrides.get("traces") or TraceStore(s)
    return Services(s, llm, embedder, vector, bm25, reranker, Retriever(vector, bm25, reranker, s),
                    graph, corpus, traces)
