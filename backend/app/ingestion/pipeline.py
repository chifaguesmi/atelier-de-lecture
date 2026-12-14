"""Phase A — orchestre : collecte -> nettoyage -> corpus -> Qdrant -> BM25 -> Neo4j."""
from __future__ import annotations

import logging
import time

from app.config import Settings, get_settings
from app.graph.base import GraphStore
from app.indexes.bm25_index import BM25Index
from app.indexes.vector_store import VectorStore
from app.ingestion.arxiv_client import collect_papers
from app.ingestion.corpus_store import CorpusStore
from app.ingestion.openalex import enrich_with_openalex
from app.schemas import IngestRequest

log = logging.getLogger(__name__)


def build_indexes(corpus: CorpusStore, vector: VectorStore, bm25: BM25Index, graph: GraphStore,
                  rebuild_graph: bool = True) -> dict:
    papers = corpus.all()
    out: dict = {"papers": len(papers)}
    out["vectors"] = vector.index_papers(papers)
    out["bm25"] = bm25.build(papers)
    graph.ensure_schema()
    if rebuild_graph:
        graph.upsert_papers(papers)
        known = {p.paper_id for p in papers}
        pairs = [(p.paper_id, c) for p in papers for c in p.cited_ids if c in known]
        out["citations"] = graph.add_citations(pairs)
    out["graph"] = graph.stats()
    out["validation"] = {"vector": vector.validate(), "graph": graph.validate(),
                         "bm25_in_sync": bm25.in_sync({p.paper_id for p in papers})}
    return out


def run_ingestion(req: IngestRequest, corpus: CorpusStore, vector: VectorStore, bm25: BM25Index,
                  graph: GraphStore, settings: Settings | None = None, fetch=None,
                  openalex_client=None) -> dict:
    s = settings or get_settings()
    t0 = time.perf_counter()
    papers, stats = collect_papers(req.query, req.max_results, req.categories, s, fetch=fetch)
    report: dict = {"collection": stats}
    if req.enrich_openalex and papers:
        report["openalex"] = enrich_with_openalex(papers, s, client=openalex_client)
    added, updated = corpus.upsert(papers)
    report["corpus"] = {"added": added, "updated": updated, "total": corpus.count()}
    if corpus.count() == 0:
        report["warning"] = "corpus vide : aucun index construit"
    else:
        report["indexes"] = build_indexes(corpus, vector, bm25, graph, req.rebuild_graph)
    report["duration_s"] = round(time.perf_counter() - t0, 2)
    return report
