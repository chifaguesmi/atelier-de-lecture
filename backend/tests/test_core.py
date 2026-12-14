"""Tests unitaires : texte, RRF, BM25, Qdrant, graphe, métriques, découpage des affirmations."""
import math

import pytest
from app.agents.common import (
    extract_citations,
    quote_in_source,
    split_claims,
    strip_citations,
)
from app.evaluation import metrics as M
from app.indexes.bm25_index import BM25Index, tokenize
from app.ingestion.text_prep import (
    deduplicate,
    normalize_arxiv_id,
    normalize_text,
    prepare_paper,
    truncate_to_tokens,
    validate_paper,
)
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.schemas import Candidate, Paper

from tests.conftest import make_papers


def test_normalization_and_ids():
    assert normalize_text("a \n  b\n\nc") == "a b c"
    assert normalize_arxiv_id("http://arxiv.org/abs/2005.11401v3") == "2005.11401"
    p = prepare_paper(Paper(paper_id="2005.11401v2", title="T  itle\nX", abstract="y " * 40, authors=["A", "A", "B"]))
    assert p.paper_id == "2005.11401" and p.authors == ["A", "B"] and p.text.startswith("T itle X.")
    assert validate_paper(Paper(paper_id="1", title="x", abstract="y"))  # trop court
    assert len(truncate_to_tokens("word " * 1000, 100).split()) < 100


def test_deduplicate_by_id_and_title():
    ps = make_papers()
    dup = ps[0].model_copy(update={"paper_id": "2401.99999"})
    assert len(deduplicate(ps + [ps[0], dup])) == len(ps)


def test_rrf_formula():
    a = [Candidate(paper_id="x", dense_rank=1), Candidate(paper_id="y", dense_rank=2)]
    b = [Candidate(paper_id="y", bm25_rank=1), Candidate(paper_id="z", bm25_rank=2)]
    fused = reciprocal_rank_fusion([a, b], k=60)
    scores = {c.paper_id: c.score for c in fused}
    assert scores["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["x"] == pytest.approx(1 / 61) and scores["z"] == pytest.approx(1 / 62)
    assert fused[0].paper_id == "y"
    assert [c.paper_id for c in fused][:1] == ["y"]


def test_bm25_exact_keyword_and_persistence(settings):
    idx = BM25Index(settings)
    idx.build(make_papers())
    res = idx.search("XYZNET")
    assert res and res[0].paper_id == "2401.00006"
    idx2 = BM25Index(settings)
    assert idx2.load() and idx2.search("XYZNET")[0].paper_id == "2401.00006"
    assert idx2.in_sync({p.paper_id for p in make_papers()})
    assert tokenize("The Embeddings of RAG-based models") == ["embedding", "rag-based", "model"]


def test_vector_store_idempotent(svc):
    papers = make_papers()
    svc.vector.index_papers(papers)
    svc.vector.index_papers(papers)  # réindexation : pas de doublons
    assert svc.vector.count() == len(papers)
    assert svc.vector.validate()["ok"] and svc.vector.validate()["dim"] == 768
    hits = svc.vector.search("dense retrieval open domain", 3)
    assert hits and hits[0].dense_rank == 1


def test_graph_context_and_dedup(svc):
    g = svc.graph
    papers = make_papers()
    g.upsert_papers(papers)
    g.upsert_papers(papers)
    pairs = [(p.paper_id, c) for p in papers for c in p.cited_ids]
    assert g.add_citations(pairs) == len(pairs)
    assert g.add_citations(pairs) == 0  # pas de doublons d'arêtes
    st = g.stats()
    assert st["nodes"]["Paper"] == len(papers) and st["relationships"]["CITES"] == len(pairs)
    ctx = g.get_context(["2401.00001", "2401.00002", "2401.00004"])
    assert any(s["author"] == "Ana Lopez" and len(s["papers"]) == 3 for s in ctx["shared_authors"])
    assert {"source": "2401.00002", "target": "2401.00001"} in ctx["citations"]
    assert any(r["paper_id"] == "2401.00005" for r in ctx["related_papers"])
    sub = g.subgraph(["2401.00001"])
    assert any(n["highlight"] for n in sub["nodes"]) and {n["type"] for n in sub["nodes"]} >= {"Paper", "Author", "Category"}
    with pytest.raises(ValueError):
        g.add_relation("2401.00001", "2401.00002", "DROP_ALL", {})
    assert g.validate()["ok"]


def test_claim_splitting_and_citations():
    t = ("RAG improves accuracy by 5.2 points [2005.11401]. Lewis et al. report gains [2005.11401, 2312.10997]. "
         "- Shared author [graph, 2401.00001].")
    cl = split_claims(t)
    assert len(cl) == 3
    assert extract_citations(cl[1]) == ["2005.11401", "2312.10997"]
    assert extract_citations(cl[2]) == ["graph", "2401.00001"]
    assert strip_citations(cl[0]) == "RAG improves accuracy by 5.2 points."


def test_quote_check():
    src = "Dense retrieval improves recall on open domain questions."
    assert quote_in_source("Dense retrieval improves recall on open domain", src)
    assert not quote_in_source("Sparse methods always win on every benchmark", src)
    assert not quote_in_source("", src)


def test_metrics():
    ret, rel = ["a", "b", "c", "d"], {"b", "d", "z"}
    assert M.precision_at_k(ret, rel, 4) == 0.5
    assert M.recall_at_k(ret, rel, 4) == pytest.approx(2 / 3)
    assert M.mrr(ret, rel) == 0.5
    assert M.ndcg_at_k(ret, rel, 4) == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) /
                                                      (1 + 1 / math.log2(3) + 1 / math.log2(4)))
    assert M.cohen_kappa(["A", "A", "B", "B"], ["A", "A", "B", "B"]) == 1.0
    assert M.cohen_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"]) == pytest.approx(0.0)
    r = M.prf(["C", "C", "N", "N"], ["C", "N", "C", "N"], "C")
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and r["f1"] == 0.5
    ms = M.mean_std([1.0, 3.0])
    assert ms["mean"] == 2.0 and ms["std"] == 1.0


def test_citation_after_period_stays_with_its_sentence():
    # régression trouvée par le test E2E : « phrase. [id] » perdait sa citation
    cl = split_claims("Dense retrieval helps. [2401.00001] Hybrid search is robust. [2401.00002, graph]\nThird one [2401.00003].")
    assert [extract_citations(c) for c in cl] == [["2401.00001"], ["2401.00002", "graph"], ["2401.00003"]]
    assert strip_citations(cl[0]) == "Dense retrieval helps."


def test_env_inline_comment_is_not_a_value(monkeypatch):
    from app.config import Settings
    monkeypatch.setenv("OPENALEX_MAILTO", '# votre e-mail (recommandé par OpenAlex, "polite pool")')
    assert Settings().openalex_mailto == ""
