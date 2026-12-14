import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Configuration de test : AUCUN téléchargement de modèle, AUCUN service externe.
os.environ.update({"EMBEDDING_BACKEND": "hash", "RERANKER_BACKEND": "lexical", "QDRANT_URL": ":memory:",
                   "GRAPH_BACKEND": "memory", "OLLAMA_BASE_URL": "http://ollama.local:11434"})

from app.config import Settings
from app.embeddings import Embedder
from app.graph.memory_store import MemoryGraphStore
from app.indexes.bm25_index import BM25Index
from app.indexes.vector_store import VectorStore
from app.ingestion.corpus_store import CorpusStore
from app.ingestion.pipeline import build_indexes
from app.ingestion.text_prep import prepare_paper
from app.llm.ollama_client import OllamaClient
from app.retrieval.reranker import Reranker
from app.schemas import Paper
from app.services import build_services
from app.tracing.tracer import TraceStore

from tests.fake_ollama import FakeOllama

# Corpus SYNTHÉTIQUE de test (identifiants fictifs 2401.0000x) — pas de vrais articles.
RAW = [
    ("2401.00001", "Retrieval augmented generation for knowledge intensive language tasks",
     "We study retrieval augmented generation where a language model conditions on retrieved passages. Dense retrieval improves answer accuracy on open domain questions benchmark alpha. The approach reduces hallucination in generation.",
     ["Ana Lopez", "Bo Chen"], ["cs.CL"], 2020),
    ("2401.00002", "Hybrid search with BM25 and dense retrieval fusion",
     "Hybrid search combines lexical BM25 scores with dense retrieval rankings using reciprocal rank fusion. Dense retrieval improves recall on open domain questions benchmark alpha. Fusion is robust for rare technical terms.",
     ["Ana Lopez", "Cem Aydin"], ["cs.IR"], 2021),
    ("2401.00003", "Limits of dense retrieval in open domain benchmark alpha",
     "We find that dense retrieval hurts recall on open domain questions benchmark alpha when queries contain rare entities. Lexical matching degrades less than embeddings. Retrieval quality drops for acronyms.",
     ["Dee Park"], ["cs.IR"], 2022),
    ("2401.00004", "Knowledge graphs for multi hop question answering",
     "Knowledge graphs connect papers authors and citations to support multi hop question answering. Graph neighborhoods provide context that vector similarity misses. Graph retrieval improves multi hop answer accuracy.",
     ["Eli Novak", "Ana Lopez"], ["cs.AI", "cs.CL"], 2023),
    ("2401.00005", "GraphRAG query focused summarization with community detection",
     "GraphRAG builds an entity graph and community summaries for global questions over a corpus. Graph retrieval improves comprehensiveness of generated answers. The method costs more indexing time.",
     ["Eli Novak", "Fay Zhou"], ["cs.CL"], 2024),
    ("2401.00006", "XYZNET: a compact neural ranker for scientific search",
     "XYZNET is a compact neural ranker trained for scientific search. XYZNET outperforms bi-encoders on citation recommendation. The ranker uses cross attention over title and abstract.",
     ["Gus Rao"], ["cs.IR"], 2022),
    ("2401.00007", "Hallucination detection in generated scientific text",
     "We detect hallucination in generated scientific text by checking each claim against source documents. Claim level verification reduces hallucination in language model outputs. Natural language inference is used as a verifier.",
     ["Hana Sato", "Bo Chen"], ["cs.CL"], 2023),
    ("2401.00008", "Reranking with cross encoders for passage retrieval",
     "Cross encoder reranking improves precision of passage retrieval by jointly encoding query and passage. Reranking only the top candidates keeps latency low. The reranker improves ranking quality over dense retrieval.",
     ["Ivo Petrov"], ["cs.IR"], 2021),
    ("2401.00009", "Multi agent planning for language model workflows",
     "Language model agents plan decompose and verify tasks in multi step workflows. Planning improves reliability of agents on long tasks. Verification agents reduce errors in generated plans.",
     ["Jun Wu", "Eli Novak"], ["cs.AI"], 2024),
    ("2401.00010", "Evaluating retrieval systems with nDCG and MRR",
     "We discuss evaluation metrics for retrieval systems including nDCG and MRR. Metrics should be reported with confidence intervals. Evaluation of dense retrieval requires annotated relevance judgments.",
     ["Kim Lee"], ["cs.IR"], 2020),
]
CITES = {"2401.00002": ["2401.00001"], "2401.00004": ["2401.00001", "2401.00002"], "2401.00005": ["2401.00004"],
         "2401.00007": ["2401.00001"], "2401.00008": ["2401.00002"]}


def make_papers() -> list[Paper]:
    out = []
    for pid, title, ab, authors, cats, year in RAW:
        p = Paper(paper_id=pid, title=title, abstract=ab, authors=authors, categories=cats, year=year,
                  published=f"{year}-01-01", abs_url=f"https://arxiv.org/abs/{pid}", cited_ids=CITES.get(pid, []))
        out.append(prepare_paper(p))
    return out


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path, embedding_backend="hash", reranker_backend="lexical", qdrant_url=":memory:",
                    graph_backend="memory", ollama_base_url="http://ollama.local:11434", llm_max_retries=0,
                    llm_fallback_models="llama3.1:8b-instruct-q4_K_M", top_k=4)


@pytest.fixture
def fake():
    return FakeOllama()


@pytest.fixture
def svc(settings, fake):
    emb = Embedder(settings)
    return build_services(settings, llm=OllamaClient(settings, transport=fake.transport()), embedder=emb,
                          vector=VectorStore(settings, emb), bm25=BM25Index(settings), reranker=Reranker(settings),
                          graph=MemoryGraphStore(), corpus=CorpusStore(settings), traces=TraceStore(settings))


@pytest.fixture
def loaded(svc):
    papers = make_papers()
    svc.corpus.upsert(papers)
    build_indexes(svc.corpus, svc.vector, svc.bm25, svc.graph)
    return svc
