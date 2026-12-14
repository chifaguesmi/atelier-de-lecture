"""Serveur de TEST (API réelle + corpus synthétique + FAUX Ollama) pour les tests d'intégration du frontend.
N'est PAS une démonstration : les réponses viennent d'un simulateur à règles, pas d'un modèle de langage."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.update({"EMBEDDING_BACKEND": "hash", "RERANKER_BACKEND": "lexical", "QDRANT_URL": ":memory:",
                   "GRAPH_BACKEND": "memory", "OLLAMA_BASE_URL": "http://ollama.local:11434",
                   "CORS_ORIGINS": "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:8765"})

import uvicorn
from app.api.main import create_app
from app.config import Settings
from app.embeddings import Embedder
from app.graph.memory_store import MemoryGraphStore
from app.indexes.bm25_index import BM25Index
from app.indexes.vector_store import VectorStore
from app.ingestion.corpus_store import CorpusStore
from app.ingestion.pipeline import build_indexes
from app.llm.ollama_client import OllamaClient
from app.retrieval.reranker import Reranker
from app.services import build_services
from app.tracing.tracer import TraceStore

from tests.conftest import make_papers
from tests.fake_ollama import FakeOllama


def build_test_app(empty: bool = False):
    tmp = Path(tempfile.mkdtemp(prefix="asd_test_"))
    s = Settings(data_dir=tmp, embedding_backend="hash", reranker_backend="lexical", qdrant_url=":memory:",
                 graph_backend="memory", ollama_base_url="http://ollama.local:11434", llm_max_retries=0, top_k=4)
    emb = Embedder(s)
    fake = FakeOllama()
    svc = build_services(s, llm=OllamaClient(s, transport=fake.transport()), embedder=emb,
                         vector=VectorStore(s, emb), bm25=BM25Index(s), reranker=Reranker(s),
                         graph=MemoryGraphStore(), corpus=CorpusStore(s), traces=TraceStore(s))
    if not empty:
        svc.corpus.upsert(make_papers())
        build_indexes(svc.corpus, svc.vector, svc.bm25, svc.graph)
    return create_app(svc), svc, tmp


if __name__ == "__main__":
    app, svc, tmp = build_test_app(empty="--empty" in sys.argv)
    # jeu d'évaluation synthétique pour l'écran d'évaluation
    from tests.test_api_eval import small_dataset
    (svc.settings.eval_dir).mkdir(parents=True, exist_ok=True)
    (svc.settings.eval_dir / "mvp.json").write_text(small_dataset().model_dump_json())
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8765")), log_level="warning")
