"""Configuration centrale (variables d'environnement / fichier .env).

Aucun secret n'est écrit dans le code. Tout est local : Ollama pour le LLM,
BGE pour les embeddings et le reranking, Qdrant, Neo4j.
"""
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # --- Données locales ---
    data_dir: Path = ROOT.parent / "data"

    # --- Ollama (seul fournisseur LLM) ---
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b-instruct"
    llm_fallback_models: str = "llama3.1:8b-instruct-q4_K_M,mistral:7b-instruct"
    llm_model_planner: str = ""
    llm_model_writer: str = ""
    llm_model_verifier: str = ""
    llm_model_judge: str = ""
    llm_model_evaljudge: str = ""  # juge INDÉPENDANT utilisé uniquement par l'évaluation
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 2
    llm_temperature: float = 0.1
    llm_num_ctx: int = 4096
    llm_seed: int = 42

    # --- Embeddings / reranker locaux ---
    embedding_backend: str = "bge"  # "bge" (réel) | "hash" (tests hors ligne uniquement)
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dim: int = 768
    embedding_batch_size: int = 32
    reranker_backend: str = "bge"  # "bge" | "lexical" (tests)
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cpu"  # cpu | cuda | mps
    nli_model: str = ""  # optionnel, ex. "cross-encoder/nli-deberta-v3-small"

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"  # ":memory:" pour les tests
    qdrant_collection: str = "papers"

    # --- Neo4j ---
    graph_backend: str = "neo4j"  # "neo4j" | "memory" (tests)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "changeme123"

    # --- Récupération ---
    dense_candidates: int = 20
    bm25_candidates: int = 20
    rrf_k: int = 60
    rerank_candidates: int = 20
    top_k: int = 5
    graph_expansion: int = 2  # nb. d'articles voisins (graphe) ajoutés comme sources
    min_relevance_score: float = -100.0  # -100 = désactivé. Rejet 'hors périmètre' (configs avec reranker) si meilleur score < seuil ; calibrer avec scripts/calibrate_relevance.py

    # --- Vérification ---
    verification_mode: str = "llm"  # "llm" | "nli" | "similarity"
    grounding_threshold: float = 0.55  # seuil similarité (mode similarity)
    support_threshold: float = 0.6  # score minimal de support (mode llm / nli)
    min_supported_claims: int = 1

    # --- Contradictions ---
    contradiction_min_similarity: float = 0.5
    contradiction_max_pairs: int = 6
    contradiction_min_confidence: float = 0.5

    # --- arXiv / OpenAlex ---
    arxiv_categories: str = "cs.CL,cs.AI,cs.IR"
    arxiv_year_min: int = 2019
    arxiv_year_max: int = 2026
    arxiv_page_size: int = 100
    openalex_mailto: str = ""

    @field_validator("*", mode="before")
    @classmethod
    def _strip_inline_comment(cls, v):
        """Un commentaire en fin de ligne d'un .env (« KEY=   # texte ») ne doit jamais devenir la valeur."""
        if isinstance(v, str) and v.lstrip().startswith("#"):
            return ""
        return v

    # --- API ---
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    @property
    def corpus_path(self) -> Path:
        return self.data_dir / "corpus" / "papers.jsonl"

    @property
    def bm25_path(self) -> Path:
        return self.data_dir / "corpus" / "bm25_index.pkl"

    @property
    def traces_dir(self) -> Path:
        return self.data_dir / "traces"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "evaluation"

    @property
    def fallback_models(self) -> list[str]:
        return [m.strip() for m in self.llm_fallback_models.split(",") if m.strip()]

    def model_for(self, role: str) -> str:
        return getattr(self, f"llm_model_{role}", "") or self.llm_model


@lru_cache
def get_settings() -> Settings:
    return Settings()
