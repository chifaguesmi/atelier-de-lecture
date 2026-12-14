"""Schémas Pydantic partagés (données métier + requêtes/réponses API)."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class RagConfig(str, Enum):
    VECTOR = "vector_rag"
    HYBRID = "hybrid_rag"
    GRAPH = "graph_rag"
    AGENTIC = "agentic_graph_rag"


class Paper(BaseModel):
    paper_id: str  # identifiant arXiv sans version, ex. 2005.11401
    title: str
    abstract: str
    authors: list[str] = []
    published: str = ""  # ISO date
    year: int = 0
    categories: list[str] = []
    doi: str | None = None
    abs_url: str = ""
    pdf_url: str | None = None
    external_ids: dict[str, str] = {}
    cited_ids: list[str] = []  # références (arXiv ids) trouvées via OpenAlex
    text: str = ""  # titre + résumé normalisés


class Candidate(BaseModel):
    paper_id: str
    title: str = ""
    abstract: str = ""
    authors: list[str] = []
    year: int = 0
    categories: list[str] = []
    score: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None


# ---------------- Planner ----------------
class Plan(BaseModel):
    original_question: str
    language: str = "en"
    intent: Literal["lookup", "comparison", "multi_hop", "contradiction", "out_of_scope", "vague"] = "lookup"
    concepts: list[str] = []
    search_query: str
    is_multi_hop: bool = False
    is_vague: bool = False
    is_in_domain: bool = True
    retrieval_strategy: Literal["vector", "hybrid", "graph"] = "hybrid"
    clarification: str | None = None


# ---------------- Verification ----------------
class ClaimVerdict(BaseModel):
    claim: str
    supported: bool
    score: float
    cited_paper_ids: list[str] = []
    best_paper_id: str | None = None
    evidence: str = ""
    explanation: str = ""
    method: str = ""


class VerificationResult(BaseModel):
    verdicts: list[ClaimVerdict]
    grounding_rate: float
    final_answer: str
    non_answer: bool
    method: str


# ---------------- Contradictions ----------------
class ContradictionLabel(str, Enum):
    CONVERGENT = "CONVERGENT"
    CONTRADICTORY = "CONTRADICTORY"
    UNRELATED = "UNRELATED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class ContradictionResult(BaseModel):
    paper_a: str
    paper_b: str
    title_a: str = ""
    title_b: str = ""
    claim_a: str = ""
    claim_b: str = ""
    classification: ContradictionLabel
    evidence_a: str = ""
    evidence_b: str = ""
    explanation: str = ""
    confidence: float = 0.0
    graph_relationship: str = ""
    verification_status: Literal["verified", "unverified", "rejected"] = "unverified"
    context_differences: list[str] = []


# ---------------- Réponse ----------------
class SourceRef(BaseModel):
    paper_id: str
    title: str
    authors: list[str] = []
    year: int = 0
    abs_url: str = ""
    score: float = 0.0


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    config: RagConfig = RagConfig.AGENTIC
    top_k: int | None = Field(default=None, ge=1, le=20)
    detect_contradictions: bool | None = None


class AskResponse(BaseModel):
    trace_id: str
    config: RagConfig
    question: str
    search_query: str
    answer: str
    draft_answer: str = ""
    non_answer: bool = False
    non_answer_reason: str | None = None
    grounding_rate: float | None = None
    verdicts: list[ClaimVerdict] = []
    rejected_claims: list[ClaimVerdict] = []
    sources: list[SourceRef] = []
    candidates: list[Candidate] = []
    graph: dict[str, Any] = {"nodes": [], "edges": []}
    graph_context: str = ""
    contradictions: list[ContradictionResult] = []
    plan: Plan | None = None
    duration_ms: int = 0
    timings_ms: dict[str, int] = {}
    errors: list[str] = []


class IngestRequest(BaseModel):
    query: str = "retrieval augmented generation"
    max_results: int = Field(default=100, ge=1, le=5000)
    categories: list[str] | None = None
    enrich_openalex: bool = True
    rebuild_graph: bool = True


class ContradictionRequest(BaseModel):
    paper_a: str | None = None
    paper_b: str | None = None
    question: str | None = None
    max_pairs: int | None = Field(default=None, ge=1, le=20)


class EvaluateRequest(BaseModel):
    dataset: str = "mvp"  # nom de fichier dans data/evaluation
    configs: list[RagConfig] | None = None
    repetitions: int = Field(default=3, ge=1, le=10)
    limit: int | None = Field(default=None, ge=1)
    use_ragas: bool = False
