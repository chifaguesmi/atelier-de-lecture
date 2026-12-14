"""Jeu de données d'évaluation : questions annotées + paires contradiction/convergence annotées."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.errors import NotFoundError, ValidationAppError


class Evidence(BaseModel):
    paper_id: str
    quote: str = ""


class EvalQuestion(BaseModel):
    id: str
    question: str
    type: Literal["single", "multi_hop", "out_of_domain", "acronym", "french"] = "single"
    relevant_paper_ids: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    evidence: list[Evidence] = Field(default_factory=list)
    annotation_status: Literal["draft", "human_validated"] = "draft"


class PairAnnotation(BaseModel):
    paper_a: str
    paper_b: str
    annotator1: str  # CONVERGENT | CONTRADICTORY | UNRELATED
    annotator2: str
    final: str  # étiquette tranchée (accord ou arbitrage)
    note: str = ""


class EvalDataset(BaseModel):
    name: str
    description: str = ""
    questions: list[EvalQuestion]
    pairs: list[PairAnnotation] = Field(default_factory=list)

    def validate_against_corpus(self, corpus_ids: set[str]) -> list[str]:
        problems = []
        for q in self.questions:
            if q.type != "out_of_domain":
                if not q.relevant_paper_ids:
                    problems.append(f"{q.id}: aucun article pertinent annoté")
                missing = [p for p in q.relevant_paper_ids if p not in corpus_ids]
                if missing:
                    problems.append(f"{q.id}: articles absents du corpus: {missing}")
        for p in self.pairs:
            for pid in (p.paper_a, p.paper_b):
                if pid not in corpus_ids:
                    problems.append(f"paire {p.paper_a}/{p.paper_b}: {pid} absent du corpus")
        return problems


def load_dataset(name: str, settings: Settings | None = None) -> EvalDataset:
    s = settings or get_settings()
    path = Path(name) if name.endswith(".json") and Path(name).exists() else s.eval_dir / f"{name}.json"
    if not path.exists():
        raise NotFoundError(f"Jeu de données introuvable: {path}")
    try:
        return EvalDataset.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValidationAppError(f"Jeu de données invalide: {exc}") from exc
