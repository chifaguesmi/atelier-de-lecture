"""Interface du graphe de connaissances (implémentations : Neo4j réel, mémoire pour les tests)."""
from __future__ import annotations

from abc import ABC, abstractmethod

from app.schemas import Paper

REL_TYPES = {"RELATED_TO", "SUPPORTS", "CONTRADICTS", "CONVERGES_WITH"}


class GraphStore(ABC):
    @abstractmethod
    def ping(self) -> dict: ...

    @abstractmethod
    def ensure_schema(self) -> None: ...

    @abstractmethod
    def upsert_papers(self, papers: list[Paper]) -> dict: ...

    @abstractmethod
    def add_citations(self, pairs: list[tuple[str, str]]) -> int: ...

    @abstractmethod
    def add_relation(self, a: str, b: str, rel_type: str, props: dict) -> None: ...

    @abstractmethod
    def add_claim(self, paper_id: str, claim_id: str, text: str) -> None: ...

    @abstractmethod
    def get_context(self, paper_ids: list[str], max_neighbors: int = 8) -> dict: ...

    @abstractmethod
    def subgraph(self, paper_ids: list[str], max_neighbors: int = 8) -> dict: ...

    @abstractmethod
    def relations_between(self, paper_ids: list[str]) -> list[dict]: ...

    @abstractmethod
    def candidate_pairs(self, paper_ids: list[str]) -> list[dict]:
        """Paires de papiers (parmi paper_ids) liées dans le graphe, avec la nature du lien."""

    @abstractmethod
    def stats(self) -> dict: ...

    @abstractmethod
    def validate(self) -> dict: ...

    @abstractmethod
    def full_graph(self, limit: int = 300) -> dict: ...

    @abstractmethod
    def clear(self) -> None: ...

    def close(self) -> None:  # noqa: B027  (fermeture optionnelle, surchargée si besoin)
        pass


def check_rel(rel_type: str) -> str:
    if rel_type not in REL_TYPES:
        raise ValueError(f"type de relation non autorisé: {rel_type}")
    return rel_type
