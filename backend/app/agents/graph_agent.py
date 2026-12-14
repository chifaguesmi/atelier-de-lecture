"""F9 — Agent Graphe : explore Neo4j autour des articles récupérés et fournit le contexte au Rédacteur."""
from __future__ import annotations

from dataclasses import dataclass, field

from app.graph.base import GraphStore
from app.graph.context import render_graph_context
from app.ingestion.corpus_store import CorpusStore
from app.schemas import Candidate, Paper


@dataclass
class GraphResult:
    context: dict = field(default_factory=dict)
    text: str = ""
    subgraph: dict = field(default_factory=lambda: {"nodes": [], "edges": []})
    expansion: list[Candidate] = field(default_factory=list)


class GraphAgent:
    def __init__(self, graph: GraphStore, corpus: CorpusStore):
        self.graph, self.corpus = graph, corpus

    def run(self, candidates: list[Candidate], expansion: int = 2, max_neighbors: int = 8) -> GraphResult:
        ids = [c.paper_id for c in candidates]
        ctx = self.graph.get_context(ids, max_neighbors=max_neighbors)
        titles = {c.paper_id: c.title for c in candidates}
        titles.update({r["paper_id"]: r["title"] for r in ctx["related_papers"]})
        # articles voisins les mieux connectés, ajoutés comme sources supplémentaires (retrieval par graphe)
        exp: list[Candidate] = []
        for r in ctx["related_papers"]:
            if len(exp) >= expansion:
                break
            p: Paper | None = self.corpus.get(r["paper_id"])
            if p:
                exp.append(Candidate(paper_id=p.paper_id, title=p.title, abstract=p.abstract, authors=p.authors,
                                     year=p.year, categories=p.categories, score=0.0))
        return GraphResult(ctx, render_graph_context(ctx, titles), self.graph.subgraph(ids, max_neighbors), exp)
