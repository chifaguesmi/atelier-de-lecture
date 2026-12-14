"""F4 — Index lexical BM25 persistant (rank-bm25)."""
from __future__ import annotations

import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.config import Settings, get_settings
from app.schemas import Candidate, Paper

STOP = set(["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "with", "we", "our", "can", "how", "what", "which", "who", "do", "does", "using", "use", "based", "via", "than", "into", "their", "these", "those", "not"])


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())
    out = []
    for t in toks:
        if t in STOP or len(t) < 2:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


class BM25Index:
    def __init__(self, settings: Settings | None = None, path: Path | None = None):
        self.s = settings or get_settings()
        self.path = path or self.s.bm25_path
        self.ids: list[str] = []
        self.meta: dict[str, dict] = {}
        self.bm25: BM25Okapi | None = None

    def build(self, papers: list[Paper]) -> int:
        self.ids = [p.paper_id for p in papers]
        self.meta = {p.paper_id: {"title": p.title, "abstract": p.abstract, "authors": p.authors,
                                  "year": p.year, "categories": p.categories} for p in papers}
        tokens = [tokenize(p.text) for p in papers]
        self.bm25 = BM25Okapi(tokens) if tokens else None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("wb") as f:
            pickle.dump({"ids": self.ids, "meta": self.meta, "tokens": tokens}, f)
        return len(self.ids)

    def load(self) -> bool:
        if not self.path.exists():
            return False
        with self.path.open("rb") as f:
            d = pickle.load(f)  # fichier produit localement par build() (non fiable si téléversé)
        self.ids, self.meta = d["ids"], d["meta"]
        self.bm25 = BM25Okapi(d["tokens"]) if d["tokens"] else None
        return True

    def in_sync(self, corpus_ids: set[str]) -> bool:
        return set(self.ids) == corpus_ids

    def search(self, query: str, limit: int = 20) -> list[Candidate]:
        if self.bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:limit]
        out = []
        for rank, i in enumerate((i for i in order if scores[i] > 0), 1):
            pid = self.ids[i]
            m = self.meta[pid]
            out.append(Candidate(paper_id=pid, title=m["title"], abstract=m["abstract"], authors=m["authors"],
                                 year=m["year"], categories=m["categories"], bm25_rank=rank,
                                 bm25_score=float(scores[i]), score=float(scores[i])))
        return out
