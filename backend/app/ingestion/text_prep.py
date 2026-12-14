"""F2 — Nettoyage et préparation du texte (titre + résumé)."""
from __future__ import annotations

import re
import unicodedata

from app.schemas import Paper

_ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?$")
_OLD_ID = re.compile(r"([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?$")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def normalize_arxiv_id(raw: str) -> str:
    raw = raw.strip().replace("http://arxiv.org/abs/", "").replace("https://arxiv.org/abs/", "")
    m = _ARXIV_ID.search(raw) or _OLD_ID.search(raw)
    return m.group(1) if m else raw


def build_text(title: str, abstract: str) -> str:
    return f"{normalize_text(title)}. {normalize_text(abstract)}"


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3))


def truncate_to_tokens(text: str, max_tokens: int = 480) -> str:
    """Les modèles BGE acceptent 512 tokens ; on coupe proprement (estimation par mots)."""
    words = text.split()
    limit = int(max_tokens / 1.3)
    return text if len(words) <= limit else " ".join(words[:limit])


def validate_paper(p: Paper) -> list[str]:
    problems = []
    if not p.paper_id:
        problems.append("identifiant manquant")
    if len(p.title) < 5:
        problems.append("titre trop court")
    if len(p.abstract) < 50:
        problems.append("résumé trop court")
    return problems


def prepare_paper(p: Paper) -> Paper:
    p.paper_id = normalize_arxiv_id(p.paper_id)
    p.title = normalize_text(p.title)
    p.abstract = normalize_text(p.abstract)
    p.authors = list(dict.fromkeys(normalize_text(a) for a in p.authors if a.strip()))
    p.categories = list(dict.fromkeys(p.categories))
    p.text = build_text(p.title, p.abstract)
    if p.published and not p.year:
        p.year = int(p.published[:4])
    return p


def deduplicate(papers: list[Paper]) -> list[Paper]:
    seen_ids, seen_titles, out = set(), set(), []
    for p in papers:
        key_t = re.sub(r"\W+", "", p.title.lower())
        if p.paper_id in seen_ids or key_t in seen_titles:
            continue
        seen_ids.add(p.paper_id)
        seen_titles.add(key_t)
        out.append(p)
    return out
