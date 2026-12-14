"""F1 — Collecte arXiv (API publique + bibliothèque `arxiv`) : pagination, filtrage, erreurs."""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable

from app.config import Settings, get_settings
from app.ingestion.text_prep import (
    deduplicate,
    normalize_arxiv_id,
    prepare_paper,
    validate_paper,
)
from app.schemas import Paper

log = logging.getLogger(__name__)


def build_query(query: str, categories: list[str], year_min: int, year_max: int) -> str:
    cats = " OR ".join(f"cat:{c}" for c in categories)
    q = f"({cats})"
    if query.strip():
        q += f" AND all:{query.strip()}" if " " not in query.strip() else f' AND all:"{query.strip()}"'
    q += f" AND submittedDate:[{year_min}01010000 TO {year_max}12312359]"
    return q


def result_to_paper(r) -> Paper:
    """Convertit un résultat de la bibliothèque `arxiv` (ou un objet équivalent) en Paper."""
    abs_url = getattr(r, "entry_id", "")
    return Paper(
        paper_id=normalize_arxiv_id(abs_url),
        title=r.title, abstract=r.summary,
        authors=[a.name if hasattr(a, "name") else str(a) for a in r.authors],
        published=r.published.date().isoformat() if getattr(r, "published", None) else "",
        categories=list(r.categories or []),
        doi=getattr(r, "doi", None),
        abs_url=abs_url,
        pdf_url=getattr(r, "pdf_url", None),
        external_ids={"arxiv": normalize_arxiv_id(abs_url)},
    )


def default_fetch(query: str, max_results: int, page_size: int) -> Iterable:
    import arxiv  # import tardif : la bibliothèque n'est requise que pour l'ingestion réelle

    client = arxiv.Client(page_size=page_size, delay_seconds=3.0, num_retries=5)
    search = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.SubmittedDate)
    return client.results(search)


def collect_papers(query: str, max_results: int, categories: list[str] | None = None,
                   settings: Settings | None = None,
                   fetch: Callable[[str, int, int], Iterable] | None = None) -> tuple[list[Paper], dict]:
    s = settings or get_settings()
    cats = categories or [c.strip() for c in s.arxiv_categories.split(",") if c.strip()]
    full_q = build_query(query, cats, s.arxiv_year_min, s.arxiv_year_max)
    stats = {"query": full_q, "fetched": 0, "invalid": 0, "duplicates": 0, "errors": 0}
    papers: list[Paper] = []
    try:
        for r in (fetch or default_fetch)(full_q, max_results, s.arxiv_page_size):
            stats["fetched"] += 1
            try:
                p = prepare_paper(result_to_paper(r))
            except Exception as exc:  # noqa: BLE001
                stats["errors"] += 1
                log.warning("résultat arXiv illisible: %s", exc)
                continue
            if validate_paper(p):
                stats["invalid"] += 1
                continue
            papers.append(p)
    except Exception as exc:  # noqa: BLE001 — réseau/limites : on garde ce qui a été collecté
        stats["errors"] += 1
        stats["fatal_error"] = str(exc)
        log.error("collecte arXiv interrompue: %s", exc)
    unique = deduplicate(papers)
    stats["duplicates"] = len(papers) - len(unique)
    stats["kept"] = len(unique)
    return unique, stats
