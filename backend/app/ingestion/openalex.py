"""Enrichissement des citations via OpenAlex (API publique gratuite, facultative)."""
from __future__ import annotations

import logging

import httpx

from app.config import Settings, get_settings
from app.schemas import Paper

log = logging.getLogger(__name__)
API = "https://api.openalex.org"


def arxiv_doi(paper_id: str) -> str:
    return f"10.48550/arxiv.{paper_id.lower()}"



def enrich_with_openalex(papers: list[Paper], settings: Settings | None = None,
                         client: httpx.Client | None = None, batch: int = 40) -> dict:
    """Ajoute `external_ids['openalex']` et `cited_ids` (références présentes dans le corpus).

    Meilleur effort : en cas d'erreur réseau, le corpus reste utilisable sans citations.
    """
    s = settings or get_settings()
    own = client is None
    client = client or httpx.Client(timeout=30)
    params_base = {"mailto": s.openalex_mailto} if s.openalex_mailto else {}
    by_doi = {arxiv_doi(p.paper_id): p for p in papers}
    oa_to_arxiv: dict[str, str] = {}
    refs: dict[str, list[str]] = {}
    stats = {"requested": len(papers), "found": 0, "errors": 0}
    dois = list(by_doi)
    try:
        for i in range(0, len(dois), batch):
            chunk = dois[i:i + batch]
            try:
                r = client.get(f"{API}/works", params={
                    **params_base, "filter": "doi:" + "|".join(chunk), "per-page": batch,
                    "select": "id,doi,referenced_works"})
                r.raise_for_status()
            except Exception as exc:  # noqa: BLE001
                stats["errors"] += 1
                log.warning("OpenAlex indisponible: %s", exc)
                continue
            for w in r.json().get("results", []):
                doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
                p = by_doi.get(doi)
                if not p:
                    continue
                stats["found"] += 1
                oa_id = w["id"].rsplit("/", 1)[-1]
                p.external_ids["openalex"] = oa_id
                oa_to_arxiv[oa_id] = p.paper_id
                refs[p.paper_id] = [x.rsplit("/", 1)[-1] for x in w.get("referenced_works", [])]
    finally:
        if own:
            client.close()
    for pid, oa_refs in refs.items():
        p = next(x for x in papers if x.paper_id == pid)
        p.cited_ids = sorted({oa_to_arxiv[r] for r in oa_refs if r in oa_to_arxiv and oa_to_arxiv[r] != pid})
    stats["citation_edges"] = sum(len(p.cited_ids) for p in papers)
    return stats
