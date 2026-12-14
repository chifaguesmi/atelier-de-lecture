#!/usr/bin/env python
"""Phase A : collecte arXiv -> corpus -> Qdrant + BM25 + Neo4j. Exemple :
   python scripts/run_ingestion.py --query "retrieval augmented generation" --max-results 300
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingestion.pipeline import run_ingestion
from app.logging_utils import setup_logging
from app.schemas import IngestRequest
from app.services import build_services


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default="retrieval augmented generation")
    ap.add_argument("--max-results", type=int, default=150)
    ap.add_argument("--categories", default="", help="ex. cs.CL,cs.IR (défaut : .env)")
    ap.add_argument("--no-openalex", action="store_true")
    ap.add_argument("--reindex-only", action="store_true", help="reconstruit les index depuis le corpus local")
    a = ap.parse_args()
    setup_logging()
    sv = build_services()
    if a.reindex_only:
        from app.ingestion.pipeline import build_indexes
        print(json.dumps(build_indexes(sv.corpus, sv.vector, sv.bm25, sv.graph), indent=2, default=str))
        return
    req = IngestRequest(query=a.query, max_results=a.max_results, enrich_openalex=not a.no_openalex,
                        categories=[c for c in a.categories.split(",") if c] or None)
    print(json.dumps(run_ingestion(req, sv.corpus, sv.vector, sv.bm25, sv.graph, sv.settings), indent=2, default=str))


if __name__ == "__main__":
    main()
