#!/usr/bin/env python
"""Calibre MIN_RELEVANCE_SCORE avec le VRAI reranker sur VOTRE corpus (rien n'est supposé).

Méthode : questions positives = titres d'articles du corpus ; négatives = questions hors sujet fournies
(--negatives fichier.txt, une par ligne, sinon une liste par défaut). Le seuil proposé est le milieu entre
le meilleur score négatif et le 5e centile des scores positifs ; il n'est valable que si ces deux groupes
sont séparables (sinon le script le dit).
Usage : docker compose exec app python scripts/calibrate_relevance.py [--n 40] [--negatives f.txt]"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_NEGATIVES = [
    "What is the best pizza recipe in Naples?", "Quelles sont les règles du droit du travail ?",
    "Who won the football world cup in 2018?", "How do I fix a leaking kitchen tap?",
    "Quel est le meilleur moment pour planter des tomates ?", "Explain the causes of the French Revolution.",
    "What is the capital of Australia?", "How to train for a marathon in 12 weeks?",
]


def suggest_floor(pos: list[float], neg: list[float]) -> dict:
    """Pur et testable : propose un seuil, ou signale que les groupes se chevauchent."""
    if not pos or not neg:
        raise ValueError("il faut au moins un score positif et un négatif")
    p5 = sorted(pos)[int(0.05 * len(pos))]
    n_max = max(neg)
    separable = n_max < p5
    return {"neg_max": n_max, "pos_p5": p5, "separable": separable,
            "suggested_floor": round((n_max + p5) / 2, 3) if separable else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--negatives", type=Path)
    ap.add_argument("--reindex", action="store_true",
                    help="reconstruit les index depuis le corpus local (obligatoire si Qdrant est en mémoire, ex. notebook GPU)")
    a = ap.parse_args()
    from app.config import get_settings
    from app.services import build_services
    sv = build_services(get_settings())
    if a.reindex:
        from app.ingestion.pipeline import build_indexes
        build_indexes(sv.corpus, sv.vector, sv.bm25, sv.graph)
    papers = sv.corpus.all() if hasattr(sv.corpus, "all") else []
    if not papers:
        print("Corpus vide : lancez d'abord l'ingestion.")
        return 1
    random.seed(0)
    sample = random.sample(papers, min(a.n, len(papers)))
    negs = [x.strip() for x in a.negatives.read_text(encoding="utf-8").splitlines() if x.strip()] if a.negatives else DEFAULT_NEGATIVES

    def best(q: str) -> float:
        c = sv.retriever.hybrid(q, 3)
        return float(c[0].rerank_score) if c and c[0].rerank_score is not None else float("-inf")

    pos = [best(p.title) for p in sample]
    neg = [best(q) for q in negs]
    res = suggest_floor(pos, neg)
    print(f"positives (n={len(pos)}) min={min(pos):.2f} p5={res['pos_p5']:.2f} | négatives (n={len(neg)}) max={res['neg_max']:.2f}")
    if res["separable"]:
        print(f"Seuil proposé : MIN_RELEVANCE_SCORE={res['suggested_floor']}  (à mettre dans .env)")
        return 0
    print("Groupes NON séparables : un seuil unique ferait des erreurs. Agrandissez le corpus ou utilisez la config agentique (planificateur).")
    return 2


if __name__ == "__main__":
    sys.exit(main())
