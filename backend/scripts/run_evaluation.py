#!/usr/bin/env python
"""Évalue les 4 configurations. Exemple : python scripts/run_evaluation.py --dataset mvp --repetitions 3"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.evaluation.dataset import load_dataset
from app.evaluation.runner import EvaluationRunner
from app.schemas import RagConfig
from app.services import build_services


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mvp")
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--configs", default="", help="ex. vector_rag,hybrid_rag")
    ap.add_argument("--ragas", action="store_true")
    ap.add_argument("--no-independent-judge", action="store_true")
    a = ap.parse_args()
    sv = build_services()
    ds = load_dataset(a.dataset, sv.settings)
    problems = ds.validate_against_corpus({p.paper_id for p in sv.corpus.all()})
    if problems:
        print("ATTENTION — annotations incohérentes avec le corpus :", *problems[:10], sep="\n  ")
    cfgs = [RagConfig(c) for c in a.configs.split(",") if c] or None
    res = EvaluationRunner(sv).run(ds, cfgs, a.repetitions, a.limit, independent_judge=not a.no_independent_judge,
                                   use_ragas=a.ragas)
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
    print(f"\nRésultats exportés dans {sv.settings.eval_dir / 'results' / res['run_id']}")


if __name__ == "__main__":
    main()
