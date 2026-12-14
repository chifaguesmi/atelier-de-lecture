#!/usr/bin/env python
"""Aide à l'annotation du jeu d'évaluation (les décisions restent humaines).
  python scripts/annotation_tools.py status  --name mvp          # avancement des validations
  python scripts/annotation_tools.py merge   --name mvp          # CSV de paires annotées -> mvp.json (+ kappa)
  python scripts/annotation_tools.py validate --name mvp --ids q001,q002   # marque ces questions 'human_validated'
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import get_settings
from app.evaluation.dataset import EvalDataset, PairAnnotation
from app.evaluation.metrics import cohen_kappa

LABELS = {"CONVERGENT", "CONTRADICTORY", "UNRELATED"}


def _paths(name: str):
    d = get_settings().eval_dir
    return d / f"{name}.json", d / f"{name}_pairs_to_annotate.csv"


def _load(name: str) -> EvalDataset:
    p, _ = _paths(name)
    if not p.exists():
        sys.exit(f"Introuvable : {p}. Lancez d'abord build_eval_draft.py --name {name}")
    return EvalDataset.model_validate_json(p.read_text(encoding="utf-8"))


def cmd_status(a) -> int:
    ds = _load(a.name)
    v = sum(q.annotation_status == "human_validated" for q in ds.questions)
    print(f"Questions : {len(ds.questions)} (validées humainement : {v}, brouillon : {len(ds.questions) - v})")
    no_rel = [q.id for q in ds.questions if q.type != "out_of_domain" and not q.relevant_paper_ids]
    print(f"Sans articles pertinents annotés : {len(no_rel)} {no_rel[:8]}")
    print(f"Paires annotées dans le jeu : {len(ds.pairs)}")
    if len(ds.questions) < 20:
        print("ATTENTION : moins de 20 questions (minimum requis).")
    if v < len(ds.questions):
        print("Les résultats d'évaluation ne sont pas fiables tant que les questions ne sont pas validées.")
    return 0


def cmd_merge(a) -> int:
    ds = _load(a.name)
    _, csv_path = _paths(a.name)
    if not csv_path.exists():
        sys.exit(f"Introuvable : {csv_path}")
    pairs, problems = [], []
    with csv_path.open(encoding="utf-8", newline="") as f:
        for i, r in enumerate(csv.DictReader(f), start=2):
            a1, a2, fin = (r["annotator1"] or "").strip().upper(), (r["annotator2"] or "").strip().upper(), (r["final"] or "").strip().upper()
            if not (a1 or a2 or fin):
                continue  # ligne non annotée : ignorée
            if a1 and a1 == a2 and not fin:
                fin = a1  # accord : final = accord
            if a1 and a2 and a1 != a2 and not fin:
                problems.append(f"ligne {i}: désaccord {a1}/{a2} sans arbitrage dans 'final'")
            for lab, col in ((a1, "annotator1"), (a2, "annotator2"), (fin, "final")):
                if lab and lab not in LABELS:
                    problems.append(f"ligne {i}: {col}='{lab}' invalide (attendu : {sorted(LABELS)})")
                if not lab and col != "final":
                    problems.append(f"ligne {i}: {col} manquant")
            if fin in LABELS and a1 in LABELS and a2 in LABELS:
                pairs.append(PairAnnotation(paper_a=r["paper_a"], paper_b=r["paper_b"], annotator1=a1, annotator2=a2,
                                            final=fin, note=r.get("note", "")))
    if problems:
        print("Corrigez le CSV :", *problems, sep="\n  ")
        return 1
    ds.pairs = pairs
    p, _ = _paths(a.name)
    p.write_text(ds.model_dump_json(indent=2), encoding="utf-8")
    k = cohen_kappa([x.annotator1 for x in pairs], [x.annotator2 for x in pairs]) if pairs else float("nan")
    print(f"{len(pairs)} paires écrites dans {p} | kappa de Cohen = {k:.3f}")
    if len(pairs) < 20:
        print("Peu de paires : le F1 des contradictions sera peu fiable.")
    return 0


def cmd_validate(a) -> int:
    ds = _load(a.name)
    ids = {x.strip() for x in a.ids.split(",") if x.strip()}
    n = 0
    for q in ds.questions:
        if q.id in ids:
            if q.type != "out_of_domain" and not q.relevant_paper_ids:
                print(f"{q.id}: refusé, aucun article pertinent annoté")
                continue
            q.annotation_status, n = "human_validated", n + 1
    p, _ = _paths(a.name)
    p.write_text(ds.model_dump_json(indent=2), encoding="utf-8")
    print(f"{n} question(s) marquée(s) human_validated")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("status", "merge", "validate"):
        s = sub.add_parser(n)
        s.add_argument("--name", default="mvp")
        if n == "validate":
            s.add_argument("--ids", required=True)
    a = ap.parse_args()
    return {"status": cmd_status, "merge": cmd_merge, "validate": cmd_validate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
