#!/usr/bin/env python
"""Génère un BROUILLON de jeu d'évaluation à partir du corpus réel, avec le LLM local.

Les questions sont écrites par le LLM à partir des résumés (les articles pertinents sont connus par construction),
les citations de preuve sont vérifiées mécaniquement. Statut = "draft" : CHAQUE question doit être relue et
corrigée par un humain, puis passée à "human_validated". Les paires à annoter (convergence/contradiction) sont
exportées en CSV : deux annotateurs remplissent annotator1 / annotator2 indépendamment.
"""
import argparse
import csv
import random
import re
import sys
from pathlib import Path

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.agents.common import quote_in_source
from app.evaluation.dataset import EvalDataset, EvalQuestion, Evidence
from app.services import build_services

OOD = ["What is the best recipe for a Neapolitan pizza dough?", "Who won the football world cup in 2018?",
       "How do I treat a sprained ankle at home?", "What are the symptoms of type 2 diabetes?",
       "Explain the plot of the novel Les Misérables.", "What is the capital city of Australia?",
       "How does photosynthesis work in tropical plants?", "Which stocks should I buy to retire early?",
       "How do I repair a leaking kitchen tap?", "What is the legal minimum wage in Tunisia?"]


class QA(BaseModel):
    question: str
    reference_answer: str
    evidence_quote: str


class Q2(BaseModel):
    question: str
    reference_answer: str


class Fr(BaseModel):
    question_fr: str


SYS_SINGLE = ("Write ONE research question that can be answered ONLY from this abstract, plus a one-sentence reference "
              "answer and an exact quote (max 30 words) copied from the abstract. JSON: "
              '{"question": ..., "reference_answer": ..., "evidence_quote": ...}')
SYS_MULTI = ("Write ONE research question whose answer requires comparing or relating BOTH papers (e.g. how their "
             "approaches differ or agree), and a 2-sentence reference answer. JSON: "
             '{"question": ..., "reference_answer": ...}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-single", type=int, default=25)
    ap.add_argument("--n-multi", type=int, default=30)
    ap.add_argument("--n-acronym", type=int, default=5)
    ap.add_argument("--n-french", type=int, default=5)
    ap.add_argument("--name", default="draft")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-corpus", type=int, default=30)
    ap.add_argument("--reindex", action="store_true",
                    help="reconstruit index + graphe depuis le corpus local (obligatoire si Qdrant/graphe sont en mémoire, ex. notebook GPU)")
    a = ap.parse_args()
    sv = build_services()
    if a.reindex:
        from app.ingestion.pipeline import build_indexes
        build_indexes(sv.corpus, sv.vector, sv.bm25, sv.graph)
    rnd = random.Random(a.seed)
    papers = sv.corpus.all()
    if len(papers) < a.min_corpus:
        sys.exit(f"Corpus trop petit (< {a.min_corpus} articles) : lancez d'abord l'ingestion.")
    qs: list[EvalQuestion] = []

    for p in rnd.sample(papers, min(a.n_single, len(papers))):
        try:
            r = sv.llm.chat_json([{"role": "system", "content": SYS_SINGLE},
                                  {"role": "user", "content": f"{p.title}\n{p.abstract}"}], QA, role="writer")
        except Exception as exc:  # noqa: BLE001
            print("skip", p.paper_id, exc)
            continue
        if not quote_in_source(r.evidence_quote, p.abstract):
            continue
        qs.append(EvalQuestion(id=f"s{len(qs)+1:03d}", question=r.question, type="single",
                               relevant_paper_ids=[p.paper_id], reference_answer=r.reference_answer,
                               evidence=[Evidence(paper_id=p.paper_id, quote=r.evidence_quote)]))

    # multi-sauts : paires reliées dans le graphe (citation / co-auteur)
    pairs = []
    ids = [p.paper_id for p in papers]
    for chunk in range(0, len(ids), 40):
        pairs += sv.graph.candidate_pairs(ids[chunk:chunk + 40])
    rnd.shuffle(pairs)
    done = 0
    for pr in pairs:
        if done >= a.n_multi:
            break
        pa, pb = sv.corpus.get(pr["a"]), sv.corpus.get(pr["b"])
        if not pa or not pb:
            continue
        try:
            r = sv.llm.chat_json([{"role": "system", "content": SYS_MULTI}, {"role": "user", "content":
                                  f"PAPER 1: {pa.title}\n{pa.abstract}\n\nPAPER 2: {pb.title}\n{pb.abstract}"}],
                                 Q2, role="writer")
        except Exception:  # noqa: BLE001
            continue
        qs.append(EvalQuestion(id=f"m{done+1:03d}", question=r.question, type="multi_hop",
                               relevant_paper_ids=[pa.paper_id, pb.paper_id], reference_answer=r.reference_answer))
        done += 1

    acr = [p for p in papers if re.match(r"^([A-Z][A-Za-z0-9\-]{2,}):", p.title)]
    for i, p in enumerate(rnd.sample(acr, min(a.n_acronym, len(acr)))):
        name = p.title.split(":")[0]
        qs.append(EvalQuestion(id=f"a{i+1:03d}", question=f"What is {name}?", type="acronym",
                               relevant_paper_ids=[p.paper_id], reference_answer=p.abstract.split(". ")[0] + "."))

    for i, q in enumerate(rnd.sample([x for x in qs if x.type == "single"], min(a.n_french, len(qs)))):
        try:
            fr = sv.llm.chat_json([{"role": "system", "content": 'Translate the question to French. JSON {"question_fr": ...}'},
                                   {"role": "user", "content": q.question}], Fr, role="writer")
        except Exception:  # noqa: BLE001
            continue
        qs.append(q.model_copy(update={"id": f"f{i+1:03d}", "type": "french", "question": fr.question_fr}))

    for i, q in enumerate(OOD):
        qs.append(EvalQuestion(id=f"o{i+1:03d}", question=q, type="out_of_domain", annotation_status="human_validated"))

    ds = EvalDataset(name=a.name, description="BROUILLON généré par LLM local : à relire par un humain.", questions=qs)
    out = sv.settings.eval_dir / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(ds.model_dump_json(indent=2), encoding="utf-8")
    csv_path = sv.settings.eval_dir / f"{a.name}_pairs_to_annotate.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["paper_a", "paper_b", "title_a", "title_b", "via", "annotator1", "annotator2", "final", "note"])
        for pr in pairs[:40]:
            pa, pb = sv.corpus.get(pr["a"]), sv.corpus.get(pr["b"])
            if pa and pb:
                w.writerow([pa.paper_id, pb.paper_id, pa.title, pb.title, "; ".join(pr["via"]), "", "", "", ""])
    print(f"{len(qs)} questions -> {out}\npaires à annoter -> {csv_path}")


if __name__ == "__main__":
    main()
