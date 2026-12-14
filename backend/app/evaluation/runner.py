"""F16 — Exécution reproductible des 4 configurations, métriques, exports CSV/JSON.

Distinction explicite :
  * métriques AUTOMATIQUES (calculées par le code, contre les annotations du jeu de données)
  * métriques de JUGE INDÉPENDANT (autre modèle/prompt que le Vérificateur du système)
  * annotations HUMAINES (paires, kappa)
Rien n'est inventé : une métrique non calculable est marquée `null` / "pending".
"""
from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path

from pydantic import BaseModel

from app.agents.common import (
    extract_citations,
    split_claims,
    strip_citations,
)
from app.agents.contradiction import ContradictionAgent
from app.embeddings import cosine
from app.evaluation import metrics as M
from app.evaluation.dataset import EvalDataset, EvalQuestion
from app.pipeline.orchestrator import RagPipeline
from app.schemas import AskRequest, AskResponse, Candidate, RagConfig
from app.services import Services

log = logging.getLogger(__name__)
ALL_CONFIGS = [RagConfig.VECTOR, RagConfig.HYBRID, RagConfig.GRAPH, RagConfig.AGENTIC]

INDEP_SYSTEM = """You are an independent evaluator. Decide if the CLAIM is supported by the CONTEXT passages.
Return JSON {"supported": true|false}. Be strict: same topic is not enough."""


class _Sup(BaseModel):
    supported: bool


class EvaluationRunner:
    def __init__(self, svc: Services, pipeline: RagPipeline | None = None):
        self.svc = svc
        self.s = svc.settings
        self.pipeline = pipeline or RagPipeline(svc)
        self.progress: dict = {"done": 0, "total": 0, "status": "idle"}

    # ---------------------------------------------------------------- juge indépendant
    def _independent_faithfulness(self, resp: AskResponse) -> dict:
        """Part des phrases de la réponse FINALE soutenues, jugée par le modèle `evaljudge` (≠ vérificateur)."""
        if resp.non_answer:
            return {"faithfulness": None, "hallucination_rate": None, "n_claims": 0}
        ctx = "\n\n".join(f"[{c.paper_id}] {c.title}. {c.abstract}" for c in resp.candidates)
        # Les sources d'expansion du graphe sont incluses dans le contexte via leurs ids cités
        cited_all = {i for cl in split_claims(resp.answer) for i in extract_citations(cl)}
        for pid in cited_all:
            if pid != "graph" and pid not in {c.paper_id for c in resp.candidates}:
                p = self.svc.corpus.get(pid)
                if p:
                    ctx += f"\n\n[{p.paper_id}] {p.title}. {p.abstract}"
        claims = [strip_citations(c) for c in split_claims(resp.answer)]
        claims = [c for c in claims if len(c) > 10]
        ok = 0
        for c in claims:
            try:
                r = self.svc.llm.chat_json(
                    [{"role": "system", "content": INDEP_SYSTEM},
                     {"role": "user", "content": f"CLAIM: {c}\n\nCONTEXT:\n{ctx}"}], _Sup, role="evaljudge")
                ok += r.supported
            except Exception as exc:  # noqa: BLE001
                log.warning("juge indépendant en échec: %s", exc)
        n = len(claims)
        faith = ok / n if n else None
        return {"faithfulness": faith, "hallucination_rate": (1 - faith) if faith is not None else None,
                "n_claims": n}

    # ---------------------------------------------------------------- une exécution
    def _score(self, q: EvalQuestion, resp: AskResponse, independent: bool) -> dict:
        rel = set(q.relevant_paper_ids)
        k = self.s.top_k
        retrieved = [c.paper_id for c in resp.candidates]
        row: dict = {
            "latency_ms": resp.duration_ms, "non_answer": int(resp.non_answer),
            "grounding_rate_internal": resp.grounding_rate,  # mesure du système lui-même (NON indépendante)
            "pipeline_errors": len(resp.errors),
        }
        if q.type != "out_of_domain":
            row.update({
                f"precision@{k}": M.precision_at_k(retrieved, rel, k),
                f"recall@{k}": M.recall_at_k(retrieved, rel, k),
                "mrr": M.mrr(retrieved, rel), f"ndcg@{k}": M.ndcg_at_k(retrieved, rel, k),
                "context_precision": M.precision_at_k(retrieved, rel, max(1, len(retrieved))),
                "context_recall": M.recall_at_k(retrieved, rel, len(retrieved)),
            })
            if resp.answer and not resp.non_answer:
                qv, av = self.svc.embedder.embed_text(q.question, is_query=True), self.svc.embedder.embed_text(resp.answer)
                row["answer_relevancy"] = cosine(qv, av)  # proxy embeddings (RAGAS-like), documenté
            if independent:
                row.update(self._independent_faithfulness(resp))
        else:
            row["ood_rejected"] = int(resp.non_answer)
        return row

    # ---------------------------------------------------------------- contradictions
    def eval_contradictions(self, ds: EvalDataset) -> dict:
        if not ds.pairs:
            return {"status": "pending", "reason": "aucune paire annotée dans le jeu de données"}
        agent = ContradictionAgent(self.svc.llm, self.svc.graph, self.svc.embedder, self.s)
        a1, a2 = [p.annotator1 for p in ds.pairs], [p.annotator2 for p in ds.pairs]
        out: dict = {"n_pairs": len(ds.pairs), "human_agreement": sum(x == y for x, y in zip(a1, a2, strict=False)) / len(a1),
                     "cohen_kappa": M.cohen_kappa(a1, a2), "source": "annotations humaines (2 annotateurs)"}
        y_true, y_pred = [], []
        for p in ds.pairs:
            pa, pb = self.svc.corpus.get(p.paper_a), self.svc.corpus.get(p.paper_b)
            if not pa or not pb:
                continue
            mk = lambda x: Candidate(paper_id=x.paper_id, title=x.title, abstract=x.abstract)
            r = agent.judge_pair(mk(pa), mk(pb))
            y_true.append(p.final)
            y_pred.append(r.classification.value)
        for pos in ("CONTRADICTORY", "CONVERGENT"):
            out[pos.lower()] = M.prf(y_true, y_pred, pos)
        out["n_judged"] = len(y_true)
        return out

    # ---------------------------------------------------------------- run complet
    def run(self, ds: EvalDataset, configs: list[RagConfig] | None = None, repetitions: int = 3,
            limit: int | None = None, independent_judge: bool = True, run_id: str | None = None,
            with_contradictions: bool = True, use_ragas: bool = False) -> dict:
        configs = configs or ALL_CONFIGS
        questions = ds.questions[:limit] if limit else ds.questions
        run_id = run_id or time.strftime("run_%Y%m%d_%H%M%S")
        total = len(configs) * len(questions) * repetitions
        self.progress = {"done": 0, "total": total, "status": "running", "run_id": run_id}
        rows: list[dict] = []
        ragas_samples: dict[str, list[dict]] = {c.value: [] for c in configs}
        for cfg in configs:
            for q in questions:
                for rep in range(repetitions):
                    base = {"run_id": run_id, "config": cfg.value, "question_id": q.id, "type": q.type, "rep": rep}
                    try:
                        resp = self.pipeline.ask(AskRequest(question=q.question, config=cfg))
                        base.update(self._score(q, resp, independent_judge))
                        base["trace_id"] = resp.trace_id
                        if use_ragas and rep == 0 and not resp.non_answer and q.reference_answer \
                                and q.type != "out_of_domain":
                            ragas_samples[cfg.value].append({
                                "question": q.question, "response": resp.answer, "reference": q.reference_answer,
                                "contexts": [f"{c.title}. {c.abstract}" for c in resp.candidates]})
                    except Exception as exc:  # noqa: BLE001 — une erreur ne doit pas fausser silencieusement la moyenne
                        base["error"] = str(exc)
                    rows.append(base)
                    self.progress["done"] += 1
        summary = self.aggregate(rows)
        result = {"run_id": run_id, "dataset": ds.name, "repetitions": repetitions,
                  "n_questions": len(questions), "model": self.s.llm_model,
                  "embedding_model": self.s.embedding_model, "top_k": self.s.top_k,
                  "summary": summary,
                  "contradiction": self.eval_contradictions(ds) if with_contradictions else {"status": "skipped"},
                  "ragas": (self._ragas(ragas_samples) if use_ragas else {"status": "not_requested"}),
                  "notes": ["grounding_rate_internal est calculé par le Vérificateur du système : il n'est PAS une "
                            "mesure indépendante.", "faithfulness/hallucination_rate : juge indépendant "
                            "(modèle LLM_MODEL_EVALJUDGE)."]}
        self.export(run_id, rows, result)
        self.progress["status"] = "finished"
        return result

    def _ragas(self, samples: dict) -> dict:
        from app.evaluation.ragas_local import evaluate_with_ragas
        return evaluate_with_ragas(samples, self.s, self.svc.embedder)

    @staticmethod
    def aggregate(rows: list[dict]) -> dict:
        out: dict = {}
        configs = sorted({r["config"] for r in rows})
        for cfg in configs:
            cr = [r for r in rows if r["config"] == cfg]
            ok = [r for r in cr if "error" not in r]
            keys = sorted({k for r in ok for k, v in r.items() if isinstance(v, (int, float)) and k not in ("rep",)})
            # moyenne par question d'abord (sur les répétitions), puis moyenne/écart-type entre répétitions
            agg: dict = {"n_runs": len(cr), "n_errors": len(cr) - len(ok)}
            for k in keys:
                vals_by_rep: dict[int, list[float]] = {}
                for r in ok:
                    if r.get(k) is not None:
                        vals_by_rep.setdefault(r["rep"], []).append(float(r[k]))
                per_rep = [sum(v) / len(v) for v in vals_by_rep.values() if v]
                agg[k] = M.mean_std(per_rep)
            in_domain = [r for r in ok if r["type"] != "out_of_domain"]
            agg["non_answer_rate_in_domain"] = (sum(r["non_answer"] for r in in_domain) / len(in_domain)
                                                if in_domain else None)
            ood = [r for r in ok if r["type"] == "out_of_domain"]
            agg["ood_rejection_accuracy"] = (sum(r["ood_rejected"] for r in ood) / len(ood)) if ood else None
            out[cfg] = agg
        return out

    def export(self, run_id: str, rows: list[dict], result: dict) -> Path:
        d = self.s.eval_dir / "results" / run_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), "utf-8")
        cols = sorted({k for r in rows for k in r})
        with (d / "raw_runs.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        with (d / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            metrics = sorted({m for cfg in result["summary"].values() for m in cfg
                              if isinstance(cfg[m], dict) and "mean" in cfg[m]})
            w.writerow(["config", *[f"{m}_mean" for m in metrics], *[f"{m}_std" for m in metrics],
                        "non_answer_rate_in_domain", "ood_rejection_accuracy"])
            for cfg, agg in result["summary"].items():
                w.writerow([cfg, *[(agg.get(m) or {}).get("mean") for m in metrics],
                            *[(agg.get(m) or {}).get("std") for m in metrics],
                            agg.get("non_answer_rate_in_domain"), agg.get("ood_rejection_accuracy")])
        return d

    def list_runs(self) -> list[str]:
        base = self.s.eval_dir / "results"
        return sorted((p.name for p in base.iterdir() if (p / "results.json").exists()), reverse=True) \
            if base.exists() else []

    def load_run(self, run_id: str) -> dict | None:
        if not run_id.replace("_", "").isalnum():
            return None
        p = self.s.eval_dir / "results" / run_id / "results.json"
        return json.loads(p.read_text("utf-8")) if p.exists() else None
