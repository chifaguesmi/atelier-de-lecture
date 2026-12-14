"""F12 — Détection de contradictions / convergences, ancrée dans le graphe de connaissances.

Pipeline : paires candidates (liens du graphe + similarité) -> extraction des affirmations ->
comparaison en tenant compte du contexte expérimental (juge LLM local) -> contrôle mécanique des preuves ->
enregistrement de la relation dans le graphe.
"""
from __future__ import annotations

import hashlib
import logging
from itertools import combinations

from pydantic import BaseModel, Field

from app.agents.common import quote_in_source
from app.config import Settings, get_settings
from app.embeddings import Embedder, cosine
from app.graph.base import GraphStore
from app.llm.ollama_client import OllamaClient
from app.schemas import Candidate, ContradictionLabel, ContradictionResult

log = logging.getLogger(__name__)

SYSTEM = """You compare TWO scientific papers (title + abstract). Work step by step and return ONE JSON object:
{"claim_a": main finding of paper A relevant to the common topic (one sentence, paraphrased),
 "claim_b": same for paper B,
 "evidence_a": exact quote (max 40 words) copied from abstract A supporting claim_a,
 "evidence_b": exact quote copied from abstract B supporting claim_b,
 "context_differences": list of short strings: differences in dataset, task, method, baseline, metric or setting,
 "classification": "CONVERGENT" | "CONTRADICTORY" | "UNRELATED" | "INSUFFICIENT_EVIDENCE",
 "explanation": "2 sentences max",
 "confidence": number 0-1}
Definitions: CONVERGENT = the papers reach compatible conclusions about the same question.
CONTRADICTORY = about the SAME question, metric and comparable setting, the papers reach INCOMPATIBLE conclusions.
Different numbers, datasets or conditions are NOT a contradiction by themselves: if differences in context could
explain the divergence, answer INSUFFICIENT_EVIDENCE. UNRELATED = different questions.
Never invent findings that are not in the abstracts."""


class PairJudgement(BaseModel):
    claim_a: str = ""
    claim_b: str = ""
    evidence_a: str = ""
    evidence_b: str = ""
    context_differences: list[str] = Field(default_factory=list)
    classification: ContradictionLabel
    explanation: str = ""
    confidence: float = 0.0


class ContradictionAgent:
    def __init__(self, llm: OllamaClient, graph: GraphStore, embedder: Embedder, settings: Settings | None = None):
        self.llm, self.graph, self.embedder = llm, graph, embedder
        self.s = settings or get_settings()

    # ------------------------------------------------------------ paires candidates
    def candidate_pairs(self, papers: list[Candidate], max_pairs: int | None = None) -> list[dict]:
        max_pairs = max_pairs or self.s.contradiction_max_pairs
        if len(papers) < 2:
            return []
        vecs = self.embedder.embed_texts([f"{p.title}. {p.abstract}" for p in papers])
        graph_pairs: dict[tuple[str, str], list[str]] = {}
        try:
            for gp in self.graph.candidate_pairs([p.paper_id for p in papers]):
                graph_pairs[tuple(sorted((gp["a"], gp["b"])))] = gp["via"]
        except Exception as exc:  # noqa: BLE001
            log.warning("graphe indisponible pour la sélection de paires: %s", exc)
        scored = []
        for i, j in combinations(range(len(papers)), 2):
            a, b = papers[i], papers[j]
            sim = cosine(vecs[i], vecs[j])
            via = graph_pairs.get(tuple(sorted((a.paper_id, b.paper_id))), [])
            if sim >= self.s.contradiction_min_similarity or via:
                scored.append({"a": a, "b": b, "similarity": sim, "via": via, "rank": sim + (0.3 if via else 0.0)})
        scored.sort(key=lambda d: d["rank"], reverse=True)
        return scored[:max_pairs]

    # ------------------------------------------------------------ jugement d'une paire
    def judge_pair(self, a: Candidate, b: Candidate, via: list[str] | None = None) -> ContradictionResult:
        via = via or []
        user = (f"PAPER A [{a.paper_id}] {a.title}\nAbstract: {a.abstract}\n\n"
                f"PAPER B [{b.paper_id}] {b.title}\nAbstract: {b.abstract}")
        res = ContradictionResult(paper_a=a.paper_id, paper_b=b.paper_id, title_a=a.title, title_b=b.title,
                                  classification=ContradictionLabel.INSUFFICIENT_EVIDENCE,
                                  graph_relationship=", ".join(via) or "aucun lien direct dans le graphe")
        try:
            j = self.llm.chat_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                   PairJudgement, role="judge", temperature=0.0)
        except Exception as exc:  # noqa: BLE001
            res.explanation = f"analyse impossible: {exc}"
            res.verification_status = "rejected"
            return res
        label = j.classification
        conf = max(0.0, min(1.0, j.confidence))
        ev_a_ok = quote_in_source(j.evidence_a, a.abstract + " " + a.title)
        ev_b_ok = quote_in_source(j.evidence_b, b.abstract + " " + b.title)
        notes = []
        status = "verified" if (ev_a_ok and ev_b_ok) else "unverified"
        if label in (ContradictionLabel.CONVERGENT, ContradictionLabel.CONTRADICTORY):
            if status != "verified":
                notes.append("preuves non retrouvées mot pour mot dans les résumés")
                label, status = ContradictionLabel.INSUFFICIENT_EVIDENCE, "rejected"
            elif conf < self.s.contradiction_min_confidence:
                notes.append("confiance trop faible")
                label = ContradictionLabel.INSUFFICIENT_EVIDENCE
            elif label == ContradictionLabel.CONTRADICTORY and j.context_differences and conf < 0.8:
                notes.append("contextes expérimentaux différents : contradiction non établie")
                label = ContradictionLabel.INSUFFICIENT_EVIDENCE
        res.claim_a, res.claim_b = j.claim_a, j.claim_b
        res.evidence_a, res.evidence_b = j.evidence_a, j.evidence_b
        res.classification, res.confidence = label, round(conf, 3)
        res.explanation = (j.explanation + (" [" + "; ".join(notes) + "]" if notes else "")).strip()
        res.verification_status = status  # type: ignore[assignment]
        res.context_differences = j.context_differences
        return res

    def persist(self, res: ContradictionResult) -> None:
        """Écrit la relation dans le graphe (uniquement CONVERGENT/CONTRADICTORY vérifiés)."""
        if res.verification_status != "verified":
            return
        rel = {"CONVERGENT": "CONVERGES_WITH", "CONTRADICTORY": "CONTRADICTS"}.get(res.classification.value)
        if not rel:
            return
        try:
            self.graph.add_relation(res.paper_a, res.paper_b, rel,
                                    {"confidence": res.confidence, "explanation": res.explanation[:500]})
            for pid, claim in ((res.paper_a, res.claim_a), (res.paper_b, res.claim_b)):
                if claim:
                    cid = hashlib.sha1(f"{pid}:{claim}".encode()).hexdigest()[:16]
                    self.graph.add_claim(pid, cid, claim)
        except Exception as exc:  # noqa: BLE001
            log.warning("écriture de la relation impossible: %s", exc)

    def analyse(self, papers: list[Candidate], max_pairs: int | None = None,
                persist: bool = True) -> list[ContradictionResult]:
        out = []
        for pair in self.candidate_pairs(papers, max_pairs):
            r = self.judge_pair(pair["a"], pair["b"], pair["via"])
            if persist:
                self.persist(r)
            out.append(r)
        return out
