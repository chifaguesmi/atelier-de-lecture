"""F11 — Agent Vérificateur : vérification AU NIVEAU DE CHAQUE AFFIRMATION.

La similarité d'embeddings ne prouve pas l'implication logique. Mode par défaut = juge LLM local qui doit
fournir une citation exacte de la source (contrôlée mécaniquement). Modes alternatifs : NLI local, similarité.
"""
from __future__ import annotations

import logging

from pydantic import BaseModel

from app.agents.common import (
    extract_citations,
    quote_in_source,
    split_claims,
    strip_citations,
)
from app.agents.writer import INSUFFICIENT
from app.config import Settings, get_settings
from app.embeddings import Embedder, cosine
from app.llm.ollama_client import OllamaClient
from app.schemas import Candidate, ClaimVerdict, VerificationResult

log = logging.getLogger(__name__)

NON_ANSWER_TEXT = ("Les sources du corpus ne contiennent pas d'éléments suffisamment solides pour répondre "
                   "de façon fiable à cette question. / The corpus does not contain sufficiently supported "
                   "evidence to answer this question reliably.")

JUDGE_SYSTEM = """You are a strict fact-checker (natural language inference). Decide whether the SOURCE text
ENTAILS the CLAIM. Rules: being on the same topic is NOT enough; numbers, directions of effect and named methods
in the claim must match the source. Answer ONE JSON object:
{"verdict": "entailed" | "partially" | "not_supported" | "contradicted",
 "score": number between 0 and 1 (confidence that the claim is fully supported),
 "evidence_quote": "an exact quote (max 40 words) copied from the SOURCE that supports the claim, or an empty string",
 "explanation": "one short sentence"}"""


class JudgeOut(BaseModel):
    verdict: str
    score: float = 0.0
    evidence_quote: str = ""
    explanation: str = ""


class Verifier:
    def __init__(self, llm: OllamaClient, embedder: Embedder, settings: Settings | None = None):
        self.llm, self.embedder = llm, embedder
        self.s = settings or get_settings()
        self._nli = None

    # ------------------------------------------------------------------ modes
    def _judge_llm(self, claim: str, evidence: str) -> JudgeOut:
        msgs = [{"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": f"CLAIM: {claim}\n\nSOURCE:\n{evidence}"}]
        return self.llm.chat_json(msgs, JudgeOut, role="verifier", temperature=0.0)

    def _judge_nli(self, claim: str, evidence: str) -> JudgeOut:
        import numpy as np

        if self._nli is None:
            if not self.s.nli_model:
                raise RuntimeError("NLI_MODEL non configuré")
            from sentence_transformers import CrossEncoder
            self._nli = CrossEncoder(self.s.nli_model, device=self.s.device)
        logits = np.asarray(self._nli.predict([(evidence, claim)]))[0]
        probs = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
        # ordre des labels des cross-encoders NLI de sentence-transformers : contradiction, entailment, neutral
        ent = float(probs[1])
        return JudgeOut(verdict="entailed" if ent >= self.s.support_threshold else "not_supported", score=ent,
                        explanation=f"NLI entailment probability {ent:.2f}")

    # ------------------------------------------------------------------ évidence
    def _pick_sources(self, claim: str, cited: list[str], allowed: dict[str, Candidate],
                      graph_text: str) -> tuple[list[str], str | None]:
        """Retourne (ids des sources à examiner, raison de rejet éventuelle)."""
        paper_cites = [c for c in cited if c != "graph"]
        unknown = [c for c in paper_cites if c not in allowed]
        if unknown:
            return [], f"citation ne correspondant à aucun article récupéré: {', '.join(unknown)}"
        if paper_cites:
            return paper_cites, None
        if cited == ["graph"] and graph_text:
            return [], None
        # affirmation sans citation : on cherche les sources les plus proches (puis on juge quand même)
        if not allowed:
            return [], "aucune source disponible"
        qv = self.embedder.embed_text(claim)
        sv = self.embedder.embed_texts([f"{c.title}. {c.abstract}" for c in allowed.values()])
        order = sorted(range(len(sv)), key=lambda i: cosine(qv, sv[i]), reverse=True)[:2]
        ids = list(allowed)
        return [ids[i] for i in order], None

    def verify_claim(self, raw_claim: str, allowed: dict[str, Candidate], graph_text: str = "") -> ClaimVerdict:
        cited = extract_citations(raw_claim)
        claim = strip_citations(raw_claim)
        ids, reject = self._pick_sources(claim, cited, allowed, graph_text)
        if reject:
            return ClaimVerdict(claim=claim, supported=False, score=0.0, cited_paper_ids=cited,
                                explanation=reject, method="citation-check")
        evidence_parts = [f"[{i}] {allowed[i].title}. {allowed[i].abstract}" for i in ids]
        if "graph" in cited and graph_text:
            evidence_parts.append("[graph] " + graph_text)
        evidence = "\n\n".join(evidence_parts)
        mode = self.s.verification_mode
        try:
            if mode == "similarity":
                cv = self.embedder.embed_text(claim)
                sims = {i: cosine(cv, self.embedder.embed_text(f"{allowed[i].title}. {allowed[i].abstract}"))
                        for i in ids}
                best = max(sims, key=sims.get) if sims else None
                sc = sims[best] if best else 0.0
                return ClaimVerdict(claim=claim, supported=sc >= self.s.grounding_threshold, score=round(sc, 3),
                                    cited_paper_ids=cited, best_paper_id=best, method="similarity",
                                    explanation="similarité cosinus (ne prouve pas l'implication logique)")
            judge = self._judge_nli(claim, evidence) if mode == "nli" else self._judge_llm(claim, evidence)
        except Exception as exc:  # noqa: BLE001 — en cas de doute, on REJETTE (jamais d'affirmation non vérifiée)
            log.error("échec de vérification: %s", exc)
            return ClaimVerdict(claim=claim, supported=False, score=0.0, cited_paper_ids=cited,
                                explanation=f"vérification impossible: {exc}", method=mode)
        score = max(0.0, min(1.0, judge.score))
        ok = judge.verdict == "entailed" and score >= self.s.support_threshold
        explanation = judge.explanation
        if ok and mode == "llm" and not quote_in_source(judge.evidence_quote, evidence):
            ok, explanation = False, "le juge n'a pas fourni de citation exacte présente dans la source"
        best = ids[0] if ids else None
        return ClaimVerdict(claim=claim, supported=ok, score=round(score, 3), cited_paper_ids=cited,
                            best_paper_id=best, evidence=judge.evidence_quote, explanation=explanation, method=mode)

    def verify(self, draft: str, sources: list[Candidate], graph_text: str = "") -> VerificationResult:
        if draft.strip().upper().startswith(INSUFFICIENT) or not sources:
            return VerificationResult(verdicts=[], grounding_rate=0.0, final_answer=NON_ANSWER_TEXT,
                                      non_answer=True, method=self.s.verification_mode)
        allowed = {c.paper_id: c for c in sources}
        verdicts = [self.verify_claim(c, allowed, graph_text) for c in split_claims(draft)]
        kept = [v for v in verdicts if v.supported]
        rate = len(kept) / len(verdicts) if verdicts else 0.0
        non_answer = len(kept) < max(1, self.s.min_supported_claims)
        final = NON_ANSWER_TEXT if non_answer else " ".join(
            f"{v.claim} [{', '.join(i for i in v.cited_paper_ids)}]" if v.cited_paper_ids else v.claim for v in kept)
        return VerificationResult(verdicts=verdicts, grounding_rate=round(rate, 3), final_answer=final,
                                  non_answer=non_answer, method=self.s.verification_mode)
