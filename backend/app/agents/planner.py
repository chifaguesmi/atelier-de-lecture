"""F8 — Agent Planificateur : comprend la question et produit une requête technique EN ANGLAIS."""
from __future__ import annotations

import logging
import re
from typing import Literal

from pydantic import BaseModel, Field

from app.llm.ollama_client import OllamaClient
from app.schemas import Plan

log = logging.getLogger(__name__)

FR_WORDS = set(["le", "la", "les", "des", "une", "un", "est", "sont", "quelle", "quelles", "quel", "quels", "quoi", "comment", "pourquoi", "entre", "dans", "pour", "avec", "sans", "sur", "par", "du", "de", "et", "ou", "que", "qui", "limites", "méthodes", "différence", "apport", "rôle"])

SYSTEM = """You are the Planner of a scientific literature assistant. The indexed corpus contains ONLY arXiv papers
in computer science: cs.CL (NLP), cs.AI, cs.IR (information retrieval).
Analyse the user's question and answer with ONE JSON object with exactly these keys:
- "language": ISO code of the user's question language (e.g. "en", "fr")
- "intent": one of "lookup","comparison","multi_hop","contradiction","out_of_scope","vague"
- "concepts": list of 2-6 key technical concepts, in English
- "search_query": an optimised keyword-style search query IN ENGLISH, technical vocabulary of papers.
   If the question is not in English, translate it. Never include author names or paper titles you are unsure of.
- "is_multi_hop": true if answering requires relating several papers (compare, contrast, evolution, limits across works)
- "is_vague": true if the question is too vague to search (single word, no technical content)
- "is_in_domain": false if the question is clearly outside computer-science research (cooking, sports, medicine...)
- "clarification": a short clarification question in the user's language if is_vague, else null
Do NOT answer the question. Do NOT invent papers or facts."""


class PlannerOut(BaseModel):
    language: str = "en"
    intent: Literal["lookup", "comparison", "multi_hop", "contradiction", "out_of_scope", "vague"] = "lookup"
    concepts: list[str] = Field(default_factory=list)
    search_query: str
    is_multi_hop: bool = False
    is_vague: bool = False
    is_in_domain: bool = True
    clarification: str | None = None


def looks_english(text: str) -> bool:
    words = re.findall(r"[a-zà-ÿ]+", text.lower())
    if not words:
        return True
    fr = sum(w in FR_WORDS for w in words)
    accents = len(re.findall(r"[àâçéèêëîïôûùüÿœ]", text.lower()))
    return fr / len(words) < 0.15 and accents == 0


class Planner:
    def __init__(self, llm: OllamaClient):
        self.llm = llm

    def plan(self, question: str, force_strategy: str | None = None) -> Plan:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        out = self.llm.chat_json(msgs, PlannerOut, role="planner")
        if not looks_english(out.search_query):
            msgs += [{"role": "assistant", "content": out.model_dump_json()},
                     {"role": "user", "content": "The search_query MUST be written in English. "
                                                  "Return the corrected JSON."}]
            out = self.llm.chat_json(msgs, PlannerOut, role="planner")
        query = out.search_query.strip()
        if not looks_english(query):
            # dernier recours : concepts anglais ; sinon on signale l'échec plutôt que d'inventer
            eng = " ".join(c for c in out.concepts if looks_english(c))
            query = eng or query
            log.warning("requête non anglaise après correction: %s", query)
        strategy = force_strategy or ("graph" if (out.is_multi_hop or out.intent in ("comparison", "multi_hop",
                                                                                     "contradiction")) else "hybrid")
        return Plan(original_question=question, language=out.language, intent=out.intent, concepts=out.concepts,
                    search_query=query, is_multi_hop=out.is_multi_hop, is_vague=out.is_vague,
                    is_in_domain=out.is_in_domain and out.intent != "out_of_scope",
                    retrieval_strategy=strategy, clarification=out.clarification)  # type: ignore[arg-type]
