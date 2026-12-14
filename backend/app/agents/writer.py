"""F10 — Agent Rédacteur : synthèse scientifique à partir des seules sources fournies."""
from __future__ import annotations

from app.llm.ollama_client import OllamaClient
from app.schemas import Candidate, ContradictionResult

INSUFFICIENT = "INSUFFICIENT_EVIDENCE"

SYSTEM = f"""You are a scientific writing assistant. Write a concise, structured academic synthesis answering the
question USING ONLY the SOURCES given below. Strict rules:
1. Every sentence must end with one or more citations in square brackets using the exact paper id, e.g. [2005.11401]
   or [2005.11401, 2312.10997]. Facts that come from the GRAPH CONTEXT section must cite [graph] plus the paper ids.
2. Never cite an id that is not in the SOURCES. Never invent papers, numbers, authors or results.
3. Paraphrase; never copy more than 8 consecutive words from a source.
4. Do not add knowledge from your own memory. If the sources do not contain enough information to answer, reply with
   exactly: {INSUFFICIENT}
5. If sources disagree or agree, say so only if it is stated in VERIFIED RELATIONSHIPS or clearly stated in the sources;
   keep evidence (what the papers report) separate from interpretation (hedge with "suggests", "indicates").
6. 4 to 8 sentences. No headings, no bullet points, no preamble."""


def format_sources(cands: list[Candidate]) -> str:
    blocks = []
    for c in cands:
        blocks.append(f"[{c.paper_id}] {c.title} ({c.year}; {', '.join(c.authors[:4])})\nAbstract: {c.abstract}")
    return "\n\n".join(blocks)


def format_relationships(items: list[ContradictionResult]) -> str:
    lines = []
    for r in items:
        if r.classification.value in ("CONVERGENT", "CONTRADICTORY") and r.verification_status == "verified":
            lines.append(f"- [{r.paper_a}] and [{r.paper_b}] are {r.classification.value} "
                         f"(confidence {r.confidence:.2f}): {r.explanation}")
    return "\n".join(lines)


class Writer:
    def __init__(self, llm: OllamaClient):
        self.llm = llm

    def build_prompt(self, question: str, sources: list[Candidate], graph_text: str = "",
                     relationships: str = "") -> str:
        parts = [f"QUESTION: {question}", "SOURCES:\n" + format_sources(sources)]
        if graph_text:
            parts.append("GRAPH CONTEXT (relations stored in the knowledge graph):\n" + graph_text)
        if relationships:
            parts.append("VERIFIED RELATIONSHIPS BETWEEN PAPERS:\n" + relationships)
        return "\n\n".join(parts)

    def write(self, question: str, sources: list[Candidate], graph_text: str = "",
              relationships: str = "") -> str:
        if not sources:
            return INSUFFICIENT
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": self.build_prompt(question, sources, graph_text, relationships)}]
        return self.llm.chat(msgs, role="writer", temperature=0.1, max_tokens=700).strip()
