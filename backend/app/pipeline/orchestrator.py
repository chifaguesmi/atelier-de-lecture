"""F13 — Orchestration LangGraph : état partagé, transitions explicites, composants activables.

Les 4 configurations exécutent des pipelines RÉELLEMENT différents (graphes LangGraph distincts) :
  vector_rag         : retrieve(dense) -> write
  hybrid_rag         : retrieve(dense+BM25+RRF+rerank) -> write
  graph_rag          : retrieve(hybrid) -> graph (contexte + voisins injectés) -> write
  agentic_graph_rag  : plan -> retrieve(hybrid) -> graph -> contradictions -> write -> verify
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from app.agents.contradiction import ContradictionAgent
from app.agents.graph_agent import GraphAgent, GraphResult
from app.agents.planner import Planner
from app.agents.verifier import NON_ANSWER_TEXT, Verifier
from app.agents.writer import INSUFFICIENT, Writer, format_relationships
from app.errors import AppError, EmptyCorpusError
from app.schemas import (
    AskRequest,
    AskResponse,
    Candidate,
    ContradictionResult,
    Plan,
    RagConfig,
    SourceRef,
    VerificationResult,
)
from app.services import Services
from app.tracing.tracer import Trace

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Flags:
    planner: bool
    hybrid: bool
    graph: bool
    contradictions: bool
    verify: bool


CONFIG_FLAGS: dict[RagConfig, Flags] = {
    RagConfig.VECTOR: Flags(False, False, False, False, False),
    RagConfig.HYBRID: Flags(False, True, False, False, False),
    RagConfig.GRAPH: Flags(False, True, True, False, False),
    RagConfig.AGENTIC: Flags(True, True, True, True, True),
}


class State(TypedDict, total=False):
    question: str
    top_k: int
    plan: Plan | None
    search_query: str
    candidates: list[Candidate]
    sources: list[Candidate]
    graph: GraphResult | None
    contradictions: list[ContradictionResult]
    draft: str
    verification: VerificationResult | None
    stop_reason: str | None
    errors: list[str]
    timings: dict[str, int]


class RagPipeline:
    def __init__(self, svc: Services):
        self.svc = svc
        self.planner = Planner(svc.llm)
        self.writer = Writer(svc.llm)
        self.verifier = Verifier(svc.llm, svc.embedder, svc.settings)
        self.graph_agent = GraphAgent(svc.graph, svc.corpus)
        self.contra = ContradictionAgent(svc.llm, svc.graph, svc.embedder, svc.settings)
        self._compiled: dict[tuple, Any] = {}

    # ---------------------------------------------------------------- nœuds
    def _node(self, name: str, trace: Trace, fn: Callable[[State], dict]) -> Callable[[State], dict]:
        def run(state: State) -> dict:
            t0 = time.perf_counter()
            try:
                update = fn(state)
            except AppError as exc:
                trace.error(name, exc.message)
                raise
            except Exception as exc:
                trace.error(name, repr(exc))
                raise
            ms = int((time.perf_counter() - t0) * 1000)
            timings = dict(state.get("timings", {}))
            timings[name] = ms
            update["timings"] = timings
            return update
        return run

    def _plan(self, trace: Trace):
        def fn(st: State) -> dict:
            plan = self.planner.plan(st["question"])
            trace.event("planner", "output", plan.model_dump())
            update: dict = {"plan": plan, "search_query": plan.search_query}
            if not plan.is_in_domain:
                update["stop_reason"] = ("Question hors du périmètre du corpus (informatique : cs.CL, cs.AI, "
                                         "cs.IR). / Out of scope for this corpus.")
            elif plan.is_vague:
                update["stop_reason"] = plan.clarification or "Question trop vague : précisez le sujet technique."
            return update
        return fn

    def _retrieve(self, trace: Trace, flags: Flags):
        def fn(st: State) -> dict:
            if self.svc.corpus.count() == 0 and self.svc.bm25.bm25 is None and self.svc.vector.count() == 0:
                raise EmptyCorpusError("Le corpus est vide : lancez l'ingestion (POST /ingest).")
            q = st.get("search_query") or st["question"]
            k = st["top_k"]
            trace.event("retrieval", "config", {"mode": "hybrid+rerank" if flags.hybrid else "dense-only",
                                                 "query": q, "top_k": k,
                                                 "dense_candidates": self.svc.settings.dense_candidates,
                                                 "bm25_candidates": self.svc.settings.bm25_candidates,
                                                 "rrf_k": self.svc.settings.rrf_k})
            cands = self.svc.retriever.hybrid(q, k) if flags.hybrid else self.svc.retriever.vector_only(q, k)
            trace.event("retrieval", "results", [
                {"paper_id": c.paper_id, "score": c.score, "dense_rank": c.dense_rank, "bm25_rank": c.bm25_rank,
                 "rerank_score": c.rerank_score} for c in cands])
            update: dict = {"candidates": cands, "sources": list(cands)}
            floor = self.svc.settings.min_relevance_score
            if flags.hybrid and cands and (cands[0].rerank_score or 0.0) < floor:
                update["stop_reason"] = "Aucun article du corpus n'est suffisamment pertinent pour cette question."
            return update
        return fn

    def _graph(self, trace: Trace):
        def fn(st: State) -> dict:
            try:
                res = self.graph_agent.run(st["candidates"], expansion=self.svc.settings.graph_expansion)
            except Exception as exc:  # noqa: BLE001 — graphe indisponible : dégradation signalée, pas silencieuse
                trace.error("graph", f"graphe indisponible: {exc}")
                errs = list(st.get("errors", [])) + [f"graph: {exc}"]
                return {"graph": GraphResult(), "errors": errs}
            trace.event("graph", "context", {"context": res.context, "text": res.text,
                                              "expansion": [c.paper_id for c in res.expansion],
                                              "nodes": len(res.subgraph["nodes"]),
                                              "edges": len(res.subgraph["edges"])})
            known = {c.paper_id for c in st["sources"]}
            sources = st["sources"] + [c for c in res.expansion if c.paper_id not in known]
            return {"graph": res, "sources": sources}
        return fn

    def _contradictions(self, trace: Trace):
        def fn(st: State) -> dict:
            res = self.contra.analyse(st["candidates"])
            trace.event("contradictions", "analysis", [r.model_dump(mode="json") for r in res])
            return {"contradictions": res}
        return fn

    def _write(self, trace: Trace, flags: Flags):
        def fn(st: State) -> dict:
            g: GraphResult | None = st.get("graph")
            rel = format_relationships(st.get("contradictions", []))
            draft = self.writer.write(st["question"], st["sources"], g.text if g else "", rel)
            trace.event("writer", "draft", {"draft": draft, "graph_context_used": bool(g and g.text),
                                             "sources": [c.paper_id for c in st["sources"]]})
            return {"draft": draft}
        return fn

    def _verify(self, trace: Trace):
        def fn(st: State) -> dict:
            g: GraphResult | None = st.get("graph")
            v = self.verifier.verify(st["draft"], st["sources"], g.text if g else "")
            trace.event("verifier", "decisions", {
                "method": v.method, "grounding_rate": v.grounding_rate, "non_answer": v.non_answer,
                "accepted": [x.model_dump() for x in v.verdicts if x.supported],
                "rejected": [x.model_dump() for x in v.verdicts if not x.supported]})
            return {"verification": v}
        return fn

    # ---------------------------------------------------------------- graphe LangGraph
    def _build(self, flags: Flags, trace: Trace):
        order: list[tuple[str, Callable]] = []
        if flags.planner:
            order.append(("plan", self._plan(trace)))
        order.append(("retrieve", self._retrieve(trace, flags)))
        if flags.graph:
            order.append(("graph", self._graph(trace)))
        if flags.contradictions:
            order.append(("contradictions", self._contradictions(trace)))
        order.append(("write", self._write(trace, flags)))
        if flags.verify:
            order.append(("verify", self._verify(trace)))
        sg = StateGraph(State)
        for name, fn in order:
            sg.add_node(name, self._node(name, trace, fn))
        sg.set_entry_point(order[0][0])
        names = [n for n, _ in order]
        for i, name in enumerate(names):
            nxt = names[i + 1] if i + 1 < len(names) else END
            # transition explicite : arrêt anticipé (hors périmètre / question vague / rien de pertinent)
            sg.add_conditional_edges(name, lambda st, nxt=nxt: END if st.get("stop_reason") else nxt,
                                     {END: END, nxt: nxt} if nxt != END else {END: END})
        return sg.compile()

    # ---------------------------------------------------------------- API publique
    def ask(self, req: AskRequest, trace: Trace | None = None) -> AskResponse:
        flags = CONFIG_FLAGS[req.config]
        if req.detect_contradictions is not None and flags.verify:
            flags = Flags(flags.planner, flags.hybrid, flags.graph, bool(req.detect_contradictions), flags.verify)
        trace = trace or Trace(req.question, req.config.value)
        top_k = req.top_k or self.svc.settings.top_k
        trace.event("pipeline", "start", {"question": req.question, "config": req.config.value,
                                            "flags": flags.__dict__, "top_k": top_k})
        t0 = time.perf_counter()
        state: State = {"question": req.question, "top_k": top_k, "errors": [], "timings": {},
                        "contradictions": [], "stop_reason": None}
        try:
            final: State = self._build(flags, trace).invoke(state)
        except AppError:
            self.svc.traces.save(trace, {"error": True})
            raise
        except Exception as exc:
            trace.error("pipeline", repr(exc))
            self.svc.traces.save(trace, {"error": True})
            raise
        resp = self._response(req, final, trace, int((time.perf_counter() - t0) * 1000))
        trace.event("pipeline", "final", {"answer": resp.answer, "non_answer": resp.non_answer})
        self.svc.traces.save(trace, resp.model_dump(mode="json"))
        return resp

    def _response(self, req: AskRequest, st: State, trace: Trace, ms: int) -> AskResponse:
        v: VerificationResult | None = st.get("verification")
        g: GraphResult | None = st.get("graph")
        draft = st.get("draft", "")
        reason = st.get("stop_reason")
        non_answer, answer = False, draft
        if reason:
            non_answer, answer = True, reason
        elif v is not None:
            non_answer, answer = v.non_answer, v.final_answer
            if v.non_answer:
                reason = "Aucune affirmation suffisamment soutenue par les sources."
        elif draft.strip().upper().startswith(INSUFFICIENT) or not st.get("sources"):
            non_answer, answer, reason = True, NON_ANSWER_TEXT, "Le rédacteur a jugé les sources insuffisantes."
        cited = {i for vd in (v.verdicts if v else []) for i in vd.cited_paper_ids}
        for src in re_cites(draft):
            cited.add(src)
        srcs = [SourceRef(paper_id=c.paper_id, title=c.title, authors=c.authors, year=c.year,
                          abs_url=f"https://arxiv.org/abs/{c.paper_id}", score=c.rerank_score or c.score)
                for c in st.get("sources", [])]
        graph_json = g.subgraph if g else {"nodes": [], "edges": []}
        contra = st.get("contradictions", [])
        # reporter les relations vérifiées sur le graphe affiché
        for r in contra:
            if r.verification_status == "verified" and r.classification.value in ("CONVERGENT", "CONTRADICTORY"):
                graph_json["edges"].append({"source": f"paper:{r.paper_a}", "target": f"paper:{r.paper_b}",
                                            "type": "CONTRADICTS" if r.classification.value == "CONTRADICTORY"
                                            else "CONVERGES_WITH", "confidence": r.confidence})
        return AskResponse(
            trace_id=trace.trace_id, config=req.config, question=req.question,
            search_query=st.get("search_query") or req.question, answer=answer, draft_answer=draft,
            non_answer=non_answer, non_answer_reason=reason if non_answer else None,
            grounding_rate=v.grounding_rate if v else None,
            verdicts=v.verdicts if v else [], rejected_claims=[x for x in (v.verdicts if v else []) if not x.supported],
            sources=srcs, candidates=st.get("candidates", []), graph=graph_json,
            graph_context=g.text if g else "", contradictions=contra, plan=st.get("plan"),
            duration_ms=ms, timings_ms=st.get("timings", {}), errors=list(trace.errors))


def re_cites(text: str) -> list[str]:
    from app.agents.common import extract_citations
    return [c for c in extract_citations(text) if c != "graph"]
