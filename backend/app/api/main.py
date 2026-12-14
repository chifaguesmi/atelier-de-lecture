"""F13 — API FastAPI : routes, validation Pydantic, gestion d'erreurs centralisée, request IDs."""
from __future__ import annotations

import logging
import time
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.jobs import JobManager
from app.config import get_settings
from app.errors import AppError, NotFoundError
from app.evaluation.dataset import load_dataset
from app.evaluation.runner import EvaluationRunner
from app.ingestion.pipeline import run_ingestion
from app.logging_utils import new_id, request_id_var, setup_logging
from app.pipeline.orchestrator import CONFIG_FLAGS, RagPipeline
from app.schemas import (
    AskRequest,
    AskResponse,
    Candidate,
    ContradictionRequest,
    EvaluateRequest,
    IngestRequest,
)
from app.services import Services, build_services

log = logging.getLogger("api")
VERSION = "1.0.0"


def create_app(services: Services | None = None) -> FastAPI:
    setup_logging()
    app = FastAPI(title="Agentic Scientific Discovery — GraphRAG local", version=VERSION,
                  description="Recherche hybride + graphe de connaissances + agents, 100 % local (Ollama).")
    s = get_settings()
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in s.cors_origins.split(",")],
                       allow_methods=["*"], allow_headers=["*"], expose_headers=["X-Request-ID"])
    holder: dict = {"svc": services, "pipeline": None, "runner": None}
    jobs = JobManager()

    def svc() -> Services:
        if holder["svc"] is None:
            holder["svc"] = build_services()
        return holder["svc"]

    def pipeline() -> RagPipeline:
        if holder["pipeline"] is None:
            holder["pipeline"] = RagPipeline(svc())
        return holder["pipeline"]

    def runner() -> EvaluationRunner:
        if holder["runner"] is None:
            holder["runner"] = EvaluationRunner(svc(), pipeline())
        return holder["runner"]

    @app.middleware("http")
    async def request_id_mw(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or new_id()
        request_id_var.set(rid)
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        log.info("%s %s -> %s (%d ms)", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - t0) * 1000)
        return response

    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError):
        return JSONResponse(status_code=exc.status_code, content={
            "error": exc.code, "message": exc.message, "details": exc.details, "request_id": request_id_var.get()})

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"error": "validation_error", "message": "Requête invalide",
                                                      "details": exc.errors(), "request_id": request_id_var.get()})

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        log.exception("erreur non gérée")
        return JSONResponse(status_code=500, content={"error": "internal_error", "message": "Erreur interne",
                                                      "request_id": request_id_var.get()})

    # ------------------------------------------------------------ santé
    @app.get("/health")
    def health():
        sv = svc()
        return {"status": "ok", "version": VERSION, "papers": sv.corpus.count(),
                "inference": "local (Ollama)", "external_llm_api": False}

    @app.get("/check/qdrant")
    def check_qdrant():
        return svc().vector.ping()

    @app.get("/check/neo4j")
    def check_neo4j():
        return {**svc().graph.ping(), "validation": _safe(lambda: svc().graph.validate()),
                "stats": _safe(lambda: svc().graph.stats())}

    @app.get("/check/llm")
    def check_llm():
        return svc().llm.ping()

    @app.get("/check/models")
    def check_models():
        sv = svc()
        return {"ollama": sv.llm.models_status(), "embedding": sv.embedder.info(),
                "reranker": {"backend": sv.settings.reranker_backend, "model": sv.settings.reranker_model},
                "verification_mode": sv.settings.verification_mode}

    # ------------------------------------------------------------ question / réponse
    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest):
        return pipeline().ask(req)

    @app.get("/configs")
    def configs():
        return [{"id": c.value, **f.__dict__} for c, f in CONFIG_FLAGS.items()]

    # ------------------------------------------------------------ ingestion (tâche de fond)
    @app.post("/ingest", status_code=202)
    def ingest(req: IngestRequest):
        sv = svc()
        job = jobs.submit("ingest", lambda: run_ingestion(req, sv.corpus, sv.vector, sv.bm25, sv.graph, sv.settings))
        return {"job_id": job["job_id"], "status": job["status"]}

    @app.get("/jobs")
    def list_jobs():
        return jobs.list()

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str):
        j = jobs.get(job_id)
        if not j:
            raise NotFoundError(f"tâche inconnue: {job_id}")
        return {k: v for k, v in j.items() if k != "trace"}

    # ------------------------------------------------------------ corpus
    @app.get("/papers")
    def papers(q: str = "", category: str | None = None, year_min: int | None = None, year_max: int | None = None,
               limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
        total, items = svc().corpus.search(q, category, year_min, year_max, limit, offset)
        return {"total": total, "items": [p.model_dump(exclude={"text"}) for p in items]}

    @app.get("/papers/{paper_id:path}")
    def paper(paper_id: str):
        sv = svc()
        p = sv.corpus.get(paper_id)
        if not p:
            raise NotFoundError(f"article introuvable: {paper_id}")
        ctx = _safe(lambda: sv.graph.get_context([paper_id], max_neighbors=10))
        return {"paper": p.model_dump(exclude={"text"}), "graph_context": ctx}

    @app.get("/graph")
    def graph(paper_ids: str = "", limit: int = Query(150, ge=1, le=1000)):
        sv = svc()
        ids = [i for i in paper_ids.split(",") if i]
        return sv.graph.subgraph(ids, max_neighbors=10) if ids else sv.graph.full_graph(limit)

    # ------------------------------------------------------------ contradictions
    @app.post("/contradictions")
    def contradictions(req: ContradictionRequest):
        from app.agents.contradiction import ContradictionAgent

        sv = svc()
        agent = ContradictionAgent(sv.llm, sv.graph, sv.embedder, sv.settings)
        mk = lambda p: Candidate(paper_id=p.paper_id, title=p.title, abstract=p.abstract,
                                 authors=p.authors, year=p.year)
        if req.paper_a and req.paper_b:
            pa, pb = sv.corpus.get(req.paper_a), sv.corpus.get(req.paper_b)
            if not pa or not pb:
                raise NotFoundError("un des articles est absent du corpus")
            via = [v for gp in sv.graph.candidate_pairs([pa.paper_id, pb.paper_id]) for v in gp["via"]]
            r = agent.judge_pair(mk(pa), mk(pb), via)
            agent.persist(r)
            return {"results": [r.model_dump(mode="json")]}
        if req.question:
            cands = sv.retriever.hybrid(req.question, sv.settings.top_k)
            res = agent.analyse(cands, req.max_pairs)
            return {"results": [r.model_dump(mode="json") for r in res], "papers": [c.paper_id for c in cands]}
        raise NotFoundError("fournir (paper_a, paper_b) ou une question")

    # ------------------------------------------------------------ traces
    @app.get("/traces")
    def list_traces(limit: int = Query(50, ge=1, le=500)):
        return svc().traces.list(limit)

    @app.get("/traces/{trace_id}")
    def trace(trace_id: str):
        t = svc().traces.get(trace_id)
        if not t:
            raise NotFoundError(f"trace introuvable: {trace_id}")
        return t

    # ------------------------------------------------------------ évaluation
    @app.post("/evaluate", status_code=202)
    def evaluate(req: EvaluateRequest):
        ds = load_dataset(req.dataset, svc().settings)
        r = runner()
        job = jobs.submit("evaluate", lambda: r.run(ds, req.configs, req.repetitions, req.limit, use_ragas=req.use_ragas))
        return {"job_id": job["job_id"], "status": job["status"]}

    @app.get("/evaluation/progress")
    def eval_progress():
        return runner().progress

    @app.get("/evaluation/results")
    def eval_results(run_id: str | None = None):
        r = runner()
        runs = r.list_runs()
        if not runs:
            return {"runs": [], "status": "pending", "message": "Aucune évaluation exécutée pour l'instant."}
        chosen = run_id or runs[0]
        data = r.load_run(chosen)
        if data is None:
            raise NotFoundError(f"évaluation introuvable: {chosen}")
        return {"runs": runs, "run_id": chosen, "result": data}

    # ------------------------------------------------------------ frontend compilé (facultatif)
    dist = Path(__file__).resolve().parents[3] / "frontend" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


def _safe(fn):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


app = None


def get_app() -> FastAPI:  # pour `uvicorn app.api.main:get_app --factory`
    return create_app()
