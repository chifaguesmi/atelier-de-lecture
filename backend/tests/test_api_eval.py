"""Tests de l'API HTTP (TestClient) et du cadre d'évaluation."""
import time

import pytest
from app.api.main import create_app
from app.evaluation.dataset import EvalDataset, EvalQuestion, PairAnnotation
from app.evaluation.runner import EvaluationRunner
from app.pipeline.orchestrator import RagPipeline
from app.schemas import RagConfig
from fastapi.testclient import TestClient


@pytest.fixture
def client(loaded):
    return TestClient(create_app(loaded))


def test_health_and_checks(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["papers"] == 10 and h["external_llm_api"] is False
    assert "X-Request-ID" in client.get("/health").headers
    assert client.get("/health", headers={"X-Request-ID": "abc123"}).headers["X-Request-ID"] == "abc123"
    assert client.get("/check/qdrant").json()["ok"]
    assert client.get("/check/neo4j").json()["ok"]
    assert client.get("/check/llm").json()["ok"]
    m = client.get("/check/models").json()
    assert m["ollama"]["ok"] and m["embedding"]["dim"] == 768


def test_ask_all_configs_and_validation(client):
    for cfg in ("vector_rag", "hybrid_rag", "graph_rag", "agentic_graph_rag"):
        r = client.post("/ask", json={"question": "How does dense retrieval improve open domain question answering?",
                                      "config": cfg})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["config"] == cfg and body["trace_id"] and body["sources"]
    assert client.post("/ask", json={"question": "x"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question here", "config": "nope"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question here", "top_k": 99}).status_code == 422
    assert len(client.get("/configs").json()) == 4


def test_papers_graph_contradictions_traces(client):
    d = client.get("/papers", params={"category": "cs.IR", "year_min": 2021}).json()
    assert d["total"] == 4 and all("cs.IR" in p["categories"] and p["year"] >= 2021 for p in d["items"])
    assert client.get("/papers", params={"q": "xyznet"}).json()["total"] == 1
    p = client.get("/papers/2401.00001").json()
    assert p["paper"]["title"] and "shared_authors" in p["graph_context"]
    assert client.get("/papers/9999.99999").status_code == 404
    g = client.get("/graph", params={"paper_ids": "2401.00001,2401.00002"}).json()
    assert g["nodes"] and g["edges"]
    assert client.get("/graph").json()["nodes"]
    c = client.post("/contradictions", json={"paper_a": "2401.00001", "paper_b": "2401.00003"}).json()
    assert c["results"][0]["classification"] == "CONTRADICTORY"
    c2 = client.post("/contradictions", json={"question": "dense retrieval open domain benchmark alpha"}).json()
    assert c2["results"]
    tid = client.post("/ask", json={"question": "What is XYZNET ranker?"}).json()["trace_id"]
    t = client.get(f"/traces/{tid}").json()
    assert {e["node"] for e in t["events"]} >= {"planner", "retrieval", "writer", "verifier"} and t["duration_ms"] >= 0
    assert client.get("/traces/zzzz").status_code == 404
    assert client.get("/traces/..%2F..%2Fetc").status_code in (404, 422)
    assert any(x["trace_id"] == tid for x in client.get("/traces").json())


def test_errors_are_structured(client, svc, loaded):
    loaded.llm._installed = None
    loaded.llm.s.llm_model  # noqa
    # modèle absent -> 503 structuré avec la commande `ollama pull`
    client.app  # noqa
    from tests.fake_ollama import FakeOllama  # noqa
    loaded.llm._http._transport.handler.__self__.installed = ["other"]
    r = client.post("/ask", json={"question": "What is dense retrieval?"})
    assert r.status_code == 503 and r.json()["error"] == "model_missing" and "ollama pull" in r.json()["message"]
    assert r.json()["request_id"]


def test_ingest_job_endpoint(loaded, monkeypatch):
    import app.api.main as api

    def fake_run(req, corpus, vector, bm25, graph, settings, **kw):
        return {"corpus": {"total": corpus.count()}}
    monkeypatch.setattr(api, "run_ingestion", fake_run)
    c = TestClient(create_app(loaded))
    r = c.post("/ingest", json={"query": "rag", "max_results": 5})
    assert r.status_code == 202
    jid = r.json()["job_id"]
    for _ in range(50):
        j = c.get(f"/jobs/{jid}").json()
        if j["status"] != "running":
            break
        time.sleep(0.05)
    assert j["status"] == "finished" and j["result"]["corpus"]["total"] == 10
    assert c.post("/ingest", json={"max_results": 0}).status_code == 422


# ------------------------------------------------------------------ évaluation
def small_dataset() -> EvalDataset:
    return EvalDataset(name="t", questions=[
        EvalQuestion(id="q1", question="How does dense retrieval improve open domain question answering?",
                     relevant_paper_ids=["2401.00001", "2401.00002"], type="single"),
        EvalQuestion(id="q2", question="Compare knowledge graphs and dense retrieval for multi hop question answering",
                     relevant_paper_ids=["2401.00004", "2401.00001"], type="multi_hop"),
        EvalQuestion(id="q3", question="What is the best pizza recipe in Naples?", type="out_of_domain"),
    ], pairs=[PairAnnotation(paper_a="2401.00001", paper_b="2401.00003", annotator1="CONTRADICTORY",
                             annotator2="CONTRADICTORY", final="CONTRADICTORY"),
              PairAnnotation(paper_a="2401.00002", paper_b="2401.00008", annotator1="CONVERGENT",
                             annotator2="CONVERGENT", final="CONVERGENT")])


def test_dataset_validation(loaded):
    ds = small_dataset()
    assert ds.validate_against_corpus({p.paper_id for p in loaded.corpus.all()}) == []
    ds.questions[0].relevant_paper_ids.append("0000.00000")
    assert ds.validate_against_corpus({p.paper_id for p in loaded.corpus.all()})


def test_evaluation_run_exports(loaded):
    runner = EvaluationRunner(loaded, RagPipeline(loaded))
    res = runner.run(small_dataset(), repetitions=2, run_id="run_test")
    assert set(res["summary"]) == {c.value for c in RagConfig}
    k = loaded.settings.top_k
    for _cfg, agg in res["summary"].items():
        assert agg["n_runs"] == 6 and agg["n_errors"] == 0
        assert 0 <= agg[f"precision@{k}"]["mean"] <= 1 and agg["mrr"]["std"] is not None
        assert agg["latency_ms"]["mean"] >= 0
    # le système refuse la question hors domaine seulement en configuration agentique (planificateur)
    assert res["summary"]["agentic_graph_rag"]["ood_rejection_accuracy"] == 1.0
    assert res["summary"]["agentic_graph_rag"]["faithfulness"]["mean"] is not None
    assert res["contradiction"]["cohen_kappa"] == 1.0 and res["contradiction"]["contradictory"]["f1"] == 1.0
    d = loaded.settings.eval_dir / "results" / "run_test"
    assert (d / "results.json").exists() and (d / "summary.csv").exists() and (d / "raw_runs.csv").exists()
    assert "config" in (d / "summary.csv").read_text().splitlines()[0]
    assert runner.load_run("run_test")["run_id"] == "run_test" and runner.load_run("../x") is None


def test_evaluation_endpoints(loaded):
    c = TestClient(create_app(loaded))
    r = c.get("/evaluation/results").json()
    assert r["status"] == "pending"  # aucune valeur fabriquée
    (loaded.settings.eval_dir).mkdir(parents=True, exist_ok=True)
    (loaded.settings.eval_dir / "tiny.json").write_text(small_dataset().model_dump_json())
    j = c.post("/evaluate", json={"dataset": "tiny", "repetitions": 1, "configs": ["hybrid_rag"]}).json()
    for _ in range(100):
        jj = c.get(f"/jobs/{j['job_id']}").json()
        if jj["status"] != "running":
            break
        time.sleep(0.05)
    assert jj["status"] == "finished", jj
    res = c.get("/evaluation/results").json()
    assert res["result"]["summary"]["hybrid_rag"]["n_runs"] == 3
    assert c.post("/evaluate", json={"dataset": "absent"}).status_code == 404


def test_ragas_adapter_and_dataset():
    from app.config import Settings
    from app.embeddings import Embedder
    from app.evaluation import ragas_local as R

    emb = Embedder(Settings(embedding_backend="hash"))
    lc = R._lc_embeddings(emb)
    assert len(lc.embed_query("hello")) == 768 and len(lc.embed_documents(["a", "b"])) == 2
    ds = R.build_dataset([{"question": "q", "contexts": ["c"], "response": "r", "reference": "ref"}])
    assert len(ds) == 1
    assert R.evaluate_with_ragas({}, Settings(), emb)["status"] == "pending"


def test_build_eval_draft_script(loaded, fake, monkeypatch):
    import runpy
    import sys
    monkeypatch.setattr("app.services.build_services", lambda *a, **k: loaded)
    fake.overrides.append(lambda s, u: (
        {"question": "How does dense retrieval improve accuracy?", "reference_answer": "It improves accuracy.",
         "evidence_quote": "Dense retrieval improves answer accuracy on open domain questions benchmark alpha"}
        if s.startswith("Write ONE research question that can be answered ONLY") else
        {"question": "How do the two approaches differ?", "reference_answer": "They differ."}
        if s.startswith("Write ONE research question whose") else
        {"question_fr": "Comment la recherche dense améliore-t-elle la précision ?"} if s.startswith("Translate") else None))
    monkeypatch.setattr(sys, "argv", ["x", "--name", "drafttest", "--n-single", "10", "--n-multi", "3",
                                      "--n-french", "1", "--min-corpus", "5"])
    runpy.run_path(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "scripts" / "build_eval_draft.py"),
                   run_name="__main__")
    ds = EvalDataset.model_validate_json((loaded.settings.eval_dir / "drafttest.json").read_text())
    types = {q.type for q in ds.questions}
    assert {"multi_hop", "out_of_domain", "french", "acronym"} <= types
    assert sum(q.type == "out_of_domain" for q in ds.questions) == 10
    assert all(q.annotation_status == "draft" for q in ds.questions if q.type != "out_of_domain")
    assert (loaded.settings.eval_dir / "drafttest_pairs_to_annotate.csv").exists()
