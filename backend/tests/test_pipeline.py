"""Scénarios de bout en bout (pipeline LangGraph + faux Ollama) — les 12 scénarios du cahier."""
from pathlib import Path

import pytest
from app.agents.contradiction import ContradictionAgent
from app.errors import EmptyCorpusError, LLMUnavailableError, ModelMissingError
from app.graph.base import GraphStore
from app.pipeline.orchestrator import RagPipeline
from app.schemas import AskRequest, Candidate, ContradictionLabel, RagConfig

from tests.conftest import make_papers

Q_VALID = "How does dense retrieval improve open domain question answering?"


def ask(svc, q, cfg=RagConfig.AGENTIC, **kw):
    return RagPipeline(svc).ask(AskRequest(question=q, config=cfg, **kw))


# 1. question valide : citations résolues vers des articles stockés
def test_valid_question_citations_resolve(loaded):
    r = ask(loaded, Q_VALID)
    assert not r.non_answer and r.answer
    stored = {p.paper_id for p in loaded.corpus.all()}
    assert r.sources and all(s.paper_id in stored for s in r.sources)
    cited = {i for v in r.verdicts for i in v.cited_paper_ids if i != "graph"}
    assert cited and cited <= stored
    assert r.grounding_rate and r.grounding_rate > 0.5
    assert r.trace_id and loaded.traces.get(r.trace_id)["final"]["answer"] == r.answer


# 2. question multi-articles : le contexte du graphe est RÉELLEMENT injecté (config 3/4) et pas en config 2
def test_graph_context_injected_only_in_graph_configs(loaded, fake):
    q = "Compare knowledge graphs and dense retrieval for multi hop question answering"
    for cfg, expected in ((RagConfig.VECTOR, False), (RagConfig.HYBRID, False), (RagConfig.GRAPH, True),
                          (RagConfig.AGENTIC, True)):
        fake.prompts.clear()
        r = ask(loaded, q, cfg)
        writer_prompts = [u for s, u in fake.prompts if "scientific writing assistant" in s]
        assert writer_prompts, cfg
        assert ("GRAPH CONTEXT" in writer_prompts[0]) is expected, cfg
        assert bool(r.graph_context) is expected, cfg
        assert bool(r.graph["nodes"]) is expected, cfg


def test_graph_expansion_adds_neighbour_sources(loaded):
    r2 = ask(loaded, "Knowledge graphs multi hop question answering", RagConfig.HYBRID)
    r3 = ask(loaded, "Knowledge graphs multi hop question answering", RagConfig.GRAPH)
    assert len(r3.sources) >= len(r2.sources)
    assert {s.paper_id for s in r2.sources} <= {s.paper_id for s in r3.sources}


# les 4 configurations exécutent des pipelines différents (nœuds tracés)
def test_four_configs_run_different_nodes(loaded):
    nodes = {}
    for cfg in RagConfig:
        r = ask(loaded, Q_VALID, cfg)
        ev = loaded.traces.get(r.trace_id)["events"]
        nodes[cfg] = {e["node"] for e in ev}
    assert "planner" not in nodes[RagConfig.VECTOR] and "graph" not in nodes[RagConfig.HYBRID]
    assert "graph" in nodes[RagConfig.GRAPH] and "verifier" not in nodes[RagConfig.GRAPH]
    assert {"planner", "graph", "contradictions", "verifier"} <= nodes[RagConfig.AGENTIC]
    modes = {}
    for cfg in RagConfig:
        r = ask(loaded, Q_VALID, cfg)
        ev = loaded.traces.get(r.trace_id)["events"]
        modes[cfg] = next(e["data"]["mode"] for e in ev if e["node"] == "retrieval" and e["kind"] == "config")
    assert modes[RagConfig.VECTOR] == "dense-only" and modes[RagConfig.HYBRID] == "hybrid+rerank"
    assert modes[RagConfig.GRAPH] == modes[RagConfig.AGENTIC] == "hybrid+rerank"


# 3. acronyme : BM25 le retrouve, le vectoriel pur (hash) n'est pas nécessaire
def test_acronym_found_by_hybrid(loaded):
    r = ask(loaded, "What is XYZNET?", RagConfig.HYBRID)
    assert r.candidates[0].paper_id == "2401.00006" and r.candidates[0].bm25_rank == 1


# 4. question en français -> requête de recherche en anglais (avec correction si le LLM répond en français)
def test_french_question_planned_in_english(loaded, fake):
    fake.french_first = True
    r = ask(loaded, "Quelles sont les limites du RAG vectoriel classique ?")
    assert r.plan.language == "fr"
    assert "limitations" in r.search_query and "vector" in r.search_query and "les" not in r.search_query.split()
    planner_calls = [1 for s, _ in fake.prompts if s.startswith("You are the Planner")]
    assert len(planner_calls) == 2  # un 2e appel de correction a été nécessaire


# 5. hors périmètre -> refus honnête (Config 4), et aucune génération
def test_out_of_domain_rejected(loaded, fake):
    fake.prompts.clear()
    r = ask(loaded, "What is the best pizza recipe in Naples?")
    assert r.non_answer and "périmètre" in r.answer
    assert not [1 for s, _ in fake.prompts if "scientific writing assistant" in s]


# 6. preuves insuffisantes -> non-réponse honnête
def test_insufficient_evidence_non_answer(loaded, fake):
    fake.writer_always_insufficient = True
    for cfg in (RagConfig.VECTOR, RagConfig.AGENTIC):
        r = ask(loaded, Q_VALID, cfg)
        assert r.non_answer and "INSUFFICIENT" not in r.answer.upper().replace("SUFFICIENTLY", "")


# vérification : une phrase hallucinée proche du sujet est REJETÉE, la phrase soutenue est gardée
def test_verifier_rejects_unsupported_sentence(loaded, fake):
    fake.extra_sentence = "Dense retrieval always achieves perfect recall of 99.9 percent on every benchmark [2401.00001]."
    r = ask(loaded, Q_VALID)
    assert any("99.9" in c.claim for c in r.rejected_claims)
    assert "99.9" not in r.answer
    assert not r.non_answer and r.grounding_rate < 1.0


def test_verifier_rejects_unresolvable_citation(loaded, fake):
    fake.extra_sentence = "Dense retrieval improves recall on open domain questions [2999.99999]."
    r = ask(loaded, Q_VALID)
    bad = [c for c in r.rejected_claims if "2999.99999" in c.cited_paper_ids]
    assert bad and "aucun article récupéré" in bad[0].explanation
    assert "2999.99999" not in r.answer


def test_verifier_requires_exact_quote(loaded, fake):
    def lying_judge(system, user):
        if "strict fact-checker" in system:
            return {"verdict": "entailed", "score": 0.99, "evidence_quote": "totally invented words here",
                    "explanation": "x"}
    fake.overrides.append(lying_judge)
    r = ask(loaded, Q_VALID)
    assert r.non_answer and all(not v.supported for v in r.verdicts)  # citation inventée -> tout rejeté


# 7/8. paires convergentes / contradictoires
def test_convergent_and_contradictory_pairs(loaded):
    agent = ContradictionAgent(loaded.llm, loaded.graph, loaded.embedder, loaded.settings)
    c = lambda pid: (lambda p: Candidate(paper_id=p.paper_id, title=p.title, abstract=p.abstract))(loaded.corpus.get(pid))
    contra = agent.judge_pair(c("2401.00001"), c("2401.00003"), ["co-auteur"])
    assert contra.classification == ContradictionLabel.CONTRADICTORY and contra.verification_status == "verified"
    assert contra.claim_a and contra.claim_b and contra.evidence_a and contra.evidence_b and contra.confidence > 0.5
    conv = agent.judge_pair(c("2401.00002"), c("2401.00008"))
    assert conv.classification == ContradictionLabel.CONVERGENT
    unr = agent.judge_pair(c("2401.00006"), c("2401.00009"))
    assert unr.classification == ContradictionLabel.UNRELATED
    agent.persist(contra)
    agent.persist(conv)
    rels = {(r["source"], r["target"]): r["type"] for r in loaded.graph.relations_between(["2401.00001", "2401.00002", "2401.00003", "2401.00008"])}
    assert rels[("2401.00001", "2401.00003")] == "CONTRADICTS" and rels[("2401.00002", "2401.00008")] == "CONVERGES_WITH"
    assert loaded.graph.stats()["nodes"].get("ResearchClaim", 0) >= 2


def test_contradiction_not_declared_when_context_differs_or_quote_fake(loaded, fake):
    agent = ContradictionAgent(loaded.llm, loaded.graph, loaded.embedder, loaded.settings)
    a = loaded.corpus.get("2401.00001"); b = loaded.corpus.get("2401.00003")
    ca = Candidate(paper_id=a.paper_id, title=a.title, abstract=a.abstract)
    cb = Candidate(paper_id=b.paper_id, title=b.title, abstract=b.abstract)

    def different_context(system, user):
        if system.startswith("You compare TWO"):
            return {"claim_a": "x y z", "claim_b": "u v w", "evidence_a": "Dense retrieval improves answer accuracy on open domain",
                    "evidence_b": "dense retrieval hurts recall on open domain questions",
                    "context_differences": ["different datasets", "different metric"], "classification": "CONTRADICTORY",
                    "explanation": "numbers differ", "confidence": 0.7}
    fake.overrides.append(different_context)
    r = agent.judge_pair(ca, cb)
    assert r.classification == ContradictionLabel.INSUFFICIENT_EVIDENCE and "contextes" in r.explanation

    fake.overrides.clear()
    fake.overrides.append(lambda s, u: {"claim_a": "a", "claim_b": "b", "evidence_a": "invented quote never present anywhere",
                                        "evidence_b": "another invented quote not in abstract", "classification": "CONTRADICTORY",
                                        "explanation": "x", "confidence": 0.95} if s.startswith("You compare TWO") else None)
    r = agent.judge_pair(ca, cb)
    assert r.classification == ContradictionLabel.INSUFFICIENT_EVIDENCE and r.verification_status == "rejected"
    agent.persist(r)
    assert not [x for x in loaded.graph.relations_between(["2401.00001", "2401.00003"]) if x["type"] == "CONTRADICTS"]


def test_contradictions_use_graph_pairs_and_reach_writer(loaded, fake):
    r = ask(loaded, "dense retrieval open domain benchmark alpha recall")
    kinds = {c.classification.value for c in r.contradictions}
    assert "CONTRADICTORY" in kinds
    assert any(e["type"] == "CONTRADICTS" for e in r.graph["edges"])


# 9. base de graphe déconnectée : dégradation signalée (pas silencieuse)
def test_graph_database_down(loaded):
    class Broken(GraphStore.__mro__[0]):  # type: ignore[misc]
        pass
    def boom(*a, **k):
        raise ConnectionError("neo4j down")
    for name in ("get_context", "subgraph", "candidate_pairs"):
        setattr(loaded.graph, name, boom)
    r = ask(loaded, "Knowledge graphs multi hop", RagConfig.GRAPH)
    assert r.errors and any("graph" in e for e in r.errors)
    assert r.graph["nodes"] == [] and r.answer  # le reste du pipeline continue


# 10. modèle Ollama indisponible
def test_model_missing_and_fallback(settings, fake, loaded):
    fake.installed = ["llama3.1:8b-instruct-q4_K_M"]  # modèle principal absent -> repli LOCAL
    loaded.llm._installed = None
    r = ask(loaded, Q_VALID)
    assert not r.non_answer
    fake.installed = ["some-other-model"]
    loaded.llm._installed = None
    with pytest.raises(ModelMissingError) as e:
        ask(loaded, Q_VALID)
    assert "ollama pull" in e.value.message
    st = loaded.llm.models_status()
    assert not st["wanted"]["qwen2.5:7b-instruct"] and st["pull_commands"]


def test_ollama_unreachable(loaded, fake):
    loaded.llm._installed = None
    fake.fail_chat = True
    with pytest.raises(LLMUnavailableError):
        ask(loaded, Q_VALID)


# 11. corpus vide
def test_empty_corpus(svc):
    with pytest.raises(EmptyCorpusError):
        ask(svc, Q_VALID, RagConfig.HYBRID)


# 12. ingestion répétée : aucun doublon
def test_repeated_ingestion_idempotent(svc):
    import datetime

    from app.ingestion.pipeline import run_ingestion
    from app.schemas import IngestRequest

    class R:  # résultat arXiv simulé (même interface que la bibliothèque `arxiv`)
        def __init__(self, p):
            self.entry_id = f"http://arxiv.org/abs/{p.paper_id}v1"; self.title = p.title; self.summary = p.abstract
            self.authors = [type("A", (), {"name": a}) for a in p.authors]; self.categories = p.categories
            self.published = datetime.datetime(p.year, 1, 1); self.doi = None; self.pdf_url = None
    papers = make_papers()
    fetch = lambda q, n, ps: [R(p) for p in papers] + [R(papers[0])]
    req = IngestRequest(query="retrieval", max_results=50, enrich_openalex=False)
    rep1 = run_ingestion(req, svc.corpus, svc.vector, svc.bm25, svc.graph, svc.settings, fetch=fetch)
    rep2 = run_ingestion(req, svc.corpus, svc.vector, svc.bm25, svc.graph, svc.settings, fetch=fetch)
    assert rep1["collection"]["duplicates"] == 1 and rep1["corpus"]["added"] == len(papers)
    assert rep2["corpus"]["added"] == 0 and rep2["corpus"]["updated"] == len(papers)
    assert svc.corpus.count() == svc.vector.count() == len(papers) == rep2["indexes"]["bm25"]
    assert svc.graph.stats()["nodes"]["Paper"] == len(papers)


# aucune API LLM externe : toutes les requêtes HTTP vont vers l'hôte Ollama configuré
def test_no_external_llm_api(loaded, fake):
    ask(loaded, Q_VALID)
    hosts = {r["host"] for r in fake.requests}
    assert hosts == {"ollama.local"}


def test_source_has_no_external_llm_sdk():
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parents[1] / "app"
    banned = re.compile(r"(api\.openai\.com|api\.anthropic\.com|api\.groq\.com|generativelanguage\.googleapis|"
                        r"^\s*(import|from)\s+(openai|anthropic|groq|google\.generativeai)\b)", re.MULTILINE)
    offenders = [str(p) for p in root.rglob("*.py") if banned.search(p.read_text(encoding="utf-8"))]
    assert offenders == []


# 7. seuil de pertinence : appliqué aux configs avec reranker, sans appel LLM de génération
def test_relevance_floor_rejects_irrelevant_question_when_enabled(loaded, fake):
    loaded.settings.min_relevance_score = 0.99   # score lexical de test : aucune source n'atteint 0.99
    fake.prompts.clear()
    for cfg in (RagConfig.HYBRID, RagConfig.GRAPH):
        r = ask(loaded, Q_VALID, cfg)
        assert r.non_answer and "pertinent" in r.answer
    assert not [1 for s, _ in fake.prompts if "scientific writing assistant" in s]


def test_relevance_floor_disabled_by_default(loaded, fake):
    r = ask(loaded, Q_VALID, RagConfig.HYBRID)
    assert not r.non_answer


def test_calibration_suggests_floor_only_when_separable():
    import importlib.util
    spec = importlib.util.spec_from_file_location("calib", Path(__file__).resolve().parents[1] / "scripts" / "calibrate_relevance.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ok = m.suggest_floor([3.0, 4.0, 5.0, 6.0], [-6.0, -4.0])
    assert ok["separable"] and -4.0 < ok["suggested_floor"] < 3.0
    bad = m.suggest_floor([0.0, 1.0, 2.0], [1.5, -3.0])
    assert not bad["separable"] and bad["suggested_floor"] is None
