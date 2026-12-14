"""Tests des adaptateurs externes SANS service réel : faux driver Neo4j et faux transport HTTP OpenAlex.

Ils vérifient le contrat (requêtes paramétrées, mapping d'erreurs, fusion des résultats), pas la
performance réelle de Neo4j/OpenAlex (voir preflight.py pour le contrôle sur la vraie pile).
"""
import httpx
import pytest
from app.config import Settings
from app.errors import StoreUnavailableError
from app.graph import neo4j_store as ns
from app.ingestion.openalex import arxiv_doi, enrich_with_openalex

from tests.conftest import make_papers


# ---------- Neo4j : faux driver ----------
class FakeSession:
    def __init__(self, driver):
        self.d = driver

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, query, **params):
        if self.d.fail:
            raise RuntimeError("connexion refusée")
        self.d.calls.append((query, params))
        rows = self.d.responder(query, params)
        return type("R", (), {"data": lambda s: rows})()


class FakeDriver:
    def __init__(self, responder=lambda q, p: [], fail=False):
        self.calls, self.responder, self.fail, self.closed = [], responder, fail, False

    def session(self):
        return FakeSession(self)

    def verify_connectivity(self):
        if self.fail:
            raise RuntimeError("down")

    def close(self):
        self.closed = True


@pytest.fixture
def store(monkeypatch):
    drv = FakeDriver()
    monkeypatch.setattr(ns.GraphDatabase, "driver", lambda *a, **k: drv)
    s = ns.Neo4jGraphStore(Settings(neo4j_uri="bolt://x:7687", neo4j_password="pw"))
    s.fake = drv
    return s


def test_neo4j_queries_are_parameterized(store):
    papers = make_papers()
    store.upsert_papers(papers)
    store.add_citations([("2401.00001", "2401.00002"), ("2401.00003", "2401.00003")])
    for q, _params in store.fake.calls:
        for p in papers:  # aucune donnée utilisateur interpolée dans le texte Cypher
            assert p.title not in q and p.paper_id not in q
    cite_params = store.fake.calls[-1][1]
    assert cite_params["rows"] == [{"a": "2401.00001", "b": "2401.00002"}]  # auto-citation écartée


def test_neo4j_batches_upserts_by_200(store):
    base = make_papers()[0]
    many = [base.model_copy(update={"paper_id": f"2401.{i:05d}"}) for i in range(450)]
    store.upsert_papers(many)
    unwinds = [c for c in store.fake.calls if "UNWIND $rows" in c[0] and "MERGE (p:Paper" in c[0]]
    assert [len(c[1]["rows"]) for c in unwinds] == [200, 200, 50]


def test_neo4j_relation_whitelist(store):
    store.add_relation("a", "b", "CONTRADICTS", {"confidence": 0.9})
    assert "CONTRADICTS" in store.fake.calls[-1][0]
    with pytest.raises(ValueError):
        store.add_relation("a", "b", "DROP_ALL; MATCH (n) DETACH DELETE n //", {})


def test_neo4j_errors_become_store_unavailable(monkeypatch):
    drv = FakeDriver(fail=True)
    monkeypatch.setattr(ns.GraphDatabase, "driver", lambda *a, **k: drv)
    s = ns.Neo4jGraphStore(Settings(neo4j_uri="bolt://x:7687", neo4j_password="pw"))
    with pytest.raises(StoreUnavailableError):
        s.stats()
    assert s.ping()["ok"] is False


def test_neo4j_get_context_merges_neighbors(monkeypatch):
    def responder(q, p):
        if "size(ps) > 1" in q:
            return [{"author": "Ana Lopez", "papers": ["p1", "p2"]}]
        if "(p:Paper)-[:CITES]->(q:Paper)" in q:
            return [{"source": "p1", "target": "p2"}]
        if "[:CITES]-(n:Paper)" in q:
            return [{"paper_id": "n1", "title": "Voisin", "linked_to": ["p1"]}]
        if "(n:Paper)\n        WHERE" in q or "<-[:AUTHORED_BY]-(n:Paper)" in q:
            return [{"paper_id": "n1", "title": "Voisin", "author": "Ana Lopez", "linked_to": ["p2"]}]
        if "HAS_CATEGORY" in q:
            return [{"name": "cs.IR", "n": 2}]
        return []
    drv = FakeDriver(responder)
    monkeypatch.setattr(ns.GraphDatabase, "driver", lambda *a, **k: drv)
    s = ns.Neo4jGraphStore(Settings(neo4j_uri="bolt://x:7687", neo4j_password="pw"))
    ctx = s.get_context(["p1", "p2"])
    n1 = ctx["related_papers"][0]
    assert n1["paper_id"] == "n1" and set(n1["via"]) == {"citation", "co-auteur: Ana Lopez"}
    assert n1["linked_to"] == ["p1", "p2"]
    assert ctx["categories"] == {"cs.IR": 2}
    pairs = s.candidate_pairs(["p1", "p2"])
    assert pairs == [{"a": "p1", "b": "p2", "via": ["citation", "co-auteur: Ana Lopez"]}]


def test_neo4j_validate_and_close(monkeypatch):
    drv = FakeDriver(lambda q, p: [{"n": 1 if "->(p)" in q else 0}])
    monkeypatch.setattr(ns.GraphDatabase, "driver", lambda *a, **k: drv)
    s = ns.Neo4jGraphStore(Settings(neo4j_uri="bolt://x:7687", neo4j_password="pw"))
    assert s.validate()["ok"] is False  # auto-citation détectée
    s.close()
    assert drv.closed


# ---------- OpenAlex : faux transport HTTP ----------
def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_arxiv_doi_format():
    assert arxiv_doi("2401.00001") == "10.48550/arxiv.2401.00001"


def test_openalex_builds_citation_edges_inside_corpus():
    papers = make_papers()[:3]
    a, b, c = papers
    seen = {}

    def handler(request):
        seen["params"] = dict(request.url.params)
        works = [
            {"id": "https://openalex.org/W1", "doi": f"https://doi.org/{arxiv_doi(a.paper_id)}",
             "referenced_works": ["https://openalex.org/W2", "https://openalex.org/W999"]},
            {"id": "https://openalex.org/W2", "doi": f"https://doi.org/{arxiv_doi(b.paper_id)}", "referenced_works": []},
        ]
        return httpx.Response(200, json={"results": works})
    for p in papers:
        p.cited_ids = []
    stats = enrich_with_openalex(papers, Settings(openalex_mailto="a@b.c"), client=_client(handler))
    assert stats["found"] == 2 and stats["errors"] == 0 and stats["citation_edges"] == 1
    assert a.cited_ids == [b.paper_id]          # W999 hors corpus ignoré
    assert c.cited_ids == [] and "openalex" not in c.external_ids
    assert seen["params"]["mailto"] == "a@b.c"


def test_openalex_network_failure_is_best_effort():
    papers = make_papers()[:2]
    for p in papers:
        p.cited_ids = []

    def handler(request):
        return httpx.Response(503)
    stats = enrich_with_openalex(papers, Settings(), client=_client(handler))
    assert stats["errors"] == 1 and stats["found"] == 0 and stats["citation_edges"] == 0


def test_openalex_batches_requests():
    papers = make_papers()
    base = papers[0]
    many = [base.model_copy(update={"paper_id": f"2401.{i:05d}", "cited_ids": [], "external_ids": {}}) for i in range(95)]
    calls = []

    def handler(request):
        calls.append(request.url.params["filter"].count("|") + 1)
        return httpx.Response(200, json={"results": []})
    enrich_with_openalex(many, Settings(), client=_client(handler), batch=40)
    assert calls == [40, 40, 15]
