"""Graphe de connaissances Neo4j (Cypher paramétré uniquement — aucune interpolation de données)."""
from __future__ import annotations

from collections import defaultdict

from neo4j import GraphDatabase

from app.config import Settings, get_settings
from app.errors import StoreUnavailableError
from app.graph.base import GraphStore, check_rel
from app.schemas import Paper

# Les types de relations viennent d'une liste blanche (check_rel), jamais de l'utilisateur.
_REL_QUERIES = {t: f"""
MATCH (a:Paper {{paper_id:$a}}), (b:Paper {{paper_id:$b}})
MERGE (a)-[r:{t}]->(b) SET r += $props
""" for t in ("RELATED_TO", "SUPPORTS", "CONTRADICTS", "CONVERGES_WITH")}


class Neo4jGraphStore(GraphStore):
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self._driver = GraphDatabase.driver(self.s.neo4j_uri, auth=(self.s.neo4j_user, self.s.neo4j_password))

    def _run(self, query: str, **params):
        try:
            with self._driver.session() as session:
                return session.run(query, **params).data()
        except Exception as exc:
            raise StoreUnavailableError(f"Neo4j indisponible: {exc}") from exc

    def ping(self) -> dict:
        try:
            self._driver.verify_connectivity()
            return {"ok": True, "backend": "neo4j", "uri": self.s.neo4j_uri}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "backend": "neo4j", "error": str(exc)}

    def ensure_schema(self) -> None:
        for q in (
            "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.paper_id IS UNIQUE",
            "CREATE CONSTRAINT author_name IF NOT EXISTS FOR (a:Author) REQUIRE a.name IS UNIQUE",
            "CREATE CONSTRAINT cat_name IF NOT EXISTS FOR (c:Category) REQUIRE c.name IS UNIQUE",
            "CREATE CONSTRAINT claim_id IF NOT EXISTS FOR (c:ResearchClaim) REQUIRE c.claim_id IS UNIQUE",
        ):
            self._run(q)

    def clear(self) -> None:
        self._run("MATCH (n) DETACH DELETE n")

    def upsert_papers(self, papers: list[Paper]) -> dict:
        rows = [{"paper_id": p.paper_id, "title": p.title, "year": p.year, "abs_url": p.abs_url,
                 "authors": p.authors, "categories": p.categories} for p in papers]
        for i in range(0, len(rows), 200):
            self._run("""
            UNWIND $rows AS row
            MERGE (p:Paper {paper_id: row.paper_id})
              SET p.title = row.title, p.year = row.year, p.abs_url = row.abs_url
            WITH p, row
            FOREACH (an IN row.authors |
              MERGE (a:Author {name: an}) MERGE (p)-[:AUTHORED_BY]->(a))
            FOREACH (cn IN row.categories |
              MERGE (c:Category {name: cn}) MERGE (p)-[:HAS_CATEGORY]->(c))
            """, rows=rows[i:i + 200])
        return self.stats()

    def add_citations(self, pairs: list[tuple[str, str]]) -> int:
        rows = [{"a": a, "b": b} for a, b in pairs if a != b]
        r = self._run("""
        UNWIND $rows AS row
        MATCH (a:Paper {paper_id: row.a}), (b:Paper {paper_id: row.b})
        MERGE (a)-[r:CITES]->(b)
        RETURN count(r) AS n""", rows=rows)
        return r[0]["n"] if r else 0

    def add_relation(self, a, b, rel_type, props) -> None:
        self._run(_REL_QUERIES[check_rel(rel_type)], a=a, b=b, props=props)

    def add_claim(self, paper_id, claim_id, text) -> None:
        self._run("""
        MATCH (p:Paper {paper_id:$pid})
        MERGE (c:ResearchClaim {claim_id:$cid}) SET c.text=$text
        MERGE (p)-[:HAS_CLAIM]->(c)""", pid=paper_id, cid=claim_id, text=text)

    def get_context(self, paper_ids, max_neighbors=8) -> dict:
        shared = self._run("""
        MATCH (p:Paper)-[:AUTHORED_BY]->(a:Author) WHERE p.paper_id IN $ids
        WITH a, collect(DISTINCT p.paper_id) AS ps WHERE size(ps) > 1
        RETURN a.name AS author, ps AS papers""", ids=paper_ids)
        cites = self._run("""
        MATCH (p:Paper)-[:CITES]->(q:Paper) WHERE p.paper_id IN $ids AND q.paper_id IN $ids
        RETURN p.paper_id AS source, q.paper_id AS target""", ids=paper_ids)
        cite_n = self._run("""
        MATCH (p:Paper)-[:CITES]-(n:Paper) WHERE p.paper_id IN $ids AND NOT n.paper_id IN $ids
        RETURN n.paper_id AS paper_id, n.title AS title, collect(DISTINCT p.paper_id) AS linked_to""", ids=paper_ids)
        auth_n = self._run("""
        MATCH (p:Paper)-[:AUTHORED_BY]->(a:Author)<-[:AUTHORED_BY]-(n:Paper)
        WHERE p.paper_id IN $ids AND NOT n.paper_id IN $ids
        RETURN n.paper_id AS paper_id, n.title AS title, a.name AS author,
               collect(DISTINCT p.paper_id) AS linked_to""", ids=paper_ids)
        neigh: dict[str, dict] = defaultdict(lambda: {"via": set(), "linked_to": set(), "title": ""})
        for r in cite_n:
            d = neigh[r["paper_id"]]
            d["title"] = r["title"]
            d["via"].add("citation")
            d["linked_to"].update(r["linked_to"])
        for r in auth_n:
            d = neigh[r["paper_id"]]
            d["title"] = r["title"]
            d["via"].add("co-auteur: " + r["author"])
            d["linked_to"].update(r["linked_to"])
        related = sorted(({"paper_id": k, "title": v["title"], "via": sorted(v["via"]),
                           "linked_to": sorted(v["linked_to"])} for k, v in neigh.items()),
                         key=lambda r: -len(r["via"]))[:max_neighbors]
        cats = self._run("""
        MATCH (p:Paper)-[:HAS_CATEGORY]->(c:Category) WHERE p.paper_id IN $ids
        RETURN c.name AS name, count(p) AS n""", ids=paper_ids)
        return {"shared_authors": shared, "citations": cites, "related_papers": related,
                "categories": {r["name"]: r["n"] for r in cats},
                "relations": self.relations_between(paper_ids)}

    def relations_between(self, paper_ids) -> list[dict]:
        rows = self._run("""
        MATCH (a:Paper)-[r:RELATED_TO|SUPPORTS|CONTRADICTS|CONVERGES_WITH]->(b:Paper)
        WHERE a.paper_id IN $ids AND b.paper_id IN $ids
        RETURN a.paper_id AS source, b.paper_id AS target, type(r) AS type, properties(r) AS props""",
                         ids=paper_ids)
        return [{"source": r["source"], "target": r["target"], "type": r["type"], **(r["props"] or {})}
                for r in rows]

    def candidate_pairs(self, paper_ids) -> list[dict]:
        ctx = self.get_context(paper_ids, max_neighbors=0)
        pairs: dict[tuple[str, str], set[str]] = defaultdict(set)
        for s in ctx["shared_authors"]:
            ps = s["papers"]
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    pairs[tuple(sorted((ps[i], ps[j])))].add("co-auteur: " + s["author"])
        for c in ctx["citations"]:
            pairs[tuple(sorted((c["source"], c["target"])))].add("citation")
        return [{"a": a, "b": b, "via": sorted(v)} for (a, b), v in pairs.items()]

    def subgraph(self, paper_ids, max_neighbors=8) -> dict:
        ctx = self.get_context(paper_ids, max_neighbors)
        ids = list(paper_ids) + [r["paper_id"] for r in ctx["related_papers"]]
        rows = self._run("""
        MATCH (p:Paper) WHERE p.paper_id IN $ids
        OPTIONAL MATCH (p)-[r1:AUTHORED_BY|HAS_CATEGORY]->(x)
        OPTIONAL MATCH (p)-[r2:CITES|RELATED_TO|SUPPORTS|CONTRADICTS|CONVERGES_WITH]->(q:Paper)
          WHERE q.paper_id IN $ids
        RETURN p.paper_id AS pid, p.title AS ptitle, x.name AS xname, labels(x)[0] AS xlabel,
               type(r1) AS t1, q.paper_id AS qid, type(r2) AS t2, properties(r2) AS p2""", ids=ids)
        nodes: dict[str, dict] = {}
        edges: dict[tuple, dict] = {}
        hl = set(paper_ids)
        for r in rows:
            pid = f"paper:{r['pid']}"
            nodes[pid] = {"id": pid, "type": "Paper", "label": r["ptitle"], "paper_id": r["pid"],
                          "highlight": r["pid"] in hl}
            if r["xname"]:
                xid = f"{'author' if r['xlabel'] == 'Author' else 'cat'}:{r['xname']}"
                nodes[xid] = {"id": xid, "type": r["xlabel"], "label": r["xname"], "highlight": False}
                edges[(pid, xid, r["t1"])] = {"source": pid, "target": xid, "type": r["t1"]}
            if r["qid"]:
                qid = f"paper:{r['qid']}"
                e = {"source": pid, "target": qid, "type": r["t2"]}
                e.update({k: v for k, v in (r["p2"] or {}).items() if k in ("confidence", "explanation")})
                edges[(pid, qid, r["t2"])] = e
        return {"nodes": list(nodes.values()), "edges": list(edges.values())}

    def full_graph(self, limit=300) -> dict:
        rows = self._run("MATCH (p:Paper) RETURN p.paper_id AS id ORDER BY p.year DESC LIMIT $n", n=limit)
        ids = [r["id"] for r in rows]
        g = self.subgraph(ids, max_neighbors=0)
        for n in g["nodes"]:
            n["highlight"] = False
        return g

    def stats(self) -> dict:
        n = self._run("MATCH (n) RETURN labels(n)[0] AS l, count(n) AS c")
        r = self._run("MATCH ()-[r]->() RETURN type(r) AS t, count(r) AS c")
        return {"nodes": {x["l"]: x["c"] for x in n}, "relationships": {x["t"]: x["c"] for x in r}}

    def validate(self) -> dict:
        orphan = self._run("MATCH (p:Paper) WHERE NOT (p)--() RETURN count(p) AS n")[0]["n"]
        selfc = self._run("MATCH (p:Paper)-[:CITES]->(p) RETURN count(p) AS n")[0]["n"]
        return {"ok": selfc == 0, "papers_without_edges": orphan, "self_citations": selfc}

    def close(self) -> None:
        self._driver.close()
