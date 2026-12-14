"""Graphe en mémoire (NetworkX) — MÊMES règles que Neo4j. Utilisé pour les tests hors ligne."""
from __future__ import annotations

from collections import defaultdict

import networkx as nx

from app.graph.base import GraphStore, check_rel
from app.schemas import Paper


class MemoryGraphStore(GraphStore):
    def __init__(self):
        self.g = nx.MultiDiGraph()

    def ping(self) -> dict:
        return {"ok": True, "backend": "memory"}

    def ensure_schema(self) -> None:
        pass

    def clear(self) -> None:
        self.g.clear()

    def _has_edge(self, a, b, t) -> bool:
        return self.g.has_edge(a, b) and any(d["type"] == t for d in self.g[a][b].values())

    def _edge(self, a, b, t, **props):
        if not self._has_edge(a, b, t):
            self.g.add_edge(a, b, type=t, **props)

    def upsert_papers(self, papers: list[Paper]) -> dict:
        for p in papers:
            pid = f"paper:{p.paper_id}"
            self.g.add_node(pid, kind="Paper", paper_id=p.paper_id, label=p.title, year=p.year)
            for a in p.authors:
                aid = f"author:{a}"
                self.g.add_node(aid, kind="Author", label=a)
                self._edge(pid, aid, "AUTHORED_BY")
            for c in p.categories:
                cid = f"cat:{c}"
                self.g.add_node(cid, kind="Category", label=c)
                self._edge(pid, cid, "HAS_CATEGORY")
        return self.stats()

    def add_citations(self, pairs: list[tuple[str, str]]) -> int:
        n = 0
        for a, b in pairs:
            pa, pb = f"paper:{a}", f"paper:{b}"
            if pa in self.g and pb in self.g and not self._has_edge(pa, pb, "CITES"):
                self._edge(pa, pb, "CITES")
                n += 1
        return n

    def add_relation(self, a, b, rel_type, props) -> None:
        check_rel(rel_type)
        pa, pb = f"paper:{a}", f"paper:{b}"
        if pa in self.g and pb in self.g:
            if self._has_edge(pa, pb, rel_type):
                for d in self.g[pa][pb].values():
                    if d["type"] == rel_type:
                        d.update(props)
            else:
                self._edge(pa, pb, rel_type, **props)

    def add_claim(self, paper_id, claim_id, text) -> None:
        cid = f"claim:{claim_id}"
        self.g.add_node(cid, kind="ResearchClaim", label=text[:120], text=text)
        self._edge(f"paper:{paper_id}", cid, "HAS_CLAIM")

    # ------------------------------------------------------------------
    def _papers_of(self, nid):
        return [n for n in self.g.predecessors(nid) if self.g.nodes[n]["kind"] == "Paper"]

    def get_context(self, paper_ids, max_neighbors=8) -> dict:
        ids = [f"paper:{p}" for p in paper_ids if f"paper:{p}" in self.g]
        idset = set(ids)
        authors = defaultdict(list)
        for pid in ids:
            for _, a, d in self.g.out_edges(pid, data=True):
                if d["type"] == "AUTHORED_BY":
                    authors[a].append(self.g.nodes[pid]["paper_id"])
        shared = [{"author": self.g.nodes[a]["label"], "papers": ps} for a, ps in authors.items() if len(ps) > 1]
        cites = [{"source": self.g.nodes[u]["paper_id"], "target": self.g.nodes[v]["paper_id"]}
                 for u, v, d in self.g.edges(data=True)
                 if d["type"] == "CITES" and u in idset and v in idset]
        neigh = defaultdict(lambda: {"via": set(), "linked_to": set()})
        for pid in ids:
            for u, v, d in list(self.g.out_edges(pid, data=True)) + list(self.g.in_edges(pid, data=True)):
                other = v if u == pid else u
                if d["type"] == "CITES" and other not in idset and self.g.nodes[other]["kind"] == "Paper":
                    neigh[other]["via"].add("citation")
                    neigh[other]["linked_to"].add(self.g.nodes[pid]["paper_id"])
            for _, a, d in self.g.out_edges(pid, data=True):
                if d["type"] == "AUTHORED_BY":
                    for other in self._papers_of(a):
                        if other not in idset:
                            neigh[other]["via"].add("co-auteur: " + self.g.nodes[a]["label"])
                            neigh[other]["linked_to"].add(self.g.nodes[pid]["paper_id"])
        related = sorted(
            ({"paper_id": self.g.nodes[n]["paper_id"], "title": self.g.nodes[n]["label"],
              "via": sorted(v["via"]), "linked_to": sorted(v["linked_to"])} for n, v in neigh.items()),
            key=lambda r: -len(r["via"]))[:max_neighbors]
        cats = defaultdict(int)
        for pid in ids:
            for _, c, d in self.g.out_edges(pid, data=True):
                if d["type"] == "HAS_CATEGORY":
                    cats[self.g.nodes[c]["label"]] += 1
        return {"shared_authors": shared, "citations": cites, "related_papers": related,
                "categories": dict(cats), "relations": self.relations_between(paper_ids)}

    def relations_between(self, paper_ids) -> list[dict]:
        idset = {f"paper:{p}" for p in paper_ids}
        out = []
        for u, v, d in self.g.edges(data=True):
            if u in idset and v in idset and d["type"] in {"RELATED_TO", "SUPPORTS", "CONTRADICTS", "CONVERGES_WITH"}:
                out.append({"source": self.g.nodes[u]["paper_id"], "target": self.g.nodes[v]["paper_id"],
                            "type": d["type"], **{k: v2 for k, v2 in d.items() if k != "type"}})
        return out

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
        keep = {f"paper:{p}" for p in paper_ids if f"paper:{p}" in self.g}
        keep |= {f"paper:{r['paper_id']}" for r in ctx["related_papers"]}
        base = set(keep)
        for pid in base:
            for _, o, d in self.g.out_edges(pid, data=True):
                if d["type"] in ("AUTHORED_BY", "HAS_CATEGORY"):
                    keep.add(o)
        return self._export(keep, highlight={f"paper:{p}" for p in paper_ids})

    def _export(self, keep: set, highlight: set | None = None) -> dict:
        highlight = highlight or set()
        nodes = [{"id": n, "type": self.g.nodes[n]["kind"], "label": self.g.nodes[n].get("label", n),
                  "paper_id": self.g.nodes[n].get("paper_id"), "highlight": n in highlight}
                 for n in keep]
        edges = [{"source": u, "target": v, "type": d["type"],
                  **{k: x for k, x in d.items() if k in ("confidence", "explanation")}}
                 for u, v, d in self.g.edges(data=True) if u in keep and v in keep]
        return {"nodes": nodes, "edges": edges}

    def full_graph(self, limit=300) -> dict:
        papers = [n for n, d in self.g.nodes(data=True) if d["kind"] == "Paper"][:limit]
        keep = set(papers)
        for p in papers:
            for _, o, d in self.g.out_edges(p, data=True):
                if d["type"] in ("AUTHORED_BY", "HAS_CATEGORY"):
                    keep.add(o)
        return self._export(keep)

    def stats(self) -> dict:
        kinds = defaultdict(int)
        for _, d in self.g.nodes(data=True):
            kinds[d["kind"]] += 1
        rels = defaultdict(int)
        for _, _, d in self.g.edges(data=True):
            rels[d["type"]] += 1
        return {"nodes": dict(kinds), "relationships": dict(rels)}

    def validate(self) -> dict:
        dangling = [n for n, d in self.g.nodes(data=True) if d["kind"] == "Paper" and self.g.out_degree(n) == 0]
        selfcites = [(u, v) for u, v, d in self.g.edges(data=True) if d["type"] == "CITES" and u == v]
        return {"ok": not selfcites, "papers_without_edges": len(dangling), "self_citations": len(selfcites)}
