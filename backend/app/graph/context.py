"""Transforme le contexte du graphe en texte injecté dans le prompt du Rédacteur (GraphRAG)."""
from __future__ import annotations


def render_graph_context(ctx: dict, titles: dict[str, str]) -> str:
    """titles : paper_id -> titre, pour des références lisibles."""
    t = lambda pid: f"[{pid}] {titles.get(pid, pid)}"
    lines: list[str] = []
    for s in ctx.get("shared_authors", []):
        lines.append(f"- L'auteur {s['author']} a écrit : " + " ; ".join(t(p) for p in s["papers"]) + ".")
    for c in ctx.get("citations", []):
        lines.append(f"- {t(c['source'])} CITE {t(c['target'])}.")
    for r in ctx.get("relations", []):
        verb = {"CONTRADICTS": "est en CONTRADICTION avec", "CONVERGES_WITH": "CONVERGE avec",
                "SUPPORTS": "SOUTIENT", "RELATED_TO": "est lié à"}.get(r["type"], r["type"])
        lines.append(f"- {t(r['source'])} {verb} {t(r['target'])}.")
    for r in ctx.get("related_papers", [])[:5]:
        lines.append(f"- Article voisin non récupéré : [{r['paper_id']}] {r['title']} "
                     f"(lien : {', '.join(r['via'])}).")
    if ctx.get("categories"):
        lines.append("- Catégories : " + ", ".join(f"{k} ({v})" for k, v in ctx["categories"].items()) + ".")
    return "\n".join(lines)
