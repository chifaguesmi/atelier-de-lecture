import { useEffect, useRef } from "react";
import cytoscape from "cytoscape";
import type { GraphData } from "../types";

const EDGE_STYLE: Record<string, { color: string; dashed?: boolean; width: number }> = {
  CITES: { color: "#7b8aa3", width: 1.6 }, AUTHORED_BY: { color: "#c5cdd9", width: 1 }, HAS_CATEGORY: { color: "#e2c98a", width: 1 },
  CONTRADICTS: { color: "#b3392f", dashed: true, width: 3 }, CONVERGES_WITH: { color: "#1f7a55", width: 3 },
  RELATED_TO: { color: "#2b4c8c", dashed: true, width: 2 }, SUPPORTS: { color: "#1f7a55", width: 2 }, HAS_CLAIM: { color: "#999", width: 1 },
};

export function GraphLegend() {
  const items: [string, string][] = [["#2b4c8c", "Article"], ["#8a94a6", "Auteur"], ["#d9a21b", "Catégorie"],
    ["#b3392f", "Contradiction"], ["#1f7a55", "Convergence"], ["#7b8aa3", "Citation"]];
  return <div className="legend">{items.map(([c, l]) => <span key={l}><i style={{ background: c }} />{l}</span>)}
    <span>Bordure épaisse : article utilisé dans la réponse</span></div>;
}

export default function GraphView({ data, height = 460, onSelect, hideTypes = [], focus }:
  { data: GraphData; height?: number; onSelect?: (n: { id: string; type: string; label: string; paper_id?: string | null }) => void;
    hideTypes?: string[]; focus?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const cy = useRef<cytoscape.Core | null>(null);

  useEffect(() => {
    if (!ref.current) return;
    const nodes = data.nodes.filter((n) => !hideTypes.includes(n.type));
    const ids = new Set(nodes.map((n) => n.id));
    const els: cytoscape.ElementDefinition[] = [
      ...nodes.map((n) => ({ data: { id: n.id, label: n.type === "Paper" ? (n.paper_id ?? n.label) : n.label, full: n.label, type: n.type, paper_id: n.paper_id, hl: n.highlight ? 1 : 0 } })),
      ...data.edges.filter((e) => ids.has(e.source) && ids.has(e.target)).map((e, i) => ({
        data: { id: `e${i}`, source: e.source, target: e.target, type: e.type, label: e.confidence ? `${e.type.toLowerCase()} ${e.confidence.toFixed(2)}` : "" } })),
    ];
    cy.current?.destroy();
    const instance = cytoscape({
      container: ref.current, elements: els, wheelSensitivity: 0.25,
      style: [
        { selector: "node", style: { label: "data(label)", "font-size": 9, color: "#17212f", "text-valign": "bottom", "text-margin-y": 3, "text-wrap": "ellipsis", "text-max-width": "90px", "background-color": "#8a94a6", width: 12, height: 12 } },
        { selector: 'node[type = "Paper"]', style: { "background-color": "#2b4c8c", width: 26, height: 26, "font-weight": 600 } },
        { selector: 'node[type = "Category"]', style: { "background-color": "#d9a21b", shape: "diamond", width: 16, height: 16 } },
        { selector: 'node[type = "ResearchClaim"]', style: { "background-color": "#6a5acd", shape: "round-rectangle" } },
        { selector: "node[hl = 1]", style: { "border-width": 4, "border-color": "#0b1e44" } },
        { selector: "node:selected", style: { "border-width": 4, "border-color": "#e07a00" } },
        { selector: "edge", style: { width: 1.5, "curve-style": "bezier", "line-color": "#c5cdd9", "target-arrow-shape": "none", label: "data(label)", "font-size": 8, color: "#4b586b" } },
        ...Object.entries(EDGE_STYLE).map(([t, s]) => ({ selector: `edge[type = "${t}"]`, style: {
          "line-color": s.color, width: s.width, "line-style": s.dashed ? "dashed" : "solid", ...(t === "CITES" ? { "target-arrow-shape": "triangle", "target-arrow-color": s.color } : {}) } as any })),
      ],
      layout: { name: "cose", animate: false, nodeRepulsion: () => 9000, idealEdgeLength: () => 70, randomize: false } as any,
    });
    instance.on("tap", "node", (ev) => {
      const d = ev.target.data();
      onSelect?.({ id: d.id, type: d.type, label: d.full, paper_id: d.paper_id });
    });
    cy.current = instance;
    return () => { instance.destroy(); cy.current = null; };
  }, [data, hideTypes.join(","), onSelect]);

  useEffect(() => {
    const c = cy.current;
    if (!c || !focus) return;
    c.nodes().unselect();
    const n = c.nodes().filter((x) => (x.data("full") ?? "").toLowerCase().includes(focus.toLowerCase()) || (x.data("paper_id") ?? "").includes(focus));
    n.select();
    if (n.length) c.animate({ fit: { eles: n, padding: 120 }, duration: 250 });
  }, [focus]);

  return <div ref={ref} className="cy" style={{ height }} role="img" aria-label={`Graphe de connaissances : ${data.nodes.length} nœuds, ${data.edges.length} relations`} data-testid="graph" />;
}
