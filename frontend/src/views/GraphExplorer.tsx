import { useEffect, useState } from "react";
import { api } from "../api";
import GraphView, { GraphLegend } from "../components/GraphView";
import { ErrorBox, Spinner } from "../components/ui";
import type { AskResponse, GraphData } from "../types";

export default function GraphExplorer({ last, onOpenPaper }: { last: AskResponse | null; onOpenPaper: (id: string) => void }) {
  const [data, setData] = useState<GraphData | null>(null);
  const [mode, setMode] = useState<"all" | "answer">("all");
  const [hide, setHide] = useState<string[]>([]);
  const [find, setFind] = useState("");
  const [sel, setSel] = useState<{ id: string; type: string; label: string; paper_id?: string | null } | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    setError(null);
    if (mode === "answer" && last) { setData(last.graph); return; }
    api.graph().then(setData).catch(setError);
  }, [mode, last]);

  const toggle = (t: string) => setHide((h) => (h.includes(t) ? h.filter((x) => x !== t) : [...h, t]));
  return (
    <>
      <h2>Graphe de connaissances</h2>
      <p className="lede">Articles, auteurs et catégories stockés dans Neo4j, avec les citations et les relations de convergence ou de contradiction détectées.</p>
      <ErrorBox error={error} />
      <div className="panel">
        <div className="row">
          <button className={`btn small ${mode === "all" ? "" : "ghost"}`} onClick={() => setMode("all")}>Corpus entier</button>
          <button className={`btn small ${mode === "answer" ? "" : "ghost"}`} disabled={!last} onClick={() => setMode("answer")}>Dernière réponse</button>
          {["Author", "Category"].map((t) => (
            <label key={t} style={{ display: "inline-flex", gap: 6, margin: 0, fontWeight: 400 }}>
              <input type="checkbox" style={{ width: "auto" }} checked={!hide.includes(t)} onChange={() => toggle(t)} />{t === "Author" ? "Auteurs" : "Catégories"}</label>))}
          <input style={{ width: 220 }} placeholder="Trouver un article ou un auteur" value={find} onChange={(e) => setFind(e.target.value)} aria-label="Rechercher dans le graphe" />
        </div>
        <GraphLegend />
        {!data ? <p><Spinner />Chargement…</p> : data.nodes.length === 0 ?
          <div className="notice">Le graphe est vide. Lancez une ingestion depuis l'onglet Système.</div> :
          <GraphView data={data} height={560} hideTypes={hide} focus={find} onSelect={setSel} />}
      </div>
      {sel && <div className="panel"><b>{sel.type === "Paper" ? "Article" : sel.type}</b> : {sel.label}
        {sel.paper_id && <> <button className="btn small ghost" onClick={() => onOpenPaper(sel.paper_id!)}>Voir la fiche</button></>}</div>}
    </>
  );
}
