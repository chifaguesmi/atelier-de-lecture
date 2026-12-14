import { useState } from "react";
import { api } from "../api";
import GraphView, { GraphLegend } from "../components/GraphView";
import { Chip, ErrorBox, Spinner, fmt, labelFr, labelTone, pct } from "../components/ui";
import type { AskResponse, ClaimVerdict, RagConfig } from "../types";

export const CONFIGS: { id: RagConfig; name: string; desc: string }[] = [
  { id: "vector_rag", name: "1. Vector RAG", desc: "Recherche par le sens seule, puis rédaction." },
  { id: "hybrid_rag", name: "2. Hybrid RAG", desc: "Sens + mots-clés (BM25), fusion RRF, reranking." },
  { id: "graph_rag", name: "3. GraphRAG", desc: "Hybride + contexte du graphe injecté dans la rédaction." },
  { id: "agentic_graph_rag", name: "4. Agentic GraphRAG", desc: "Planificateur, contradictions, vérification de chaque phrase." },
];

export default function Workspace({ onOpenPaper, state, setState }: {
  onOpenPaper: (id: string) => void; state: AskResponse | null; setState: (r: AskResponse | null) => void }) {
  const [q, setQ] = useState("");
  const [config, setConfig] = useState<RagConfig>("agentic_graph_rag");
  const [topK, setTopK] = useState(5);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  async function run() {
    setBusy(true); setError(null);
    try { setState(await api.ask(q.trim(), config, topK)); } catch (e) { setError(e); setState(null); } finally { setBusy(false); }
  }

  return (
    <>
      <h2>Poser une question de recherche</h2>
      <p className="lede">La réponse est rédigée à partir des articles de votre corpus local. Chaque phrase affichée a été vérifiée contre ses sources.</p>
      <div className="panel">
        <label htmlFor="q">Votre question (français ou anglais)</label>
        <textarea id="q" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Quelles sont les limites du RAG vectoriel classique ?" />
        <div className="configs" role="group" aria-label="Configuration">
          {CONFIGS.map((c) => (
            <button key={c.id} className="cfg" aria-pressed={config === c.id} onClick={() => setConfig(c.id)}><b>{c.name}</b><span>{c.desc}</span></button>
          ))}
        </div>
        <div className="row">
          <div style={{ width: 110 }}><label htmlFor="k">Articles (top-k)</label>
            <input id="k" type="number" min={1} max={20} value={topK} onChange={(e) => setTopK(Number(e.target.value))} /></div>
          <button className="btn" disabled={busy || q.trim().length < 3} onClick={run} style={{ alignSelf: "flex-end" }}>
            {busy ? <><Spinner />Recherche en cours…</> : "Lancer la recherche"}
          </button>
        </div>
      </div>
      <ErrorBox error={error} />
      {state && <Result r={state} onOpenPaper={onOpenPaper} />}
    </>
  );
}

function Claim({ v, onOpenPaper }: { v: ClaimVerdict; onOpenPaper: (id: string) => void }) {
  return (
    <>
      <div className="claim">{v.claim}
        {v.cited_paper_ids.map((id) => id === "graph" ? <span key={id} className="cite" title="Fait issu du graphe de connaissances">graphe</span> :
          <button key={id} className="cite" onClick={() => onOpenPaper(id)} aria-label={`Ouvrir l'article ${id}`}>{id}</button>)}
      </div>
      <div className="claim-note"><b>Soutenue</b> · score {fmt(v.score, 2)} · {v.method}{v.evidence && <div title={v.evidence}>« {v.evidence.slice(0, 110)}{v.evidence.length > 110 ? "…" : ""} »</div>}</div>
    </>
  );
}

export function Result({ r, onOpenPaper }: { r: AskResponse; onOpenPaper: (id: string) => void }) {
  const accepted = r.verdicts.filter((v) => v.supported);
  const hasVerification = r.verdicts.length > 0;
  return (
    <>
      <div className="panel" aria-live="polite">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h3 style={{ margin: 0 }}>Réponse</h3>
          <div className="row">
            <Chip>{r.config}</Chip>
            {r.grounding_rate != null && <Chip tone={r.grounding_rate >= 0.8 ? "green" : "amber"}>ancrage {pct(r.grounding_rate)}</Chip>}
            <Chip>{(r.duration_ms / 1000).toFixed(1)} s</Chip>
            <span className="muted">trace <code>{r.trace_id}</code></span>
          </div>
        </div>
        {r.non_answer ? (
          <div className="notice" role="status"><b>Pas de réponse fiable.</b> {r.non_answer_reason ?? ""}<div style={{ marginTop: 6 }}>{r.answer}</div></div>
        ) : hasVerification ? (
          <div className="annot">
            <div>{accepted.map((v, i) => <Claim key={i} v={v} onOpenPaper={onOpenPaper} />)}</div>
            <div className="muted" style={{ paddingTop: 6 }}>Chaque phrase porte sa note de vérification : score du juge local et extrait exact de la source.</div>
          </div>
        ) : (
          <>
            <p style={{ font: "17px/1.65 var(--serif)", margin: "10px 0" }}>{r.answer}</p>
            <div className="notice">Cette configuration ne vérifie pas les phrases (le vérificateur appartient à la configuration 4).</div>
          </>
        )}
        {r.search_query && <p className="muted">Requête de recherche : <code>{r.search_query}</code>{r.plan && <> · intention : {r.plan.intent} · langue : {r.plan.language}</>}</p>}
        {r.errors.length > 0 && <div className="notice err">{r.errors.map((e, i) => <div key={i}>{e}</div>)}</div>}
      </div>

      {r.rejected_claims.length > 0 && (
        <div className="panel"><h3 style={{ marginTop: 0 }}>Phrases rejetées ({r.rejected_claims.length})</h3>
          {r.rejected_claims.map((v, i) => (
            <div key={i} style={{ marginBottom: 10 }}><span className="rejected">{v.claim}</span>
              <div className="muted">score {fmt(v.score, 2)} · {v.explanation || "non soutenue par les sources"}</div></div>))}
        </div>
      )}

      <div className="grid2">
        <div className="panel"><h3 style={{ marginTop: 0 }}>Articles utilisés ({r.sources.length})</h3>
          {r.sources.map((s) => (
            <div key={s.paper_id} style={{ marginBottom: 10 }}>
              <button className="chip link" onClick={() => onOpenPaper(s.paper_id)}>{s.paper_id}</button>{" "}
              <a href={s.abs_url} target="_blank" rel="noreferrer">{s.title}</a>
              <div className="muted">{s.authors.slice(0, 3).join(", ")}{s.authors.length > 3 ? " et al." : ""} · {s.year}</div>
            </div>))}
        </div>
        <div className="panel"><h3 style={{ marginTop: 0 }}>Résultats de la recherche</h3>
          <table><thead><tr><th>Article</th><th className="num">Sens</th><th className="num">BM25</th><th className="num">Rerank</th></tr></thead>
            <tbody>{r.candidates.map((c) => <tr key={c.paper_id}><td>{c.paper_id}</td><td className="num">{c.dense_rank ?? "—"}</td><td className="num">{c.bm25_rank ?? "—"}</td><td className="num">{fmt(c.rerank_score, 2)}</td></tr>)}</tbody></table>
          <p className="muted">Rangs dans la recherche par le sens et par les mots ; score du relecteur local.</p>
        </div>
      </div>

      {r.graph.nodes.length > 0 && (
        <div className="panel"><h3 style={{ marginTop: 0 }}>Carte de provenance</h3>
          <GraphLegend /><GraphView data={r.graph} height={380} />
          {r.graph_context && <details><summary>Contexte du graphe transmis au rédacteur</summary><pre className="json">{r.graph_context}</pre></details>}
        </div>
      )}

      {r.contradictions.length > 0 && (
        <div className="panel"><h3 style={{ marginTop: 0 }}>Relations entre articles</h3>
          {r.contradictions.map((c, i) => (
            <div key={i} style={{ marginBottom: 12 }}>
              <Chip tone={labelTone(c.classification)}>{labelFr[c.classification]}</Chip> <b>{c.paper_a}</b> ↔ <b>{c.paper_b}</b> · confiance {fmt(c.confidence, 2)}
              <div className="muted">{c.explanation}</div></div>))}
        </div>
      )}
      <div className="panel"><h3 style={{ marginTop: 0 }}>Durée par étape</h3>
        <div className="row">{Object.entries(r.timings_ms).map(([k, v]) => <Chip key={k}>{k} {v} ms</Chip>)}</div></div>
    </>
  );
}
