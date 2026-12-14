import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { Chip, ErrorBox, Spinner, download, fmt, pct } from "../components/ui";
import type { EvalResult, MetricStat } from "../types";

const NAMES: Record<string, string> = { vector_rag: "Vector RAG", hybrid_rag: "Hybrid RAG", graph_rag: "GraphRAG", agentic_graph_rag: "Agentic GraphRAG" };

function Bars({ title, metric, res, max = 1, percent = true }: { title: string; metric: string; res: EvalResult; max?: number; percent?: boolean }) {
  return <div><h3 style={{ marginTop: 0 }}>{title}</h3>
    {Object.entries(res.summary).map(([cfg, s]) => {
      const v = s[metric]; const m = typeof v === "number" ? v : v && typeof v === "object" ? (v as MetricStat).mean : null;
      const sd = v && typeof v === "object" ? (v as MetricStat).std : null;
      return <div className="bar" key={cfg}><span>{NAMES[cfg] ?? cfg}</span>
        <div className="track"><div className="fill" style={{ width: m == null ? 0 : `${Math.min(100, (m / max) * 100)}%` }} /></div>
        <span className="num">{m == null ? "—" : percent ? pct(m) : fmt(m, 0)}{sd ? ` ±${percent ? Math.round(sd * 100) : sd.toFixed(0)}` : ""}</span></div>;
    })}</div>;
}

export default function Evaluation() {
  const [data, setData] = useState<Awaited<ReturnType<typeof api.evalResults>> | null>(null);
  const [runId, setRunId] = useState<string | undefined>();
  const [form, setForm] = useState({ dataset: "mvp", repetitions: 3, limit: "", ragas: false });
  const [prog, setProg] = useState<{ done: number; total: number } | null>(null);
  const [error, setError] = useState<unknown>(null);
  const timer = useRef<number | null>(null);

  const load = (id?: string) => api.evalResults(id).then(setData).catch(setError);
  useEffect(() => { load(runId); }, [runId]);
  useEffect(() => () => { if (timer.current) window.clearInterval(timer.current); }, []);

  async function start() {
    setError(null);
    try {
      const { job_id } = await api.evaluate({ dataset: form.dataset, repetitions: form.repetitions, limit: form.limit ? +form.limit : undefined, use_ragas: form.ragas });
      timer.current = window.setInterval(async () => {
        const [p, j] = await Promise.all([api.evalProgress(), api.job(job_id)]);
        setProg(p);
        if (j.status !== "running") {
          window.clearInterval(timer.current!); setProg(null);
          if (j.status === "failed") setError(new Error(j.error ?? "échec de l'évaluation")); else load();
        }
      }, 1500);
    } catch (e) { setError(e); }
  }

  const res = data?.result;
  const metricCols = res ? ["precision@5", "recall@5", "mrr", "ndcg@5", "faithfulness", "hallucination_rate", "answer_relevancy", "context_precision", "context_recall", "grounding_rate_internal", "latency_ms"] : [];
  const keyed = (cfg: Record<string, any>, k: string) => Object.keys(cfg).find((x) => x === k || x.startsWith(k.split("@")[0] + "@")) ;
  function csv() {
    if (!res) return;
    const lines = [["config", ...metricCols, "non_answer_rate_in_domain", "ood_rejection_accuracy"].join(",")];
    for (const [cfg, s] of Object.entries(res.summary)) {
      lines.push([cfg, ...metricCols.map((m) => { const k = keyed(s, m); const v = k ? (s[k] as MetricStat) : null; return v && v.mean != null ? v.mean : ""; }),
        s.non_answer_rate_in_domain ?? "", s.ood_rejection_accuracy ?? ""].join(","));
    }
    download(`${res.run_id}_summary.csv`, lines.join("\n"));
  }

  return (
    <>
      <h2>Comparaison des quatre configurations</h2>
      <p className="lede">Mêmes questions, mêmes réglages : seule la brique ajoutée change. Les valeurs viennent des exécutions réelles ; sans exécution, rien n'est affiché.</p>
      <ErrorBox error={error} />
      <div className="panel"><h3 style={{ marginTop: 0 }}>Lancer une évaluation</h3>
        <div className="row">
          <div style={{ width: 160 }}><label htmlFor="ds">Jeu de questions</label><input id="ds" value={form.dataset} onChange={(e) => setForm({ ...form, dataset: e.target.value })} /></div>
          <div style={{ width: 110 }}><label htmlFor="rp">Répétitions</label><input id="rp" type="number" min={1} max={10} value={form.repetitions} onChange={(e) => setForm({ ...form, repetitions: +e.target.value })} /></div>
          <div style={{ width: 110 }}><label htmlFor="lm">Limite</label><input id="lm" placeholder="toutes" value={form.limit} onChange={(e) => setForm({ ...form, limit: e.target.value })} /></div>
          <label style={{ display: "inline-flex", gap: 6, margin: 0, fontWeight: 400, alignSelf: "flex-end" }}><input type="checkbox" style={{ width: "auto" }} checked={form.ragas} onChange={(e) => setForm({ ...form, ragas: e.target.checked })} />Ajouter RAGAS</label>
          <button className="btn" style={{ alignSelf: "flex-end" }} disabled={!!prog} onClick={start}>{prog ? <><Spinner />{prog.done}/{prog.total}</> : "Lancer l'évaluation"}</button>
        </div></div>
      {data?.status === "pending" && <div className="notice">{data.message} Préparez un jeu de questions (voir data/evaluation/README.md) puis lancez l'évaluation.</div>}
      {res && <>
        <div className="panel"><div className="row" style={{ justifyContent: "space-between" }}>
          <div><b>{res.run_id}</b> <span className="muted">· {res.n_questions} questions × {res.repetitions} répétitions · {res.model} · top-{res.top_k}</span></div>
          <div className="row">{data!.runs.length > 1 && <select style={{ width: 200 }} value={data!.run_id} onChange={(e) => setRunId(e.target.value)} aria-label="Exécution">{data!.runs.map((r) => <option key={r}>{r}</option>)}</select>}
            <button className="btn small ghost" onClick={csv}>Exporter CSV</button>
            <button className="btn small ghost" onClick={() => download(`${res.run_id}.json`, JSON.stringify(res, null, 2), "application/json")}>Exporter JSON</button></div></div></div>
        <div className="grid2">
          <div className="panel"><Bars title="Précision des articles retrouvés" metric="precision@5" res={res} /></div>
          <div className="panel"><Bars title="Rappel des articles pertinents" metric="recall@5" res={res} /></div>
          <div className="panel"><Bars title="Fidélité aux sources (juge indépendant)" metric="faithfulness" res={res} /></div>
          <div className="panel"><Bars title="Taux de non-réponse (questions du domaine)" metric="non_answer_rate_in_domain" res={res} /></div>
          <div className="panel"><Bars title="Refus des questions hors domaine" metric="ood_rejection_accuracy" res={res} /></div>
          <div className="panel"><Bars title="Latence moyenne (ms)" metric="latency_ms" res={res} max={Math.max(...Object.values(res.summary).map((s) => (s.latency_ms as MetricStat)?.mean ?? 0), 1)} percent={false} /></div>
        </div>
        <div className="panel" style={{ overflow: "auto" }}><h3 style={{ marginTop: 0 }}>Tableau complet (moyenne ± écart-type entre répétitions)</h3>
          <table><thead><tr><th>Configuration</th>{metricCols.map((m) => <th key={m} className="num">{m}</th>)}</tr></thead>
            <tbody>{Object.entries(res.summary).map(([cfg, s]) => <tr key={cfg}><td>{NAMES[cfg] ?? cfg}</td>
              {metricCols.map((m) => { const k = keyed(s, m); const v = k ? (s[k] as MetricStat) : null; return <td key={m} className="num">{v && v.mean != null ? `${fmt(v.mean, m === "latency_ms" ? 0 : 3)} ±${fmt(v.std, m === "latency_ms" ? 0 : 3)}` : "—"}</td>; })}</tr>)}</tbody></table>
          <p className="muted">« — » signifie que la métrique n'a pas pu être calculée (pas de réponse, ou juge indépendant désactivé).</p></div>
        <div className="panel"><h3 style={{ marginTop: 0 }}>Contradictions (annotations humaines)</h3>
          {(res.contradiction as any).status === "pending" ? <div className="notice">En attente : {(res.contradiction as any).reason}</div> : <pre className="json">{JSON.stringify(res.contradiction, null, 2)}</pre>}</div>
        <div className="panel"><h3 style={{ marginTop: 0 }}>RAGAS</h3><pre className="json">{JSON.stringify(res.ragas, null, 2)}</pre></div>
        <div className="notice">{res.notes.map((n, i) => <div key={i}>{n}</div>)}</div>
      </>}
    </>
  );
}
