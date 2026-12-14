import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { Chip, ErrorBox, Spinner } from "../components/ui";

export default function System() {
  const [checks, setChecks] = useState<any>(null); const [health, setHealth] = useState<any>(null);
  const [error, setError] = useState<unknown>(null);
  const [form, setForm] = useState({ query: "retrieval augmented generation", max_results: 150, enrich_openalex: true });
  const [job, setJob] = useState<any>(null);
  const timer = useRef<number | null>(null);
  const refresh = () => { setError(null); api.health().then(setHealth).catch(setError); api.checks().then(setChecks).catch(setError); };
  useEffect(() => { refresh(); return () => { if (timer.current) window.clearInterval(timer.current); }; }, []);

  async function ingest() {
    setError(null);
    try {
      const { job_id } = await api.ingest(form);
      setJob({ status: "running" });
      timer.current = window.setInterval(async () => {
        const j = await api.job(job_id); setJob(j);
        if (j.status !== "running") { window.clearInterval(timer.current!); refresh(); }
      }, 2000);
    } catch (e) { setError(e); }
  }
  const dot = (ok?: boolean) => <Chip tone={ok ? "green" : "red"}>{ok ? "connecté" : "indisponible"}</Chip>;
  const m = checks?.models?.ollama;
  return (
    <>
      <h2>Système</h2>
      <p className="lede">État des services locaux et préparation du corpus. Tout le traitement reste sur cet ordinateur.</p>
      <ErrorBox error={error} />
      <div className="panel"><div className="row" style={{ justifyContent: "space-between" }}><h3 style={{ margin: 0 }}>Services</h3><button className="btn small ghost" onClick={refresh}>Actualiser</button></div>
        {health && <p>API {dot(health.status === "ok")} · {health.papers} articles dans le corpus · inférence locale uniquement</p>}
        {checks && <table><tbody>
          <tr><td>Qdrant (vecteurs)</td><td>{dot(checks.qdrant.ok)}</td><td className="muted">{checks.qdrant.ok ? `${checks.qdrant.points} points` : checks.qdrant.error}</td></tr>
          <tr><td>Neo4j (graphe)</td><td>{dot(checks.neo4j.ok)}</td><td className="muted">{checks.neo4j.ok ? JSON.stringify(checks.neo4j.stats) : checks.neo4j.error}</td></tr>
          <tr><td>Ollama (modèle de langage)</td><td>{dot(checks.llm.ok)}</td><td className="muted">{checks.llm.ok ? `version ${checks.llm.version}` : checks.llm.error}</td></tr>
          <tr><td>Embeddings et relecteur</td><td>{dot(true)}</td><td className="muted">{checks.models.embedding.model} · {checks.models.reranker.model}</td></tr>
          <tr><td>Modèles Ollama</td><td>{dot(m?.ok)}</td><td className="muted">{m?.pull_commands?.length ? <>À installer : <code>{m.pull_commands.join(" ; ")}</code></> : m?.ok ? "tous présents" : m?.error}</td></tr>
        </tbody></table>}
      </div>
      <div className="panel"><h3 style={{ marginTop: 0 }}>Ingestion arXiv (cs.CL, cs.AI, cs.IR)</h3>
        <div className="row">
          <div style={{ flex: 2, minWidth: 220 }}><label htmlFor="iq">Sujet</label><input id="iq" value={form.query} onChange={(e) => setForm({ ...form, query: e.target.value })} /></div>
          <div style={{ width: 120 }}><label htmlFor="im">Articles max</label><input id="im" type="number" min={1} max={5000} value={form.max_results} onChange={(e) => setForm({ ...form, max_results: +e.target.value })} /></div>
          <label style={{ display: "inline-flex", gap: 6, margin: 0, fontWeight: 400, alignSelf: "flex-end" }}><input type="checkbox" style={{ width: "auto" }} checked={form.enrich_openalex} onChange={(e) => setForm({ ...form, enrich_openalex: e.target.checked })} />Ajouter les citations (OpenAlex)</label>
          <button className="btn" style={{ alignSelf: "flex-end" }} disabled={job?.status === "running"} onClick={ingest}>{job?.status === "running" ? <><Spinner />Ingestion…</> : "Lancer l'ingestion"}</button>
        </div>
        {job?.status === "finished" && <div className="notice ok">Ingestion terminée.<pre className="json">{JSON.stringify(job.result, null, 2)}</pre></div>}
        {job?.status === "failed" && <div className="notice err">L'ingestion a échoué : {job.error}</div>}
      </div>
    </>
  );
}
