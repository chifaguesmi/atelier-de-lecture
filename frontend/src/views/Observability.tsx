import { useEffect, useState } from "react";
import { api } from "../api";
import { Chip, ErrorBox } from "../components/ui";
import type { Trace, TraceRow } from "../types";

export default function Observability({ focusTrace }: { focusTrace: string | null }) {
  const [rows, setRows] = useState<TraceRow[]>([]);
  const [sel, setSel] = useState<string | null>(focusTrace);
  const [trace, setTrace] = useState<Trace | null>(null);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => { api.traces().then(setRows).catch(setError); }, [focusTrace]);
  useEffect(() => { if (focusTrace) setSel(focusTrace); }, [focusTrace]);
  useEffect(() => { if (sel) api.trace(sel).then(setTrace).catch(setError); }, [sel]);

  return (
    <>
      <h2>Exécutions et traçabilité</h2>
      <p className="lede">Chaque question laisse une trace complète : décisions du planificateur, articles retrouvés et scores, contexte du graphe, brouillon, verdict pour chaque phrase.</p>
      <ErrorBox error={error} />
      <div className="grid2">
        <div className="panel" style={{ maxHeight: 640, overflow: "auto" }}>
          {rows.length === 0 ? <div className="notice">Aucune exécution enregistrée. Posez une question dans l'espace de recherche.</div> :
            <table><thead><tr><th>Question</th><th>Config</th><th className="num">Durée</th></tr></thead>
              <tbody>{rows.map((r) => <tr key={r.trace_id} className={sel === r.trace_id ? "sel" : ""}>
                <td><button className="chip link" onClick={() => setSel(r.trace_id)}>{r.trace_id.slice(0, 8)}</button> {r.question.slice(0, 60)}{r.n_errors > 0 && <> <Chip tone="red">{r.n_errors} erreur(s)</Chip></>}</td>
                <td>{r.config}</td><td className="num">{r.duration_ms} ms</td></tr>)}</tbody></table>}
        </div>
        <div className="panel" style={{ maxHeight: 640, overflow: "auto" }}>
          {!trace ? <p className="muted">Sélectionnez une exécution.</p> : <>
            <h3 style={{ marginTop: 0 }}>{trace.question}</h3>
            <p className="muted">{trace.config} · {trace.duration_ms} ms · <code>{trace.trace_id}</code></p>
            {trace.errors.map((e, i) => <div className="notice err" key={i}>{e}</div>)}
            <div className="timeline">{trace.events.map((e, i) => (
              <details key={i} className={`ev ${e.kind === "error" ? "error" : ""}`}>
                <summary><b>{e.node}</b> · {e.kind} <span className="muted">à {e.t_ms} ms</span></summary>
                <pre className="json">{JSON.stringify(e.data, null, 2)}</pre></details>))}</div></>}
        </div>
      </div>
    </>
  );
}
