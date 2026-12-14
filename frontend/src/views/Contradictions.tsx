import { useEffect, useState } from "react";
import { api } from "../api";
import { Chip, ErrorBox, Spinner, fmt, labelFr, labelTone } from "../components/ui";
import type { Contradiction, Paper } from "../types";

export default function Contradictions({ prefill }: { prefill: { a?: string; b?: string } }) {
  const [a, setA] = useState(prefill.a ?? ""); const [b, setB] = useState(prefill.b ?? "");
  const [question, setQuestion] = useState("");
  const [papers, setPapers] = useState<Paper[]>([]);
  const [res, setRes] = useState<Contradiction[] | null>(null);
  const [busy, setBusy] = useState(false); const [error, setError] = useState<unknown>(null);
  useEffect(() => { api.papers({ limit: 200 }).then((d) => setPapers(d.items)).catch(setError); }, []);
  useEffect(() => { if (prefill.a) setA(prefill.a); if (prefill.b) setB(prefill.b); }, [prefill.a, prefill.b]);

  async function run(body: { paper_a?: string; paper_b?: string; question?: string }) {
    setBusy(true); setError(null);
    try { setRes((await api.contradictions(body)).results); } catch (e) { setError(e); } finally { setBusy(false); }
  }
  const opt = papers.map((p) => <option key={p.paper_id} value={p.paper_id}>{p.paper_id} — {p.title.slice(0, 70)}</option>);
  return (
    <>
      <h2>Contradictions et convergences</h2>
      <p className="lede">Comparez deux articles, ou laissez le système chercher des paires liées sur une question. Une contradiction n'est affichée que si les deux preuves existent mot pour mot dans les résumés et si les conditions expérimentales sont comparables.</p>
      <div className="grid2">
        <div className="panel"><h3 style={{ marginTop: 0 }}>Comparer deux articles</h3>
          <label htmlFor="pa">Article A</label><select id="pa" value={a} onChange={(e) => setA(e.target.value)}><option value="">Choisir…</option>{opt}</select>
          <label htmlFor="pb" style={{ marginTop: 8 }}>Article B</label><select id="pb" value={b} onChange={(e) => setB(e.target.value)}><option value="">Choisir…</option>{opt}</select>
          <p><button className="btn" disabled={busy || !a || !b || a === b} onClick={() => run({ paper_a: a, paper_b: b })}>{busy ? <><Spinner />Analyse…</> : "Comparer"}</button></p></div>
        <div className="panel"><h3 style={{ marginTop: 0 }}>Chercher sur une question</h3>
          <label htmlFor="cq">Question</label><textarea id="cq" value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="dense retrieval open domain recall" />
          <p><button className="btn" disabled={busy || question.trim().length < 3} onClick={() => run({ question })}>{busy ? <><Spinner />Analyse…</> : "Trouver des paires liées"}</button></p></div>
      </div>
      <ErrorBox error={error} />
      {res && res.length === 0 && <div className="notice">Aucune paire d'articles suffisamment liée n'a été trouvée pour cette question.</div>}
      {res?.map((c, i) => (
        <div className="panel" key={i}>
          <div className="row"><Chip tone={labelTone(c.classification)}>{labelFr[c.classification]}</Chip>
            <span>confiance <b>{fmt(c.confidence, 2)}</b></span>
            <Chip tone={c.verification_status === "verified" ? "green" : "amber"}>preuves {c.verification_status === "verified" ? "vérifiées" : c.verification_status === "rejected" ? "rejetées" : "non vérifiées"}</Chip>
            <span className="muted">lien dans le graphe : {c.graph_relationship}</span></div>
          <div className="grid2" style={{ marginTop: 10 }}>
            {[["A", c.paper_a, c.title_a, c.claim_a, c.evidence_a], ["B", c.paper_b, c.title_b, c.claim_b, c.evidence_b]].map(([k, id, t, cl, ev]) => (
              <div key={k}><b>{id}</b> — {t}<p><b>Affirmation :</b> {cl || "—"}</p><p className="muted">Preuve : « {ev || "aucune"} »</p></div>))}
          </div>
          <p>{c.explanation}</p>
          {c.context_differences.length > 0 && <p className="muted">Différences de contexte : {c.context_differences.join(" ; ")}</p>}
        </div>))}
    </>
  );
}
