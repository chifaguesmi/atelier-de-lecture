import { useState } from "react";
import Contradictions from "./views/Contradictions";
import Corpus from "./views/Corpus";
import Evaluation from "./views/Evaluation";
import GraphExplorer from "./views/GraphExplorer";
import Observability from "./views/Observability";
import System from "./views/System";
import Workspace from "./views/Workspace";
import type { AskResponse } from "./types";

const TABS = [["ask", "Recherche"], ["graph", "Graphe"], ["contra", "Contradictions"], ["corpus", "Corpus"], ["trace", "Exécutions"], ["eval", "Évaluation"], ["system", "Système"]] as const;
type Tab = (typeof TABS)[number][0];

export default function App() {
  const [tab, setTab] = useState<Tab>("ask");
  const [last, setLast] = useState<AskResponse | null>(null);
  const [paper, setPaper] = useState<string | null>(null);
  const [pair, setPair] = useState<{ a?: string; b?: string }>({});
  const openPaper = (id: string) => { setPaper(id); setTab("corpus"); };
  return (
    <div className="shell">
      <nav className="rail" aria-label="Navigation">
        <h1>Atelier de lecture<br /><span style={{ fontWeight: 400, fontSize: 13, color: "#8fa0bb" }}>découverte scientifique locale</span></h1>
        {TABS.map(([id, label]) => <button key={id} aria-current={tab === id ? "page" : undefined} onClick={() => setTab(id)}>{label}</button>)}
        <div className="foot">ISIMM · M1 IA<br />Tout est exécuté en local.</div>
      </nav>
      <main>
        {tab === "ask" && <Workspace onOpenPaper={openPaper} state={last} setState={setLast} />}
        {tab === "graph" && <GraphExplorer last={last} onOpenPaper={openPaper} />}
        {tab === "contra" && <Contradictions prefill={pair} />}
        {tab === "corpus" && <Corpus openId={paper} onCompare={(id) => { setPair({ a: id }); setTab("contra"); }} />}
        {tab === "trace" && <Observability focusTrace={last?.trace_id ?? null} />}
        {tab === "eval" && <Evaluation />}
        {tab === "system" && <System />}
      </main>
    </div>
  );
}
