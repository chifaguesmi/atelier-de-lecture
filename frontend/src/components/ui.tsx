import type { ReactNode } from "react";
import { ApiError } from "../api";

export const Spinner = () => <span className="spinner" aria-hidden />;
export function ErrorBox({ error }: { error: unknown }) {
  if (!error) return null;
  const e = error as ApiError;
  const hint = e.code === "model_missing" ? " Installez le modèle avec la commande indiquée, puis relancez." :
    e.code === "empty_corpus" ? " Ouvrez l'onglet Système et lancez une ingestion." :
    e.code === "llm_unavailable" ? " Démarrez Ollama (`ollama serve`)." : "";
  return <div className="notice err" role="alert"><b>{e.message ?? String(error)}</b>{hint}{e.requestId ? <div className="muted">Identifiant de requête : {e.requestId}</div> : null}</div>;
}
export const Chip = ({ children, tone = "" }: { children: ReactNode; tone?: "" | "green" | "red" | "amber" }) => <span className={`chip ${tone}`}>{children}</span>;
export const pct = (v: number | null | undefined) => (v == null ? "—" : `${Math.round(v * 100)} %`);
export const fmt = (v: number | null | undefined, d = 3) => (v == null ? "—" : v.toFixed(d));
export function labelTone(l: string): "green" | "red" | "amber" | "" {
  return l === "CONVERGENT" ? "green" : l === "CONTRADICTORY" ? "red" : l === "INSUFFICIENT_EVIDENCE" ? "amber" : "";
}
export const labelFr: Record<string, string> = { CONVERGENT: "Convergent", CONTRADICTORY: "Contradictoire", UNRELATED: "Sans rapport", INSUFFICIENT_EVIDENCE: "Preuves insuffisantes" };
export function download(name: string, content: string, mime = "text/csv") {
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const a = document.createElement("a"); a.href = url; a.download = name; a.click(); URL.revokeObjectURL(url);
}
