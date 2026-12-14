import type { AskResponse, EvalResult, GraphData, Job, Paper, RagConfig, Trace, TraceRow, Contradiction } from "./types";

export const API_BASE: string = (import.meta as any).env?.VITE_API_URL ?? "";

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string, public requestId?: string) { super(message); }
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch(`${API_BASE}${path}`, { headers: { "Content-Type": "application/json" }, ...init });
  } catch {
    throw new ApiError(0, "network", "Le serveur ne répond pas. Vérifiez que l'API tourne sur " + (API_BASE || "ce domaine") + ".");
  }
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new ApiError(r.status, body.error ?? "error", body.message ?? `Erreur ${r.status}`, body.request_id);
  return body as T;
}
const post = <T,>(p: string, data: unknown) => req<T>(p, { method: "POST", body: JSON.stringify(data) });
const qs = (o: Record<string, string | number | undefined | null>) =>
  Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`).join("&");

export const api = {
  health: () => req<{ status: string; papers: number; version: string }>("/health"),
  checks: async () => ({
    qdrant: await req<any>("/check/qdrant"), neo4j: await req<any>("/check/neo4j"),
    llm: await req<any>("/check/llm"), models: await req<any>("/check/models"),
  }),
  ask: (question: string, config: RagConfig, top_k?: number) => post<AskResponse>("/ask", { question, config, top_k }),
  configs: () => req<{ id: RagConfig }[]>("/configs"),
  papers: (p: { q?: string; category?: string; year_min?: number; year_max?: number; limit?: number; offset?: number }) =>
    req<{ total: number; items: Paper[] }>(`/papers?${qs(p)}`),
  paper: (id: string) => req<{ paper: Paper; graph_context: any }>(`/papers/${id}`),
  graph: (ids?: string[]) => req<GraphData>(`/graph?${qs({ paper_ids: ids?.join(","), limit: 150 })}`),
  contradictions: (b: { paper_a?: string; paper_b?: string; question?: string }) =>
    post<{ results: Contradiction[]; papers?: string[] }>("/contradictions", b),
  traces: () => req<TraceRow[]>("/traces"),
  trace: (id: string) => req<Trace>(`/traces/${id}`),
  ingest: (b: { query: string; max_results: number; enrich_openalex: boolean }) => post<{ job_id: string }>("/ingest", b),
  job: (id: string) => req<Job>(`/jobs/${id}`),
  evaluate: (b: { dataset: string; repetitions: number; limit?: number; use_ragas: boolean }) => post<{ job_id: string }>("/evaluate", b),
  evalProgress: () => req<{ done: number; total: number; status: string }>("/evaluation/progress"),
  evalResults: (run_id?: string) =>
    req<{ runs: string[]; status?: string; message?: string; run_id?: string; result?: EvalResult }>(`/evaluation/results?${qs({ run_id })}`),
};
