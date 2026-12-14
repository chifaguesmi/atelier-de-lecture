export type RagConfig = "vector_rag" | "hybrid_rag" | "graph_rag" | "agentic_graph_rag";

export interface Candidate {
  paper_id: string; title: string; abstract: string; authors: string[]; year: number; categories: string[];
  score: number; dense_rank: number | null; bm25_rank: number | null; dense_score: number | null;
  bm25_score: number | null; rerank_score: number | null;
}
export interface ClaimVerdict {
  claim: string; supported: boolean; score: number; cited_paper_ids: string[]; best_paper_id: string | null;
  evidence: string; explanation: string; method: string;
}
export interface SourceRef { paper_id: string; title: string; authors: string[]; year: number; abs_url: string; score: number }
export interface GraphNode { id: string; type: "Paper" | "Author" | "Category" | "ResearchClaim"; label: string; paper_id?: string | null; highlight?: boolean }
export interface GraphEdge { source: string; target: string; type: string; confidence?: number; explanation?: string }
export interface GraphData { nodes: GraphNode[]; edges: GraphEdge[] }
export type Label = "CONVERGENT" | "CONTRADICTORY" | "UNRELATED" | "INSUFFICIENT_EVIDENCE";
export interface Contradiction {
  paper_a: string; paper_b: string; title_a: string; title_b: string; claim_a: string; claim_b: string;
  classification: Label; evidence_a: string; evidence_b: string; explanation: string; confidence: number;
  graph_relationship: string; verification_status: "verified" | "unverified" | "rejected"; context_differences: string[];
}
export interface Plan {
  language: string; intent: string; concepts: string[]; search_query: string; is_multi_hop: boolean;
  is_vague: boolean; is_in_domain: boolean; retrieval_strategy: string; clarification: string | null;
}
export interface AskResponse {
  trace_id: string; config: RagConfig; question: string; search_query: string; answer: string; draft_answer: string;
  non_answer: boolean; non_answer_reason: string | null; grounding_rate: number | null; verdicts: ClaimVerdict[];
  rejected_claims: ClaimVerdict[]; sources: SourceRef[]; candidates: Candidate[]; graph: GraphData;
  graph_context: string; contradictions: Contradiction[]; plan: Plan | null; duration_ms: number;
  timings_ms: Record<string, number>; errors: string[];
}
export interface Paper {
  paper_id: string; title: string; abstract: string; authors: string[]; published: string; year: number;
  categories: string[]; doi: string | null; abs_url: string; pdf_url: string | null; cited_ids: string[];
}
export interface TraceEvent { t_ms: number; node: string; kind: string; duration_ms: number | null; data: unknown }
export interface Trace { trace_id: string; question: string; config: string; started_at: string; duration_ms: number; errors: string[]; events: TraceEvent[] }
export interface TraceRow { trace_id: string; question: string; config: string; started_at: string; duration_ms: number; n_errors: number; non_answer: boolean | null }
export interface MetricStat { mean: number | null; std: number | null; n: number }
export type ConfigSummary = Record<string, MetricStat | number | null>;
export interface EvalResult {
  run_id: string; dataset: string; repetitions: number; n_questions: number; model: string; embedding_model: string; top_k: number;
  summary: Record<string, ConfigSummary>; contradiction: Record<string, unknown>; ragas: Record<string, unknown>; notes: string[];
}
export interface Job { job_id: string; kind: string; status: "running" | "finished" | "failed"; result: unknown; error: string | null }
