"""RAGAS branché sur le LLM Ollama LOCAL et sur les embeddings BGE locaux (aucune API externe).

Métriques : faithfulness, answer relevancy, context precision, context recall.
Meilleur effort : si RAGAS / langchain-ollama sont absents ou si Ollama ne répond pas, le résultat est
`{"status": "unavailable", "reason": ...}` — jamais de valeurs inventées.
"""
from __future__ import annotations

import logging
from typing import Any

from app.config import Settings
from app.embeddings import Embedder

log = logging.getLogger(__name__)


def _lc_embeddings(embedder: Embedder):
    from langchain_core.embeddings import Embeddings

    class LocalBGE(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return embedder.embed_texts(texts).tolist()

        def embed_query(self, text: str) -> list[float]:
            return embedder.embed_text(text, is_query=True).tolist()

    return LocalBGE()


def build_dataset(samples: list[dict]):
    from ragas import EvaluationDataset

    return EvaluationDataset.from_list([
        {"user_input": s["question"], "retrieved_contexts": s["contexts"], "response": s["response"],
         "reference": s["reference"]} for s in samples])


def evaluate_with_ragas(samples_by_config: dict[str, list[dict]], settings: Settings, embedder: Embedder) -> dict[str, Any]:
    if not samples_by_config or not any(samples_by_config.values()):
        return {"status": "pending", "reason": "aucun échantillon avec réponse et référence"}
    try:
        from langchain_ollama import ChatOllama
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            ResponseRelevancy,
        )
    except Exception as exc:  # noqa: BLE001
        return {"status": "unavailable", "reason": f"RAGAS/langchain-ollama non importable: {exc}"}
    model = settings.model_for("evaljudge")
    llm = LangchainLLMWrapper(ChatOllama(model=model, base_url=settings.ollama_base_url, temperature=0,
                                         num_ctx=settings.llm_num_ctx))
    emb = LangchainEmbeddingsWrapper(_lc_embeddings(embedder))
    out: dict[str, Any] = {"status": "ok", "judge_model": model}
    for cfg, samples in samples_by_config.items():
        if not samples:
            out[cfg] = {"status": "pending"}
            continue
        try:
            res = evaluate(build_dataset(samples), metrics=[Faithfulness(), ResponseRelevancy(),
                                                            LLMContextPrecisionWithReference(), LLMContextRecall()],
                           llm=llm, embeddings=emb, show_progress=False, raise_exceptions=False)
            df = res.to_pandas()
            out[cfg] = {c: float(df[c].mean()) for c in df.columns
                        if c not in ("user_input", "retrieved_contexts", "response", "reference")
                        and df[c].notna().any()}
            out[cfg]["n_samples"] = len(samples)
        except Exception as exc:  # noqa: BLE001
            out[cfg] = {"status": "unavailable", "reason": str(exc)}
    return out
