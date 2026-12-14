#!/usr/bin/env python
"""Télécharge les modèles OPEN-SOURCE en local : LLM (Ollama) + BGE embeddings + BGE reranker.
Internet n'est utilisé que pour récupérer les poids ; l'inférence est ensuite 100 % locale."""
import argparse
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import get_settings


def pull_ollama(model: str, base: str) -> None:
    print(f"[ollama] pull {model} ...")
    with httpx.stream("POST", f"{base}/api/pull", json={"model": model, "stream": True}, timeout=None) as r:
        r.raise_for_status()
        last = ""
        for line in r.iter_lines():
            if line:
                st = json.loads(line).get("status", "")
                if st != last:
                    print("   ", st)
                    last = st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ollama", action="store_true")
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--with-fallbacks", action="store_true", help="télécharge aussi les modèles de repli")
    ap.add_argument("--with-nli", action="store_true")
    a = ap.parse_args()
    s = get_settings()
    if not a.skip_ollama:
        models = [s.llm_model] + (s.fallback_models if a.with_fallbacks else [])
        for m in dict.fromkeys(models):
            pull_ollama(m, s.ollama_base_url)
    if not a.skip_hf:
        from sentence_transformers import CrossEncoder, SentenceTransformer
        print(f"[hf] {s.embedding_model}")
        SentenceTransformer(s.embedding_model, device=s.device)
        print(f"[hf] {s.reranker_model}")
        CrossEncoder(s.reranker_model, device=s.device)
        if a.with_nli and s.nli_model:
            print(f"[hf] {s.nli_model}")
            CrossEncoder(s.nli_model, device=s.device)
    print("OK : modèles prêts (poids en cache local).")


if __name__ == "__main__":
    main()
