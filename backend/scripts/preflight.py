#!/usr/bin/env python
"""Vérifie que tout est prêt AVANT d'utiliser l'application. Affiche OK/ÉCHEC + la commande qui corrige.
Usage : python scripts/preflight.py [--strict]   (code de sortie 1 si un contrôle bloquant échoue)"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import get_settings

results: list[tuple[str, bool, str, str]] = []  # (nom, ok, détail, correction)


def check(name: str, fn, fix: str, blocking: bool = True):
    try:
        ok, detail = fn()
    except Exception as exc:  # noqa: BLE001
        ok, detail = False, f"{type(exc).__name__}: {str(exc)[:160]}"
    results.append((name, ok, detail, fix if not ok else ""))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="exige aussi corpus non vide et modèles BGE présents")
    a = ap.parse_args()
    s = get_settings()
    print(f"Backend LLM : Ollama {s.ollama_base_url} | embeddings={s.embedding_backend} reranker={s.reranker_backend} "
          f"graphe={s.graph_backend}\n")

    from app.services import build_services
    try:
        sv = build_services(s)
    except Exception as exc:  # noqa: BLE001
        print(f"ÉCHEC  construction des services : {exc}")
        return 1

    def llm():
        p = sv.llm.ping()
        return bool(p.get("ok")), str(p)[:160]
    check("Ollama joignable", llm, "ollama serve   (Docker : docker compose up -d ollama)")

    def models():
        st = sv.llm.models_status()
        if "error" in st:
            return False, st["error"]
        missing = [m for m, ok in st.get("wanted", {}).items() if not ok]
        need = [m for m in missing if m == s.llm_model or m == s.model_for("writer")]
        return not need, (f"manquants : {missing}" if missing else "tous présents")
    check("Modèle LLM installé", models, f"ollama pull {s.llm_model}")

    check("Qdrant", lambda: (lambda p: (bool(p.get("ok")), str(p)[:120]))(sv.vector.ping()),
          "docker compose up -d qdrant   puis   python scripts/init_db.py")
    if s.graph_backend == "neo4j":
        check("Neo4j", lambda: (lambda p: (bool(p.get("ok")), str(p)[:120]))(sv.graph.ping()),
              "docker compose up -d neo4j ; vérifiez NEO4J_PASSWORD dans .env (attendre ~30 s)")

    def emb():
        v = sv.embedder.embed_texts(["test"])
        return v.shape[1] > 0, f"dimension {v.shape[1]}"
    check("Embeddings", emb, "pip install -r requirements.txt  puis  python scripts/setup_models.py --skip-ollama  (BAAI/bge-base-en-v1.5)")

    def corpus():
        n = sv.corpus.count()
        return n > 0, f"{n} articles"
    check("Corpus non vide", corpus, "python scripts/run_ingestion.py --max-results 150")

    width = max(len(r[0]) for r in results)
    blocking_fail = False
    for name, ok, detail, fix in results:
        print(f"{'OK   ' if ok else 'ÉCHEC'}  {name.ljust(width)}  {detail}")
        if fix:
            print(f"       -> {fix}")
        if not ok and (name != "Corpus non vide" or a.strict):
            blocking_fail = True
    print("\n" + ("Tout est prêt." if not blocking_fail else "Corrigez les points en ÉCHEC puis relancez ce script."))
    return 1 if blocking_fail else 0


if __name__ == "__main__":
    sys.exit(main())
