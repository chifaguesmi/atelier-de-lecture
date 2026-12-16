# Atelier de lecture — plateforme locale de découverte scientifique

Système agentique de recherche d'articles scientifiques (arXiv cs.CL / cs.AI / cs.IR, 2019–2026) :
recherche hybride (dense + BM25 + RRF), reranking, GraphRAG (Neo4j), agents Planner / Graph / Writer / Verifier,
détection de contradictions, traçabilité JSON et évaluation comparative de 4 configurations.

**Inférence auto-hébergée** : les modèles de langage (Qwen via Ollama), les embeddings `BAAI/bge-base-en-v1.5` et le reranker
`BAAI/bge-reranker-v2-m3` sont open source et exécutés par vous (en local, ou sur un GPU gratuit Kaggle/Colab, voir plus bas).
Aucune API LLM d'un fournisseur tiers (OpenAI, Anthropic, Groq, Gemini…).

## État du projet (honnête)
- **Fait et vérifié** : backend FastAPI + frontend React (7 vues), 4 configurations RAG comparables, vérification des citations,
  détection de contradictions, traçabilité ; **58 tests backend** (couverture ~89 %), 9 tests frontend, lint propre, CI GitHub Actions.
- **Observé sur une vraie machine** : pile Docker complète (Qdrant, Neo4j, Ollama, API) démarrée, 150 articles indexés, réponses réelles obtenues.
- **Pas encore fait** : évaluation chiffrée sur un jeu de questions annoté (aucun résultat de qualité n'est revendiqué), mesures de latence sur GPU,
  corpus plus large pour exploiter le graphe de citations.

Documentation complète : [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md).

## Installation en une commande (Docker)

```bash
./bootstrap.sh              # Linux / macOS ; Windows : .\bootstrap.ps1
```

Crée `.env` (mot de passe Neo4j généré), lance les services, télécharge les modèles, initialise les bases,
ingère 150 articles et exécute le contrôle `preflight`. Le script `bootstrap.ps1` a été exécuté avec succès sous Windows + Docker Desktop.
Vérifier à tout moment : `python scripts/preflight.py` (liste ce qui manque et la commande qui le corrige).

## Démarrage rapide (Docker, étape par étape)

```bash
cp .env.example .env            # changez NEO4J_PASSWORD
docker compose up -d --build    # qdrant, neo4j, ollama, app
docker compose exec ollama ollama pull qwen2.5:7b-instruct
docker compose exec app python scripts/setup_models.py --skip-ollama      # télécharge BGE (embeddings + reranker)
docker compose exec app python scripts/run_ingestion.py --max-results 150  # arXiv + OpenAlex
```

Ouvrez <http://localhost:8000> (interface) ou <http://localhost:8000/docs> (API).

## Démarrage sans Docker

Prérequis : Python 3.12+ (testé en 3.13), Node 20+, Ollama, Qdrant et Neo4j 5 qui tournent.

```bash
# Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example ../.env
python scripts/setup_models.py          # ollama pull + modèles BGE
python scripts/init_db.py               # contrôle les connexions, crée la collection et les contraintes
python scripts/run_ingestion.py --max-results 150
uvicorn app.api.main:get_app --factory --port 8000

# Frontend (autre terminal)
cd frontend
npm ci
VITE_API_URL=http://localhost:8000 npm run dev      # http://localhost:5173
```

## Tests

```bash
cd backend && pip install -r requirements-dev.txt && python -m pytest        # 58 tests (doubles de test, sans réseau)
cd frontend && npm ci && npm test && npm run build                            # vitest (9 tests) + tsc + vite
```

Les tests utilisent un simulateur Ollama et des index en mémoire. Ils ne prouvent PAS le comportement avec
de vrais modèles : voir « État réel de l'implémentation et des tests » dans la documentation.

## Évaluation

```bash
cd backend
python scripts/build_eval_draft.py --name mvp      # brouillon de questions (à valider humainement)
python scripts/run_evaluation.py --dataset mvp --repetitions 3 [--ragas]
```

Avancement et fusion des annotations : `python scripts/annotation_tools.py status|merge|validate --name mvp`.
Aucun résultat n'est fourni : ils dépendent de votre corpus et de vos modèles.

## Structure

```
backend/app/        agents, graph, indexes, ingestion, retrieval, pipeline (LangGraph), evaluation, api, tracing
backend/scripts/    ingestion, modèles, init BD, évaluation
backend/tests/      pytest (doubles de test)
frontend/           React + Vite + TypeScript (7 vues) + e2e/ (Puppeteer)
data/evaluation/    jeux de questions et résultats (générés)
docker-compose.yml  qdrant, neo4j, ollama, app
```


## Exécuter sur un GPU gratuit (sans Docker) : Kaggle / Colab
Si votre PC ne supporte pas Docker + Ollama, ouvrez `notebooks/run_on_gpu.ipynb` dans Kaggle (GPU T4, Internet activé) ou Colab (GPU T4),
remplacez `OWNER` par votre compte GitHub, et exécutez les cellules. Les modèles restent open source et auto-hébergés
(aucune API LLM tierce) ; Qdrant et le graphe sont en mémoire, donc le corpus est réindexé à chaque session.
