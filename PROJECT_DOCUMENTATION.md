# Atelier de lecture — documentation du projet

Plateforme locale d'assistance à la découverte scientifique : recherche hybride, GraphRAG, agents vérifiés,
détection de contradictions, traçabilité et évaluation. Version de référence : cahier des charges v3.

## Table des matières

1. Vue d'ensemble
2. Énoncé du problème
3. Question de recherche
4. Contributions
5. Architecture
6. Pile technologique
7. Architecture des modèles locaux
8. Fonctions F1 à F16
9. Agents
10. Algorithmes de récupération
11. Schéma du graphe
12. Structures de données et bases
13. Points d'entrée de l'API
14. Fonctions du frontend
15. Installation des modèles
16. Configuration d'Ollama
17. Variables d'environnement
18. Docker
19. Installation
20. Commandes de démarrage exactes
21. Ingestion
22. Poser des questions
23. Choisir une configuration
24. Provenance
25. Détection de contradictions
26. Évaluation
27. Interpréter les métriques
28. Tests
29. Dépannage
30. Matériel requis
31. Limites
32. Améliorations futures
33. État réel de l'implémentation et des tests

---

## 1. Vue d'ensemble

L'application aide à explorer la littérature arXiv (catégories cs.CL, cs.AI, cs.IR, années 2019–2026).
L'utilisateur pose une question en français ou en anglais ; le système retrouve des articles, construit une réponse
**dont chaque affirmation est vérifiée contre une source**, signale les contradictions entre articles et garde
une trace JSON de chaque étape. Quatre configurations de pipeline, réellement différentes, permettent de
mesurer l'apport de chaque brique.

Contraintes : tout est local. Ollama est l'unique fournisseur de LLM ; embeddings et reranker sont des modèles
Hugging Face exécutés localement. Aucune clé d'API cloud n'est utilisée ni acceptée par la configuration.

## 2. Énoncé du problème

Les assistants de recherche à base de LLM produisent des réponses fluides mais parfois non étayées. En
littérature scientifique, les articles se complètent, se répètent ou se contredisent, et une recherche vectorielle
seule ignore les acronymes rares, les citations et les relations entre travaux. Il faut donc (a) retrouver mieux,
(b) exploiter la structure (auteurs, catégories, citations), (c) refuser de répondre sans preuve, (d) rendre la
provenance inspectable.

## 3. Question de recherche

Dans quelle mesure la recherche hybride, le contexte de graphe et une orchestration agentique avec vérification
par affirmation améliorent-ils la qualité de recherche et la fidélité aux sources, par rapport à une recherche
vectorielle simple, sur un corpus arXiv local et avec des modèles locaux ?

Aucune réponse chiffrée n'est donnée ici : elle dépend d'une exécution réelle de l'évaluation (§26, §33).

## 4. Contributions

- Quatre configurations comparables, implémentées comme quatre graphes LangGraph distincts.
- Vérification par affirmation : le juge doit citer une phrase de preuve, contrôlée mécaniquement dans la source ;
  en cas de doute, l'affirmation est rejetée. La similarité n'est jamais traitée comme de l'implication.
- Détection de contradictions prudente (cinq règles de rétrogradation vers `INSUFFICIENT_EVIDENCE`).
- Contexte de graphe réellement injecté dans le prompt du rédacteur et testé.
- Évaluation avec un juge indépendant du vérificateur du système, export CSV/JSON, accord inter-annotateurs.
- Traçabilité complète par requête (JSON) et interface d'observation.

## 5. Architecture

```mermaid
flowchart LR
  U[Utilisateur] --> FE[Frontend React]
  FE -->|HTTP JSON| API[FastAPI]
  API --> ORCH[Orchestrateur LangGraph]
  ORCH --> PL[Planner]
  ORCH --> RET[Retriever hybride]
  ORCH --> GA[Agent graphe]
  ORCH --> CD[Agent contradictions]
  ORCH --> WR[Writer]
  ORCH --> VE[Verifier]
  RET --> Q[(Qdrant)]
  RET --> B[(Index BM25)]
  RET --> RR[Reranker BGE]
  GA --> N[(Neo4j)]
  CD --> N
  PL & WR & VE & CD --> OL[Ollama]
  ORCH --> TR[(Traces JSON)]
  API --> C[(Corpus JSONL)]
```

Pipelines par configuration :

```mermaid
flowchart TD
  subgraph vector_rag
    v1[retrieve dense] --> v2[write]
  end
  subgraph hybrid_rag
    h1[retrieve dense+BM25+RRF+rerank] --> h2[write]
  end
  subgraph graph_rag
    g1[retrieve hybride] --> g2[graphe: voisins + contexte] --> g3[write]
  end
  subgraph agentic_graph_rag
    a1[plan] --> a2[retrieve hybride] --> a3[graphe] --> a4[contradictions] --> a5[write] --> a6[verify]
  end
```

Dans chaque graphe, une arête conditionnelle arrête le traitement si le Planner déclare la question hors domaine
ou trop vague (`stop_reason`) ; une non-réponse est alors renvoyée.

## 6. Pile technologique

| Couche | Technologie (versions épinglées dans `backend/requirements.txt`) |
|---|---|
| API | FastAPI 0.165.2, Uvicorn 0.56.0, Pydantic 2.14.4, pydantic-settings 2.16.4 |
| Orchestration | LangGraph 1.2.25 |
| LLM | Ollama (HTTP, via httpx 0.29.0) |
| Vecteurs | qdrant-client 1.20.0 (serveur Qdrant, ou mode mémoire pour les tests) |
| Lexical | rank-bm25 0.2.2 |
| Graphe | neo4j 6.4.1 (serveur Neo4j 5), NetworkX 3.7 (double en mémoire pour les tests) |
| Embeddings / reranker | sentence-transformers 6.3.0 (BGE) |
| Collecte | arxiv 4.1.0, OpenAlex (httpx) |
| Évaluation | numpy 2.5.5, ragas 0.4.4 + langchain-ollama 1.2.0 (optionnel) |
| Frontend | React 18, Vite, TypeScript, Cytoscape |
| Tests | pytest 9.2.0, pytest-asyncio 1.5.0, Puppeteer-core (E2E) |

## 7. Architecture des modèles locaux

| Rôle | Modèle par défaut | Variable |
|---|---|---|
| Planner | `qwen2.5:7b-instruct` | `LLM_MODEL_PLANNER` (sinon `LLM_MODEL`) |
| Writer | idem | `LLM_MODEL_WRITER` |
| Verifier (LLM-juge) | idem | `LLM_MODEL_VERIFIER` |
| Juge de contradictions | idem | `LLM_MODEL_JUDGE` |
| Juge d'évaluation indépendant | idem | `LLM_MODEL_EVALJUDGE` |
| Embeddings | `BAAI/bge-base-en-v1.5` (768 dim., lots, cache) | `EMBEDDING_MODEL` |
| Reranker | `BAAI/bge-reranker-v2-m3` | `RERANKER_MODEL` |
| Repli LLM | `llama3.1:8b-instruct-q4_K_M`, `mistral:7b-instruct` | `LLM_FALLBACK_MODELS` |

Le client Ollama résout le modèle : modèle demandé → modèles de repli locaux → erreur explicite
`ModelMissingError` avec la commande `ollama pull` à lancer. Aucun repli vers un service distant n'existe.
Pour une évaluation crédible, affectez à `LLM_MODEL_EVALJUDGE` un modèle différent de celui du Verifier.

## 8. Fonctions F1 à F16

| # | Fonction | Où | Notes |
|---|---|---|---|
| F1 | Collecte arXiv (cs.CL/cs.AI/cs.IR, 2019–2026) + citations OpenAlex | `ingestion/arxiv_client.py`, `openalex.py` | filtre par catégorie et année ; citations via filtre DOI par lots |
| F2 | Nettoyage | `ingestion/text_prep.py` | normalisation, texte = titre + résumé |
| F3 | Index vectoriel Qdrant | `indexes/vector_store.py` | ids déterministes (uuid5), upsert idempotent |
| F4 | Index BM25 | `indexes/bm25_index.py` | persistant (pickle local) |
| F5 | Graphe Neo4j | `graph/` | schéma §11, requêtes Cypher paramétrées |
| F6 | Fusion hybride RRF | `retrieval/hybrid.py` | k=60, 20 candidats par canal |
| F7 | Reranking | `retrieval/reranker.py` | top-5 par défaut (`TOP_K`) |
| F8 | Planner | `agents/planner.py` | sortie structurée, requête traduite en anglais |
| F9 | Agent graphe | `agents/graph_agent.py` | voisins ajoutés comme sources + contexte injecté au Writer |
| F10 | Writer | `agents/writer.py` | citations obligatoires, sentinelle `INSUFFICIENT_EVIDENCE` |
| F11 | Verifier | `agents/verifier.py` | par affirmation, voir §9 |
| F12 | Contradictions | `agents/contradiction.py` | CONVERGENT / CONTRADICTORY / UNRELATED / INSUFFICIENT_EVIDENCE |
| F13 | API FastAPI + LangGraph | `api/main.py`, `pipeline/orchestrator.py` | §13 |
| F14 | Frontend, 7 vues | `frontend/src` | §14 |
| F15 | Traces JSON | `tracing/tracer.py` | un fichier par requête + `index.jsonl` |
| F16 | Évaluation | `evaluation/`, `scripts/run_evaluation.py` | §26 |

## 9. Agents

**Planner.** Reçoit la question (FR ou EN). Sort un `Plan` validé par Pydantic (une relance en cas de JSON invalide) :
requête de recherche en anglais, drapeaux hors-domaine / trop vague. Le corpus étant en anglais, la requête est traduite.

**Agent graphe.** À partir des articles retrouvés, interroge le graphe (auteurs, catégories, citations, relations
`RELATED_TO`/`SUPPORTS`/`CONTRADICTS`/`CONVERGES_WITH`), ajoute jusqu'à `GRAPH_EXPANSION` voisins comme sources
supplémentaires et produit un texte de contexte (`render_graph_context`) injecté dans le prompt du Writer.
Si Neo4j est indisponible, le nœud dégrade (erreur tracée) et le pipeline continue sans graphe.

**Writer.** Répond en anglais, uniquement à partir des sources fournies, avec une citation `[paper_id]` par phrase.
S'il manque de preuves, il renvoie la sentinelle `INSUFFICIENT_EVIDENCE`.

**Verifier.** L'answer est découpée en affirmations. Pour chacune : (1) les identifiants cités doivent exister dans
les sources récupérées ; (2) le LLM-juge (rôle `verifier`) renvoie un verdict, un score et une **citation exacte**
de la source, vérifiée mécaniquement (`quote_in_source`) ; (3) en cas de doute ou de citation introuvable,
l'affirmation est rejetée. Si aucune affirmation n'est supportée, la réponse devient une non-réponse. Modes :
`llm` (défaut), `nli` (modèle local, optionnel), `similarity` (déconseillé, documenté comme proxy, jamais présenté comme implication).

**Agent de contradictions.** Candidats : paires liées dans le graphe ou de similarité cosinus ≥ `CONTRADICTION_MIN_SIMILARITY`
(au plus `CONTRADICTION_MAX_PAIRS`). Le juge (rôle `judge`) rend un des quatre labels. Rétrogradation vers
`INSUFFICIENT_EVIDENCE` si : citations de preuve absentes ou non retrouvées verbatim, confiance < `CONTRADICTION_MIN_CONFIDENCE`,
ou contextes différents (tâche, jeu de données, métrique). Les relations `CONTRADICTS` / `CONVERGES_WITH` et les
`ResearchClaim` sont écrites dans le graphe.

## 10. Algorithmes de récupération

- **Dense** : requête préfixée selon la convention BGE, embedding local, recherche cosinus Qdrant (20 candidats).
- **BM25** : tokenisation simple, 20 candidats ; utile pour les acronymes et noms de modèles.
- **RRF** : `score(d) = Σ 1/(60 + rang_canal(d))` sur les deux listes.
- **Reranking** : cross-encodeur BGE sur les ~20 meilleurs fusionnés ; `TOP_K` conservés.
- **Vector RAG** utilise uniquement le canal dense ; **Hybrid RAG** ajoute BM25 + RRF + reranking (la différence est visible dans la trace, événement `retrieve`/mode).
- **Graphe** : expansion à voisinage, relations autorisées par liste blanche (`REL_TYPES`).

## 11. Schéma du graphe

Nœuds : `Paper(paper_id, title, year, …)`, `Author(name)`, `Category(name)`, `ResearchClaim(claim_id, text)`.
Relations : `AUTHORED_BY`, `HAS_CATEGORY`, `CITES`, `RELATED_TO`, `SUPPORTS`, `CONTRADICTS`, `CONVERGES_WITH`
(et `HAS_CLAIM` de `Paper` vers `ResearchClaim`). Contraintes d'unicité créées par `init_db.py`
(`paper_id`, `Author.name`, `Category.name`, `ResearchClaim.claim_id`). Les types de relation ne sont jamais
interpolés depuis une entrée utilisateur : ils passent par une liste blanche.

```mermaid
graph LR
  P[Paper] -- AUTHORED_BY --> A[Author]
  P -- HAS_CATEGORY --> C[Category]
  P -- CITES --> P2[Paper]
  P -- RELATED_TO/SUPPORTS/CONTRADICTS/CONVERGES_WITH --> P2
  P -- HAS_CLAIM --> R[ResearchClaim]
```

## 12. Structures de données et bases

| Stockage | Contenu | Emplacement |
|---|---|---|
| Corpus | un `Paper` par ligne (JSONL), upsert idempotent | `data/corpus/papers.jsonl` |
| Qdrant | vecteurs 768-d + charge utile (id arXiv, titre, année, catégories) | collection `QDRANT_COLLECTION` |
| BM25 | index sérialisé | `data/corpus/bm25_index.pkl` |
| Neo4j | graphe §11 | serveur Neo4j |
| Traces | `<trace_id>.json` + `index.jsonl` | `data/traces/` |
| Évaluations | `results.json`, `summary.csv`, `raw_runs.csv` | `data/evaluation/results/<run_id>/` |

Le cahier initial mentionnait MongoDB ; il a été remplacé par des fichiers JSON locaux (moins de dépendances,
traces lisibles). Ce choix est volontaire.

## 13. Points d'entrée de l'API

| Méthode | Chemin | Rôle |
|---|---|---|
| GET | `/health` | état de l'API |
| GET | `/check/qdrant`, `/check/neo4j`, `/check/llm`, `/check/models` | contrôles de connexion et modèles installés |
| POST | `/ask` | `{question, config, top_k?, detect_contradictions?}` → réponse, sources, affirmations, contradictions, `trace_id` |
| GET | `/configs` | les quatre configurations et leurs briques |
| POST | `/ingest` | lance une ingestion (tâche de fond, 202) |
| GET | `/jobs`, `/jobs/{job_id}` | suivi des tâches |
| GET | `/papers`, `/papers/{paper_id}` | corpus (filtres), fiche d'article |
| GET | `/graph` | sous-graphe pour la visualisation |
| POST | `/contradictions` | analyse de contradictions sur des articles donnés |
| GET | `/traces`, `/traces/{trace_id}` | historique et détail d'une exécution |
| POST | `/evaluate` | lance une évaluation (tâche de fond, 202) |
| GET | `/evaluation/progress`, `/evaluation/results` | progression, résultats |

Documentation interactive : `/docs`. Les erreurs ont un format uniforme `{code, message}` et un code HTTP adapté
(503 si un service est indisponible, 422 si la requête est invalide).

## 14. Fonctions du frontend

Sept vues : **Recherche** (question, choix de configuration, réponse annotée : affirmations vérifiées avec notes en marge,
affirmations rejetées barrées, citations cliquables, graphe de provenance Cytoscape) ; **Graphe** (explorateur) ;
**Contradictions** (paires, label, preuves) ; **Corpus** (filtres, fiche d'article) ; **Exécutions** (traces, chronologie des nœuds) ;
**Évaluation** (lancement, graphiques comparatifs, tableau moyenne ± écart-type, export CSV/JSON) ; **Système** (état Qdrant, Neo4j, Ollama, modèles).
Textes en français. Quand une métrique n'est pas calculée, l'interface affiche « — » et non zéro.

## 15. Installation des modèles

```bash
cd backend
python scripts/setup_models.py                  # modèle Ollama principal + BGE (embeddings, reranker)
python scripts/setup_models.py --with-fallbacks # + modèles de repli
python scripts/setup_models.py --with-nli       # + modèle NLI optionnel
python scripts/setup_models.py --skip-ollama    # seulement Hugging Face
python scripts/setup_models.py --skip-hf        # seulement Ollama
```

Ou manuellement : `ollama pull qwen2.5:7b-instruct`. Les modèles BGE sont téléchargés depuis Hugging Face
au premier usage puis utilisés hors ligne depuis le cache (`~/.cache/huggingface`).

## 16. Configuration d'Ollama

Ollama écoute par défaut sur `http://localhost:11434` (`OLLAMA_BASE_URL`). Réglages utiles : `LLM_TIMEOUT_S`
(120 s), `LLM_MAX_RETRIES` (2), `LLM_NUM_CTX` (4096). Les sorties structurées utilisent le mode JSON d'Ollama
puis une validation Pydantic ; une seule relance est faite en cas d'échec. GPU NVIDIA sous Docker : décommenter
le bloc `deploy` du service `ollama` dans `docker-compose.yml`.

**Windows + GPU NVIDIA (recommandé, bien plus rapide)** : installer Ollama pour Windows, faire `ollama pull <modèle>`, puis dans `.env` :
`OLLAMA_DOCKER_URL=http://host.docker.internal:11434`, `LLM_MODEL=qwen2.5:7b-instruct` (ou `qwen2.5:3b` si `ollama ps` n'affiche pas « 100% GPU »), `LLM_TIMEOUT_S=300`, puis `docker compose up -d`. `OLLAMA_DOCKER_URL` vide = Ollama de Docker (CPU). Le conteneur Ollama est publié sur le port hôte **11435** (et non 11434) pour ne pas entrer en conflit avec Ollama Windows ; vérifiez `ollama ps` : « 100% GPU ». Les modèles doivent être téléchargés dans l'Ollama Windows (`ollama pull`), pas seulement dans celui de Docker.

## 17. Variables d'environnement

Voir `.env.example` (aucun secret n'est dans le code ; `.env` est ignoré par git).

| Groupe | Variables |
|---|---|
| LLM | `OLLAMA_BASE_URL`, `LLM_MODEL`, `LLM_FALLBACK_MODELS`, `LLM_MODEL_{PLANNER,WRITER,VERIFIER,JUDGE,EVALJUDGE}`, `LLM_TIMEOUT_S`, `LLM_MAX_RETRIES`, `LLM_NUM_CTX` |
| Modèles | `EMBEDDING_BACKEND` (`bge`\|`hash`), `EMBEDDING_MODEL`, `RERANKER_BACKEND` (`bge`\|`lexical`), `RERANKER_MODEL`, `DEVICE` (`cpu`\|`cuda`\|`mps`), `NLI_MODEL` |
| Bases | `QDRANT_URL`, `QDRANT_COLLECTION`, `GRAPH_BACKEND` (`neo4j`\|`memory`), `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` |
| Récupération | `DENSE_CANDIDATES`, `BM25_CANDIDATES`, `RRF_K`, `RERANK_CANDIDATES`, `TOP_K`, `GRAPH_EXPANSION` |
| Vérification | `VERIFICATION_MODE`, `SUPPORT_THRESHOLD`, `GROUNDING_THRESHOLD`, `CONTRADICTION_MIN_SIMILARITY`, `CONTRADICTION_MAX_PAIRS`, `CONTRADICTION_MIN_CONFIDENCE` |
| Collecte | `ARXIV_CATEGORIES`, `ARXIV_YEAR_MIN`, `ARXIV_YEAR_MAX`, `OPENALEX_MAILTO` |
| Pertinence | `MIN_RELEVANCE_SCORE` (-100 = désactivé ; calibrer avec `scripts/calibrate_relevance.py`, s'applique aux configurations avec reranker) |
| Divers | `CORS_ORIGINS`, `DATA_DIR`, `OLLAMA_DOCKER_URL` |

Les valeurs `hash` / `lexical` / `memory` / `:memory:` existent pour les tests sans modèles ; elles ne doivent pas
servir à une évaluation réelle.

## 18. Docker

`docker-compose.yml` définit quatre services : `qdrant`, `neo4j` (5-community), `ollama`, `app`
(image construite par le `Dockerfile` : build du frontend avec Node 22, puis image Python 3.12 qui sert l'API et `frontend/dist`).
Volumes persistants pour les trois bases/modèles et le cache Hugging Face ; `./data` est monté dans l'application.
Définissez `NEO4J_PASSWORD` dans `.env` avant le premier lancement. Le `Dockerfile` et `docker-compose.yml`
n'ont pas pu être construits ni lancés dans l'environnement de développement (voir §33).

## 19. Installation

**Une commande** : `./bootstrap.sh` (Linux/macOS) ou `.\bootstrap.ps1` (Windows PowerShell). Le script crée `.env` avec un mot de passe Neo4j
aléatoire, construit et lance les services, télécharge le modèle Ollama et BGE, initialise Qdrant/Neo4j, ingère les articles et lance le contrôle.
**Contrôle** : `python scripts/preflight.py [--strict]` vérifie Ollama, le modèle LLM, Qdrant, Neo4j, les embeddings et le corpus,
et affiche pour chaque échec la commande à lancer. Détail manuel ci-dessous.

Prérequis : Docker (voie recommandée) ; ou Python ≥ 3.12, Node ≥ 20, Ollama, Qdrant, Neo4j 5.

```bash
cp .env.example .env
```

Sans Docker : démarrer Qdrant (`docker run -p 6333:6333 qdrant/qdrant`), Neo4j
(`docker run -p 7687:7687 -p 7474:7474 -e NEO4J_AUTH=neo4j/<mot_de_passe> neo4j:5-community`) et Ollama, puis
installer les dépendances (`pip install -r backend/requirements.txt`, `npm ci` dans `frontend/`).

## 20. Commandes de démarrage exactes

Docker :

```bash
cp .env.example .env
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:7b-instruct
docker compose exec app python scripts/setup_models.py --skip-ollama
docker compose exec app python scripts/init_db.py
docker compose exec app python scripts/run_ingestion.py --max-results 150
# interface : http://localhost:8000
```

Sans Docker :

```bash
cd backend && python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/setup_models.py && python scripts/init_db.py
python scripts/run_ingestion.py --max-results 150
uvicorn app.api.main:get_app --factory --host 0.0.0.0 --port 8000
# autre terminal
cd frontend && npm ci
npm run build                                 # servi ensuite par l'API sur http://localhost:8000
# ou, en développement :
VITE_API_URL=http://localhost:8000 npm run dev  # http://localhost:5173
```

## 21. Ingestion

```bash
python scripts/run_ingestion.py --query "retrieval augmented generation" --max-results 150 \
       --categories cs.CL,cs.IR            # défaut : valeur de .env
python scripts/run_ingestion.py --no-openalex          # sans citations
python scripts/run_ingestion.py --reindex-only         # reconstruit Qdrant/BM25/graphe depuis le corpus local
```

Étapes : arXiv → filtre catégories/années → nettoyage → citations OpenAlex → corpus JSONL (upsert) → Qdrant → BM25 → Neo4j.
Relancer la même ingestion ne duplique rien. Depuis l'interface : vue Corpus ou `POST /ingest` (tâche de fond, suivie par `/jobs/{id}`).
Les limites de débit d'arXiv et d'OpenAlex s'appliquent ; renseignez `OPENALEX_MAILTO`.
Les citations n'existent que si OpenAlex connaît l'article et si l'article cité est dans le corpus.

## 22. Poser des questions

Interface : vue Recherche. API :

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"Comment la génération augmentée par récupération réduit-elle les hallucinations ?",
       "config":"agentic_graph_rag","top_k":5}'
```

La réponse contient `answer`, `draft_answer`, `verdicts` et `rejected_claims` (verdict, score, citation de preuve, identifiants cités),
`sources`, `candidates`, `graph`, `graph_context`, `contradictions`, `plan`, `non_answer` / `non_answer_reason`, `grounding_rate`,
`timings_ms`, `errors`, `trace_id`.
Une question hors domaine, trop vague ou sans preuve suffisante donne une non-réponse explicite, pas une réponse inventée.

## 23. Choisir une configuration

| Configuration | Briques | Usage |
|---|---|---|
| `vector_rag` | dense → Writer | référence de base |
| `hybrid_rag` | dense + BM25 + RRF + reranker → Writer | meilleur rappel sur acronymes/noms |
| `graph_rag` | hybride + voisins du graphe + contexte → Writer | questions relationnelles |
| `agentic_graph_rag` | Planner + hybride + graphe + contradictions + Writer + Verifier | usage par défaut, réponses vérifiées |

Seules les configurations avec Verifier (`agentic_graph_rag`) filtrent les affirmations non étayées ; les trois autres
renvoient la réponse brute du Writer, d'où un taux de fidélité mesurable plus faible en principe (à confirmer par l'évaluation).

## 24. Provenance

Chaque affirmation vérifiée est liée à : identifiants cités, passage de preuve, score du juge. La vue Recherche
affiche le graphe de provenance (réponse → affirmations → articles). Chaque exécution a un `trace_id` ;
la vue Exécutions montre la chronologie des nœuds (entrées, sorties, durées, erreurs).

## 25. Détection de contradictions

Déclenchée dans `agentic_graph_rag` (désactivable par `detect_contradictions=false`) ou à la demande via
`POST /contradictions`. Labels : `CONVERGENT`, `CONTRADICTORY`, `UNRELATED`, `INSUFFICIENT_EVIDENCE`.
Règles de prudence : preuve verbatim obligatoire dans les deux textes, confiance minimale, contextes comparables.
Une « contradiction » est une hypothèse à relire, pas un fait établi : le juge est un LLM local de petite taille.
Mesure : précision/rappel/F1 contre des annotations humaines et kappa de Cohen entre annotateurs (§26).

## 26. Évaluation

Jeu de questions : 60–80 questions (version minimale : 20) dans `data/evaluation/<nom>.json` ; aucun jeu annoté
n'est fourni. Procédure complète dans `data/evaluation/README.md` :

```bash
cd backend
python scripts/build_eval_draft.py --name mvp --min-corpus 30   # brouillon par LLM local + questions hors domaine + CSV de paires
# relire/corriger les questions ; annoter les paires dans le CSV (annotator1, annotator2, et final en cas de désaccord)
python scripts/annotation_tools.py status --name mvp                 # avancement
python scripts/annotation_tools.py validate --name mvp --ids q001,q002   # marque des questions relues (refuse celles sans article pertinent)
python scripts/annotation_tools.py merge --name mvp                  # CSV -> mvp.json, contrôle les désaccords, calcule kappa
python scripts/run_evaluation.py --dataset mvp --repetitions 3 [--limit N] [--configs vector_rag,hybrid_rag] [--ragas] [--no-independent-judge]
```

Mesures : P@K, R@K, MRR, nDCG@K ; fidélité et taux d'hallucination par un **juge indépendant** (rôle `evaljudge`, modèle distinct recommandé) ;
`grounding_rate_internal` (celui du Verifier : non indépendant, étiqueté comme tel) ; proxy de pertinence de réponse par similarité d'embeddings ;
précision/rappel de contexte ; RAGAS en option (branché sur Ollama local et BGE local) ; précision/rappel/F1 des contradictions et kappa de Cohen ;
taux de non-réponse (questions du domaine) ; rejet des questions hors domaine ; latence. Moyenne ± écart-type sur les répétitions.
Export : `data/evaluation/results/<run_id>/{results.json,summary.csv,raw_runs.csv}` (aussi depuis l'interface). Les erreurs de pipeline sont comptées séparément.

## 27. Interpréter les métriques

- **P@K / R@K / MRR / nDCG** : qualité de la recherche seule (nécessite des articles pertinents annotés). Un rappel élevé avec une précision faible est normal quand K est petit.
- **Fidélité / hallucination** : part des affirmations soutenues par les sources selon le juge indépendant. Un juge identique au Verifier biaise le résultat en faveur du système.
- **grounding_rate_internal** : indication de fonctionnement, pas une preuve.
- **Non-réponse** : trop élevée = système trop prudent ; trop basse sur des questions sans preuve = risque d'hallucination. À lire avec le rejet hors domaine.
- **Contradictions F1 / kappa** : κ < 0,6 entre annotateurs signale des consignes d'annotation ambiguës ; F1 est peu fiable avec peu de paires.
- **Écart-type** : avec 3 répétitions, il mesure surtout la variabilité du LLM ; ne concluez pas à une différence entre configurations si les écarts se chevauchent.
- Peu de questions (20) donnent des résultats indicatifs, pas des conclusions statistiques.

## 28. Tests

```bash
cd backend && pip install -r requirements-dev.txt && python -m pytest        # 58 tests
cd frontend && npm ci && npm test && npm run build                           # vitest (9 tests) + type-check + build
```

Tests E2E de l'interface (nécessite Chrome/Chromium et `puppeteer-core`) :

```bash
cd backend && python tests/serve_test_app.py          # API de test sur :8765, simulateur Ollama + corpus de 10 articles synthétiques
cd frontend && SHOTS=/tmp/shots node e2e/e2e.mjs       # 21 vérifications ; captures d'écran dans $SHOTS
```

Couverture des tests `pytest` : citations résolues, contexte de graphe injecté seulement dans les configurations graphe,
expansion de graphe, quatre configurations aux nœuds différents, acronymes (hybride), question française planifiée en anglais,
hors domaine, preuves insuffisantes, rejet d'affirmation non étayée / de citation non résolue / de citation de preuve inventée,
contradictions convergentes et contradictoires, non-déclaration quand le contexte diffère, Neo4j indisponible, modèle absent et repli,
Ollama injoignable, corpus vide, ingestion répétée idempotente, absence de SDK d'API LLM externe dans le code, API, évaluation et métriques.
**Tous utilisent des doubles de test** (voir §33). Ajoutés : adaptateurs Neo4j (faux driver : requêtes paramétrées, lots de 200, liste blanche des relations, erreurs) et OpenAlex (faux transport HTTP), seuil de pertinence, calibration. Lint : `ruff check backend` (config `ruff.toml`). CI : `.github/workflows/ci.yml` (ruff, pytest avec couverture ≥ 80 %, tsc, vitest, build).

## 29. Dépannage

| Symptôme | Cause probable | Action |
|---|---|---|
| `/check/llm` en erreur, 503 sur `/ask` | Ollama arrêté ou mauvaise `OLLAMA_BASE_URL` | `ollama serve` ; en Docker : `http://ollama:11434` |
| « modèle absent » avec commande `ollama pull` | modèle non téléchargé | exécuter la commande indiquée, ou `setup_models.py` |
| `/check/neo4j` en erreur | mauvais mot de passe ou Neo4j pas prêt (≈30 s au démarrage) | vérifier `NEO4J_PASSWORD` ; l'API continue sans graphe (erreur tracée) |
| `/check/qdrant` en erreur | Qdrant arrêté ou collection absente | `python scripts/init_db.py` |
| Réponses toujours vides / non-réponse | corpus vide ou index non construits | `run_ingestion.py` puis `--reindex-only` |
| Premier appel très lent | chargement des modèles BGE / du LLM | normal au premier appel |
| Mémoire insuffisante (OOM) | LLM trop gros pour la machine | modèle plus petit/quantifié ; `DEVICE=cpu` ; réduire `LLM_NUM_CTX` |
| Erreurs 429/réseau pendant l'ingestion | limites arXiv/OpenAlex | réduire `--max-results`, relancer (idempotent) |
| JSON invalide du LLM | modèle trop petit | modèle plus grand ; une relance automatique existe déjà |
| Interface sans données en `npm run dev` | API non joignable | `VITE_API_URL=http://localhost:8000`, et `CORS_ORIGINS` doit contenir `http://localhost:5173` |

## 30. Matériel requis

Indicatif, non mesuré dans cet environnement : 16 Go de RAM recommandés pour un LLM 7B quantifié + BGE + Qdrant + Neo4j ;
≈ 15–20 Go de disque pour les modèles et les index ; GPU facultatif mais très utile (le LLM 7B sur CPU est lent :
attendez-vous à des dizaines de secondes par réponse, et davantage pour l'agentique qui enchaîne plusieurs appels LLM
par affirmation). L'évaluation (4 configurations × questions × répétitions) peut durer plusieurs heures sur CPU.

## 31. Limites

- Seuls titre et résumé sont indexés (pas de texte intégral) : les preuves se limitent aux résumés.
- La qualité dépend des petits LLM locaux : le juge peut se tromper dans les deux sens (faux rejets, faux supports).
- Le Verifier réduit les affirmations non étayées mais ne les supprime pas ; il augmente le taux de non-réponse.
- Les contradictions sont des hypothèses sur des résumés, sans accès aux protocoles expérimentaux complets.
- Les citations OpenAlex sont incomplètes ; le graphe de citations est donc partiel.
- Les jeux d'évaluation brouillonnés par LLM exigent une validation humaine ; sans elle, les métriques de recherche ne sont pas fiables.
- Le Writer répond en anglais (corpus anglais) ; la requête est traduite mais la réponse n'est pas retraduite.
- Pas d'authentification : l'API est prévue pour un usage local.
- Les traces et le corpus sont des fichiers locaux, sans verrouillage multi-processus.

## 32. Améliorations futures

Texte intégral (PDF) avec découpage en passages ; modèle NLI dédié pour la vérification ; traduction de la réponse ;
authentification et quotas ; file de tâches externe pour l'ingestion ; index graphe de citations plus complet ;
suivi des runs d'évaluation sur plusieurs modèles ; interface d'annotation intégrée pour les jeux de questions.

## 33. État réel de l'implémentation et des tests

**Exécuté, avec succès (environnement de développement, Python 3.13, sans accès réseau externe) :**

- `python -m pytest` : 58 tests passés (couverture 89 % mesurée), avec un simulateur Ollama à règles, un Qdrant en mémoire, un double NetworkX du graphe, un faux driver Neo4j, un faux transport HTTP OpenAlex, des embeddings par hachage et un reranker lexical, sur 10 articles synthétiques. `ruff check backend` : aucune remarque.
- `npm run build` du frontend (type-check TypeScript + build Vite) : réussi ; `npm test` (vitest) : 9 tests passés.
- E2E Puppeteer sur Chrome contre l'API branchée sur ces doubles : 21 vérifications sur 21 (phase précédente ; non relancé lors de la dernière session).
- Défauts réels trouvés puis corrigés : citations après le point final perdues au découpage (test de non-régression) ; commentaire en fin de ligne `.env` lu comme valeur (validateur + test) ; healthcheck Neo4j utilisant la mauvaise variable ; `bootstrap` qui affichait « Terminé » après une erreur.

**Observé sur la machine de l'utilisatrice (Windows, Docker Desktop, RTX 3050 6 Go), d'après ses journaux et captures — non reproduit par l'auteur :**

- `docker compose up` : qdrant, neo4j, ollama, app « healthy » ; `preflight` OK (Ollama, modèle qwen2.5:7b-instruct, Qdrant 150 points, Neo4j, embeddings 768, corpus 150 articles).
- Ingestion réelle : 150 articles arXiv, 141 trouvés dans OpenAlex, **0 arête de citation** (les articles récents citent des articles hors corpus : élargir le corpus).
- Deux réponses réelles sur CPU : 110,8 s (hybrid_rag) et 114,3 s (vector_rag), donc trop lent sur CPU ; le passage à Ollama Windows + GPU est préparé, son gain n'est **pas encore mesuré**.

**NON exécuté ou NON vérifié :**

- Qualité réelle des réponses, du Verifier et du juge de contradictions avec de vrais LLM : **inconnue** (aucune évaluation).
- `bootstrap.ps1` corrigé (arrêt sur erreur) : relu, mais non exécuté (pas de PowerShell dans l'environnement de l'auteur).
- Configuration agentique : jamais mesurée sur un vrai modèle.
- Seuil `MIN_RELEVANCE_SCORE` : désactivé par défaut, car **aucune valeur calibrée** n'existe ; utiliser `scripts/calibrate_relevance.py` sur le vrai corpus.
- RAGAS en direct (câblage écrit, non exécuté contre Ollama).
- Mesures de mémoire / latence avec GPU.

**Résultats d'évaluation : aucun.** Les valeurs affichées lors des tests de l'interface proviennent des doubles de test sur 3 questions
synthétiques et n'ont aucune valeur scientifique. Les résultats réels sont **en attente** d'une exécution avec les vrais modèles
et un jeu de questions validé humainement.

**Choix de conception à connaître :** traces JSON au lieu de MongoDB ; ingestion et évaluation en tâches de fond (threads) ;
`Dockerfile` en Python 3.12 alors que les tests ont tourné en 3.13 ; versions épinglées dans `requirements.txt`
`qdrant-client` est épinglé à 1.12.2 pour correspondre au serveur `qdrant/qdrant:v1.12.4` (les tests passent avec cette version ; l'interaction avec le vrai serveur reste à confirmer au prochain `--build`).
