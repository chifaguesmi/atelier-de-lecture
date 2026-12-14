# Rapport QA — Atelier de lecture
Date : 13 décembre 2026 · Rôle : ingénieur test/qualité · Projet : plateforme agentique de découverte scientifique (100 % locale)

## 1. Verdict en une phrase
Le code est solide et testé (45 tests backend, 9 tests frontend, 84 % de couverture) et la pile Docker complète tourne chez toi. Ce qui manque n'est plus du code : ce sont **la preuve de qualité des réponses (évaluation annotée), la vitesse (GPU), et un graphe de citations vide**.

Avancement estimé : **~80 %** (ingénierie ~95 %, validation scientifique ~35 %). Estimation de ma part, pas une mesure.

## 2. Ce que j'ai mesuré aujourd'hui (exécuté, pas supposé)
| Contrôle | Résultat |
|---|---|
| pytest backend | **45 / 45 réussis** |
| Couverture backend | **84 %** (2287 lignes, 359 non couvertes) |
| vitest frontend | **9 / 9 réussis** |
| TypeScript (`tsc --noEmit`) | **0 erreur** |
| Recherche de secrets dans le code | **aucun trouvé** |
| TODO / FIXME / NotImplemented | **aucun** |
| ruff (lint) | **116 remarques**, 99 corrigeables automatiquement : surtout style (58 `noqa` inutiles, 14 imports non triés, 12 imports inutilisés). Aucune n'est un bug. |
| Taille | ~3 780 lignes backend, 921 lignes de tests backend, 774 lignes frontend |

Non relancé aujourd'hui : le test E2E navigateur (21/21 lors de la phase précédente) ; il demande un navigateur, je ne peux donc pas le déclarer valide aujourd'hui.

## 3. Ce qui est fait
**Backend** : récupération hybride (dense + BM25 + RRF + reranker), GraphRAG, 4 configurations (vector_rag, hybrid_rag, graph_rag, agentic_graph_rag), vérificateur de citations (juge LLM + contrôle mécanique des citations), traçage, API FastAPI, ingestion arXiv + OpenAlex, module d'évaluation (métriques, runner, adaptateur RAGAS).
**Frontend** : 7 vues React + build de production.
**Outils** : `bootstrap.ps1/.sh`, `preflight.py`, `annotation_tools.py`, healthchecks compose, `START.bat`.
**Sur ta machine (d'après tes captures et logs)** : Qdrant, Neo4j, Ollama, app tous « healthy » ; preflight OK (Ollama, modèle, Qdrant 150 points, Neo4j, embeddings 768, corpus 150 articles) ; 2 réponses réelles obtenues (hybrid_rag 110,8 s, vector_rag 114,3 s).

## 4. Ce qui reste, par gravité

### Critique
1. **Aucune évaluation réelle.** `data/evaluation/` ne contient qu'un README : pas de jeu de questions annoté, donc **aucun chiffre** de précision, fidélité ou rappel. Sans cela, impossible de dire que les 4 configurations diffèrent réellement ni laquelle est meilleure. Minimum : 20 questions + 10 hors domaine + paires annotées.
2. **Vitesse.** 110–114 s sur CPU est inutilisable pour une démo. Le passage à Ollama natif sur ta RTX 3050 est préparé mais **je n'ai pas encore ton résultat** (`ollama ps`, nouveau temps). Statut : non vérifié.
3. **Configuration agentique jamais mesurée sur le vrai modèle.** Elle enchaîne plusieurs appels LLM (plan, récupération, graphe, contradictions, rédaction, vérification) : attends-toi à des minutes sur CPU. À tester après le GPU.

### Important
4. **Graphe de citations vide (0 arête CITES).** Les 150 articles les plus récents citent des articles absents du corpus. Le GraphRAG ne s'appuie donc que sur auteurs/catégories. Solution : `docker compose exec app python scripts/run_ingestion.py --max-results 1000`.
5. **`bootstrap.ps1` ne s'arrête pas sur erreur.** `$ErrorActionPreference = "Stop"` ne couvre pas les codes de sortie des programmes externes (docker) ; le script affiche « Termine » même après un échec (c'est ce que tu as vu). Défaut connu, non corrigé.
6. **Corrections non reprises dans les livrables officiels.** Le zip et les documents dans `outputs/` sont antérieurs aux correctifs (healthcheck Neo4j, HF_HUB_DISABLE_XET, OLLAMA_DOCKER_URL, validateur d'e-mail OpenAlex). Ton dossier Téléchargements est à jour sur ces points, mais **l'image de l'app doit être reconstruite** (`docker compose up -d --build`) pour que le correctif `config.py` s'applique.
7. **Ton `.env` n'est pas à jour** : OLLAMA_DOCKER_URL, LLM_MODEL, LLM_TIMEOUT_S, et `OPENALEX_MAILTO` (doit contenir ton e-mail, pas du texte de commentaire).
8. **Pertinence du corpus** : la question « c'est quoi LLM » a retourné une réponse sur le droit du travail saoudien. Corpus trop petit et trop récent ; le système doit aussi mieux dire « je n'ai pas de source pertinente » (seuil de refus à vérifier).

### Mineur
9. **Couverture inégale** : `graph/neo4j_store.py` **0 %**, `ingestion/openalex.py` 20 %, `evaluation/ragas_local.py` 45 %. Ces modules parlent à des services externes ; ils ne sont testés qu'en usage réel (Docker), pas par des tests automatiques. Ajouter des tests d'intégration (Neo4j de test) ou des mocks serait utile.
10. **Version client/serveur Qdrant** : client 1.20.0 vs serveur 1.12.4. Avertissement seulement, mais à aligner.
11. **Lint** : 116 remarques ; `ruff check backend --fix` en règle 99 d'un coup.
12. **Dépendance** : conflit pypdf signalé par pip dans l'environnement de test (camelot-py) ; sans effet sur le projet.
13. **Pas de CI** (exécution automatique des tests à chaque commit).

## 5. Ce que je ne peux pas affirmer
- La qualité réelle des réponses (aucune mesure).
- Que le GPU fonctionne chez toi (pas de retour).
- Que les 16 fonctionnalités marchent toutes de bout en bout sur la pile réelle : les tests unitaires/API passent, mais seules quelques requêtes réelles ont été observées.

## 6. Plan d'amélioration conseillé (ordre)
1. Terminer le GPU, mesurer les temps des 4 configurations (même question, 3 répétitions).
2. Reconstruire l'app, corriger `.env`.
3. Élargir le corpus à 1000 articles, vérifier que des arêtes CITES apparaissent.
4. Générer le brouillon d'évaluation (`build_eval_draft.py`), le relire et l'annoter, puis `run_evaluation.py --repetitions 3`.
5. Corriger `bootstrap.ps1` (arrêt sur erreur), `ruff --fix`, aligner Qdrant.
6. Régénérer le zip et la documentation avec toutes les corrections.
7. Ajouter une CI et des tests d'intégration pour Neo4j.

## 7. Ce que tu peux présenter au jury
Honnêtement : une architecture complète, testée (45 + 9 tests, 84 %), 100 % locale, reproductible avec une commande. Pas encore : des résultats comparatifs chiffrés. C'est l'étape 4 ci-dessus qui fera la valeur scientifique du projet.
