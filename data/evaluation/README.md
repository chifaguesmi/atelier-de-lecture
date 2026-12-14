# Jeu de données d'évaluation

Aucun jeu annoté n'est fourni : les annotations dépendent du corpus que VOUS avez ingéré.

1. `python scripts/build_eval_draft.py --name mvp` génère `mvp.json` (brouillon par LLM local, statut `draft`)
   et `mvp_pairs_to_annotate.csv`.
2. Relire chaque question (`annotation_status` -> `human_validated`), corriger `relevant_paper_ids` et `evidence`.
3. Deux annotateurs remplissent `annotator1` / `annotator2` (CONVERGENT, CONTRADICTORY, UNRELATED) dans le CSV
   indépendamment ; tranchez les désaccords dans `final`, puis recopiez les lignes dans `pairs` de `mvp.json`
   (champs : paper_a, paper_b, annotator1, annotator2, final, note).
4. `python scripts/run_evaluation.py --dataset mvp --repetitions 3 [--ragas]`.

Les 10 questions hors domaine sont fournies par le script. Version minimale acceptable : 20 questions.
Les résultats vont dans `data/evaluation/results/<run_id>/` (results.json, summary.csv, raw_runs.csv).
