#!/usr/bin/env bash
# Installation complète en une commande (Docker). Usage : ./bootstrap.sh [--ingest N]
set -euo pipefail
cd "$(dirname "$0")"
N=150; [[ "${1:-}" == "--ingest" ]] && N="${2:-150}"
command -v docker >/dev/null || { echo "Docker n'est pas installé : https://docs.docker.com/get-docker/"; exit 1; }
[[ -f .env ]] || { cp .env.example .env; PW=$(head -c 12 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 14); sed -i.bak "s/^NEO4J_PASSWORD=.*/NEO4J_PASSWORD=${PW}/" .env && rm -f .env.bak; echo ".env créé (mot de passe Neo4j généré)."; }
MODEL=$(grep -E '^LLM_MODEL=' .env | cut -d= -f2 | cut -d' ' -f1)
docker compose up -d --build
echo "Attente d'Ollama..."; until docker compose exec -T ollama ollama list >/dev/null 2>&1; do sleep 3; done
docker compose exec -T ollama ollama pull "${MODEL:-qwen2.5:7b-instruct}"
docker compose exec -T app python scripts/setup_models.py --skip-ollama
echo "Attente de Neo4j/Qdrant..."; OK=0; for i in $(seq 1 30); do if docker compose exec -T app python scripts/init_db.py; then OK=1; break; fi; sleep 5; done
[[ $OK == 1 ]] || { echo "ECHEC : Neo4j/Qdrant pas prêts (init_db)."; exit 1; }
docker compose exec -T app python scripts/run_ingestion.py --max-results "$N"
docker compose exec -T app python scripts/preflight.py --strict || { echo "ECHEC du contrôle final (preflight)."; exit 1; }
echo "Terminé avec succès : http://localhost:8000"
