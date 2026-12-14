# Installation complète en une commande (Windows PowerShell + Docker Desktop). Usage : .\bootstrap.ps1 [-Ingest 150]
param([int]$Ingest = 150)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Exécute une commande native et STOPPE avec un message clair si elle échoue
# ($ErrorActionPreference ne couvre pas les codes de sortie des programmes externes).
function Invoke-Step([string]$Name, [scriptblock]$Cmd) {
  Write-Host ">> $Name" -ForegroundColor Cyan
  & $Cmd
  if ($LASTEXITCODE -ne 0) {
    Write-Host "ECHEC à l'étape : $Name (code $LASTEXITCODE). Corrigez puis relancez START.bat (reprise possible)." -ForegroundColor Red
    exit 1
  }
}

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw "Docker n'est pas installé : https://docs.docker.com/get-docker/" }
if (-not (Test-Path .env)) {
  Copy-Item .env.example .env
  $pw = -join ((48..57 + 65..90 + 97..122) | Get-Random -Count 14 | ForEach-Object { [char]$_ })
  (Get-Content .env) -replace '^NEO4J_PASSWORD=.*', "NEO4J_PASSWORD=$pw" | Set-Content .env
  Write-Host ".env créé (mot de passe Neo4j généré)."
}
$model = ((Select-String -Path .env -Pattern '^LLM_MODEL=').Line -split '=')[1].Split(' ')[0]
$ext = Select-String -Path .env -Pattern '^OLLAMA_DOCKER_URL=\S+' -Quiet   # Ollama Windows (GPU) ?

Invoke-Step "Démarrage des services Docker" { docker compose up -d --build }

if ($ext) {
  Write-Host ">> Ollama externe (Windows) utilisé : vérification du modèle $model" -ForegroundColor Cyan
  ollama show $model *> $null
  if ($LASTEXITCODE -ne 0) { Invoke-Step "Téléchargement du modèle $model" { ollama pull $model } }
} else {
  $ok = $false
  for ($i = 0; $i -lt 60; $i++) { docker compose exec -T ollama ollama list *> $null; if ($LASTEXITCODE -eq 0) { $ok = $true; break }; Start-Sleep 3 }
  if (-not $ok) { Write-Host "ECHEC : le service Ollama ne répond pas." -ForegroundColor Red; exit 1 }
  Invoke-Step "Téléchargement du modèle $model" { docker compose exec -T ollama ollama pull $model }
}

Invoke-Step "Téléchargement des modèles d'embeddings/reranker" { docker compose exec -T app python scripts/setup_models.py --skip-ollama }

$ready = $false
for ($i = 0; $i -lt 30; $i++) { docker compose exec -T app python scripts/init_db.py; if ($LASTEXITCODE -eq 0) { $ready = $true; break }; Start-Sleep 5 }
if (-not $ready) { Write-Host "ECHEC : Neo4j/Qdrant ne sont pas prêts (init_db)." -ForegroundColor Red; exit 1 }

Invoke-Step "Ingestion de $Ingest articles" { docker compose exec -T app python scripts/run_ingestion.py --max-results $Ingest }
Invoke-Step "Contrôle final (preflight)" { docker compose exec -T app python scripts/preflight.py --strict }
Write-Host "Terminé avec succès : http://localhost:8000" -ForegroundColor Green
