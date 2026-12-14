"""Client Ollama : SEUL fournisseur LLM du projet (inférence 100 % locale).

- vérification de la connexion et de la disponibilité des modèles
- erreurs claires si un modèle manque (commande `ollama pull` indiquée)
- timeout + retries
- repli sur un autre modèle LOCAL installé (jamais un modèle cloud)
- sortie JSON validée par un schéma Pydantic
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings
from app.errors import LLMOutputError, LLMUnavailableError, ModelMissingError

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def _base_name(name: str) -> str:
    return name.split(":")[0]


class OllamaClient:
    def __init__(self, settings: Settings | None = None, transport: httpx.BaseTransport | None = None):
        self.s = settings or get_settings()
        self._http = httpx.Client(
            base_url=self.s.ollama_base_url.rstrip("/"),
            timeout=self.s.llm_timeout_s,
            transport=transport,
        )
        self._installed: list[str] | None = None
        self.calls: list[dict] = []  # journal d'appels (utile aux tests et traces)

    # ------------------------------------------------------------ santé
    def ping(self) -> dict:
        try:
            r = self._http.get("/api/version", timeout=5)
            r.raise_for_status()
            return {"ok": True, "version": r.json().get("version")}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"Ollama injoignable sur {self.s.ollama_base_url}: {exc}"}

    def list_models(self, refresh: bool = False) -> list[str]:
        if self._installed is None or refresh:
            try:
                r = self._http.get("/api/tags", timeout=10)
                r.raise_for_status()
            except Exception as exc:
                raise LLMUnavailableError(
                    f"Ollama injoignable sur {self.s.ollama_base_url}. Lancez `ollama serve`.",
                    details={"cause": str(exc)},
                ) from exc
            self._installed = [m["name"] for m in r.json().get("models", [])]
        return self._installed

    def models_status(self) -> dict:
        wanted = {self.s.llm_model, *self.s.fallback_models}
        for role in ("planner", "writer", "verifier", "judge", "evaljudge"):
            wanted.add(self.s.model_for(role))
        try:
            installed = self.list_models(refresh=True)
        except LLMUnavailableError as exc:
            return {"ok": False, "error": exc.message, "wanted": sorted(wanted), "installed": []}
        status = {m: self._matches(m, installed) is not None for m in sorted(wanted)}
        return {
            "ok": any(status.values()),
            "wanted": status,
            "installed": installed,
            "pull_commands": [f"ollama pull {m}" for m, ok in status.items() if not ok],
        }

    @staticmethod
    def _matches(name: str, installed: list[str]) -> str | None:
        if name in installed:
            return name
        if ":" not in name and f"{name}:latest" in installed:
            return f"{name}:latest"
        return None

    def resolve_model(self, role: str) -> str:
        """Modèle principal du rôle, sinon repli sur un autre modèle local installé."""
        installed = self.list_models()
        primary = self.s.model_for(role)
        found = self._matches(primary, installed)
        if found:
            return found
        for fb in self.s.fallback_models:
            found = self._matches(fb, installed)
            if found:
                log.warning("modèle %s absent, repli local sur %s", primary, found)
                return found
        raise ModelMissingError(
            f"Modèle Ollama '{primary}' introuvable (et aucun repli local installé). "
            f"Installez-le : ollama pull {primary}",
            details={"installed": installed, "wanted": primary},
        )

    # ------------------------------------------------------------ génération
    def chat(self, messages: list[dict], *, role: str = "writer", json_format: bool = False,
             temperature: float | None = None, max_tokens: int | None = None) -> str:
        model = self.resolve_model(role)
        body = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.s.llm_temperature if temperature is None else temperature,
                "num_ctx": self.s.llm_num_ctx,
                "seed": self.s.llm_seed,
            },
        }
        if max_tokens:
            body["options"]["num_predict"] = max_tokens
        if json_format:
            body["format"] = "json"
        last: Exception | None = None
        for attempt in range(self.s.llm_max_retries + 1):
            t0 = time.perf_counter()
            try:
                r = self._http.post("/api/chat", json=body)
                r.raise_for_status()
                content = r.json()["message"]["content"]
                self.calls.append({"role": role, "model": model,
                                   "ms": int((time.perf_counter() - t0) * 1000)})
                return content
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    raise ModelMissingError(f"Modèle '{model}' absent : ollama pull {model}") from exc
                last = exc
            except (httpx.TransportError, KeyError, ValueError) as exc:
                last = exc
            time.sleep(min(0.5 * (attempt + 1), 2.0))
        raise LLMUnavailableError(f"Échec de l'appel Ollama après {self.s.llm_max_retries + 1} essais",
                                  details={"cause": str(last)})

    def chat_json(self, messages: list[dict], schema: type[T], *, role: str = "writer",
                  temperature: float = 0.0) -> T:
        """Appelle le LLM en mode JSON et valide la sortie ; 1 nouvel essai si invalide."""
        err: Exception | None = None
        for _ in range(2):
            raw = self.chat(messages, role=role, json_format=True, temperature=temperature)
            try:
                return schema.model_validate(extract_json(raw))
            except (ValueError, ValidationError) as exc:
                err = exc
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": "Sortie invalide. Réponds UNIQUEMENT avec un JSON valide "
                                                "respectant le schéma demandé."},
                ]
        raise LLMOutputError("Le LLM n'a pas produit un JSON valide", details={"cause": str(err)})

    def close(self) -> None:
        self._http.close()


def extract_json(raw: str) -> dict:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            raise ValueError("aucun objet JSON") from None
        return json.loads(m.group(0))
