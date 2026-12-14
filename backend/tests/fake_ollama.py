"""Double de test d'Ollama (httpx.MockTransport).

IMPORTANT : ce n'est PAS un modèle de langage. C'est un simulateur déterministe à règles simples, utilisé pour
vérifier le câblage et la logique de l'application hors ligne (le sandbox n'a pas accès aux modèles).
La qualité réelle des réponses dépend du modèle Ollama installé et n'est pas testée ici.
"""
from __future__ import annotations

import json
import re

import httpx

FR2EN = {"limites": "limitations", "classique": "classical", "vectoriel": "vector", "recherche": "retrieval",
         "génération": "generation", "augmentée": "augmented", "quelles": "what", "sont": "are", "les": "the",
         "du": "of", "rag": "RAG", "apprentissage": "learning", "modèles": "models", "langage": "language"}
CS_WORDS = {"retrieval", "language", "model", "models", "neural", "learning", "rag", "graph", "search", "llm",
            "embedding", "embeddings", "dense", "bm25", "generation", "transformer", "recherche", "vectoriel",
            "xyznet", "reranking", "citation", "hallucination", "agents", "nlp", "langage", "modèles"}


def _toks(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-zA-Zà-ÿ0-9]+", s.lower()) if len(w) > 3]


class FakeOllama:
    def __init__(self, installed: list[str] | None = None):
        self.installed = installed if installed is not None else ["qwen2.5:7b-instruct"]
        self.requests: list[dict] = []   # tout ce qui est envoyé (hôte inclus)
        self.prompts: list[tuple[str, str]] = []  # (system, user) des appels /api/chat
        self.overrides: list = []  # fonctions (system, user) -> dict | str | None
        self.french_first = False
        self.fail_chat = False
        self.extra_sentence = ""  # phrase "hallucinée" injectée par le rédacteur
        self.writer_always_insufficient = False

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    # ------------------------------------------------------------------
    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append({"host": request.url.host, "port": request.url.port, "path": request.url.path})
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.5.0-fake"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in self.installed]})
        if request.url.path == "/api/chat":
            if self.fail_chat:
                return httpx.Response(500, json={"error": "boom"})
            body = json.loads(request.content)
            if body["model"] not in self.installed:
                return httpx.Response(404, json={"error": "model not found"})
            system = next((m["content"] for m in body["messages"] if m["role"] == "system"), "")
            users = [m["content"] for m in body["messages"] if m["role"] == "user"]
            user = users[0] if system.startswith("You are the Planner") else users[-1]
            self.prompts.append((system, user))
            out = self.respond(system, user, body)
            content = out if isinstance(out, str) else json.dumps(out)
            return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})
        return httpx.Response(404)

    def respond(self, system: str, user: str, body: dict):
        for fn in self.overrides:
            r = fn(system, user)
            if r is not None:
                return r
        if system.startswith("You are the Planner"):
            return self.planner(user, body)
        if "scientific writing assistant" in system:
            return self.writer(user)
        if "strict fact-checker" in system:
            return self.judge(user)
        if system.startswith("You compare TWO"):
            return self.contra(user)
        if "independent evaluator" in system:
            return self.judge_indep(user)
        return {}

    # ------------------------------------------------------------------ rôles
    def planner(self, q: str, body: dict):
        words = re.findall(r"[a-zA-Zà-ÿ0-9]+", q.lower())
        french = any(w in FR2EN for w in words) and any(w in ("les", "quelles", "sont", "du") for w in words)
        in_domain = any(w in CS_WORDS for w in words)
        en = " ".join(FR2EN.get(w, w) for w in words)
        last_user = body["messages"][-1]["content"]
        corrected = "MUST be written in English" in last_user
        sq = q if (french and self.french_first and not corrected) else en
        multi = any(w in words for w in ("compare", "between", "limites", "limitations", "differences"))
        return {"language": "fr" if french else "en", "intent": "multi_hop" if multi else "lookup",
                "concepts": [w for w in en.split() if len(w) > 4][:5], "search_query": sq,
                "is_multi_hop": multi, "is_vague": len(words) < 2, "is_in_domain": in_domain,
                "clarification": "Précisez le sujet." if len(words) < 2 else None}

    def writer(self, user: str):
        if self.writer_always_insufficient:
            return "INSUFFICIENT_EVIDENCE"
        question = re.search(r"QUESTION: (.*)", user).group(1)
        srcs = re.findall(r"\[(\d{4}\.\d{5})\] (.*?)\n(?:Abstract: )(.*?)(?=\n\n\[|\n\nGRAPH|\n\nVERIFIED|\Z)", user, re.DOTALL)
        qt = set(_toks(question))
        scored = sorted(srcs, key=lambda s: -len(qt & set(_toks(s[1] + " " + s[2]))))
        if not srcs or not (qt & set(_toks(" ".join(s[1] + " " + s[2] for s in srcs)))):
            return "INSUFFICIENT_EVIDENCE"
        sents = []
        for pid, _title, ab in scored[:2]:
            first = re.split(r"(?<=\.)\s", ab.strip())[0]
            sents.append(f"{first} [{pid}]")
        if "GRAPH CONTEXT" in user:
            m = re.search(r"L'auteur (.+?) a écrit : \[(\d{4}\.\d{5})\].*?; \[(\d{4}\.\d{5})\]", user)
            if m:
                sents.append(f"The papers {m.group(2)} and {m.group(3)} share the author {m.group(1)} "
                             f"[graph, {m.group(2)}, {m.group(3)}].")
        if self.extra_sentence:
            sents.append(self.extra_sentence)
        return " ".join(sents)

    def judge(self, user: str):
        claim = re.search(r"CLAIM: (.*?)\n\nSOURCE:", user, re.DOTALL).group(1)
        source = user.split("SOURCE:\n", 1)[1]
        ct = set(_toks(claim))
        st = set(_toks(source))
        ratio = len(ct & st) / (len(ct) or 1)
        sents = re.split(r"(?<=[.!?])\s+", source)
        best = max(sents, key=lambda s: len(ct & set(_toks(s)))) if sents else ""
        ok = ratio >= 0.7
        return {"verdict": "entailed" if ok else "not_supported", "score": round(ratio, 2),
                "evidence_quote": best[:200] if ok else "", "explanation": f"token overlap {ratio:.2f}"}

    def contra(self, user: str):
        a = re.search(r"PAPER A \[(.*?)\] (.*?)\nAbstract: (.*?)\n\nPAPER B", user, re.DOTALL)
        b = re.search(r"PAPER B \[(.*?)\] (.*?)\nAbstract: (.*)", user, re.DOTALL)
        ta, tb = a.group(3).strip(), b.group(3).strip()
        first = lambda t: re.split(r"(?<=\.)\s", t)[0]
        pos = {"improves", "increases", "boosts"}
        neg = {"hurts", "reduces", "degrades", "worsens"}
        wa, wb = set(_toks(ta)), set(_toks(tb))
        common = (wa & wb) - pos - neg
        if len(common) < 2:
            return {"claim_a": first(ta), "claim_b": first(tb), "evidence_a": "", "evidence_b": "",
                    "classification": "UNRELATED", "explanation": "Different topics.", "confidence": 0.9}
        pa, na, pb, nb = bool(wa & pos), bool(wa & neg), bool(wb & pos), bool(wb & neg)
        label = "CONTRADICTORY" if (pa and nb) or (na and pb) else "CONVERGENT"
        return {"claim_a": first(ta), "claim_b": first(tb), "evidence_a": first(ta), "evidence_b": first(tb),
                "context_differences": [], "classification": label,
                "explanation": f"Both papers address the same question; judgement: {label}.", "confidence": 0.85}

    def judge_indep(self, user: str):
        claim = re.search(r"CLAIM: (.*?)\n\nCONTEXT:", user, re.DOTALL).group(1)
        ctx = user.split("CONTEXT:\n", 1)[1]
        ct, st = set(_toks(claim)), set(_toks(ctx))
        return {"supported": len(ct & st) / (len(ct) or 1) >= 0.7}
