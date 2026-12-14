"""Utilitaires partagés par les agents (découpage en phrases, citations, contrôle des citations)."""
from __future__ import annotations

import re

CITE_RE = re.compile(r"\[((?:arXiv:)?\d{4}\.\d{4,5}(?:v\d+)?|graph)(?:\s*[,;]\s*((?:arXiv:)?\d{4}\.\d{4,5}(?:v\d+)?|graph))*\]",
                     re.IGNORECASE)
ID_RE = re.compile(r"(?:arXiv:)?(\d{4}\.\d{4,5})(?:v\d+)?|\bgraph\b", re.IGNORECASE)
_ABBR = ["et al.", "e.g.", "i.e.", "Fig.", "vs.", "etc.", "No.", "approx.", "cf."]


def extract_citations(sentence: str) -> list[str]:
    ids: list[str] = []
    for m in re.finditer(r"\[([^\[\]]+)\]", sentence):
        for part in re.split(r"[,;]", m.group(1)):
            part = part.strip()
            mm = ID_RE.fullmatch(part)
            if mm:
                ids.append("graph" if part.lower() == "graph" else mm.group(1))
    return list(dict.fromkeys(ids))


def strip_citations(sentence: str) -> str:
    return re.sub(r"\s*\[[^\[\]]*(?:\d{4}\.\d{4,5}|graph)[^\[\]]*\]", "", sentence, flags=re.IGNORECASE).strip()


def split_claims(text: str) -> list[str]:
    """Découpe en phrases (protège « et al. », « e.g. », décimaux). Retire puces et titres markdown."""
    t = text.replace("\r", "")
    # « phrase. [id] » -> « phrase [id]. » : la citation placée après le point appartient à la phrase précédente
    t = re.sub(r"([.!?])[ \t]*((?:\[[^\[\]\n]+\][ \t]*)+)(?=\s|$)",
               lambda m: " " + m.group(2).strip() + m.group(1), t)
    for i, a in enumerate(_ABBR):
        t = t.replace(a, a.replace(".", f"§{i}§"))
    t = re.sub(r"(\d)\.(\d)", r"\1§D§\2", t)
    claims: list[str] = []
    for block in re.split(r"\n+", t):
        block = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", block).strip()
        block = re.sub(r"^#+\s*", "", block)
        if not block:
            continue
        for s in re.split(r"(?<=[.!?])(?:\s*(?:\[[^\]]*\])*)\s+(?=(?:[-*•]\s+)?[A-Z\"“(])", block):
            s = re.sub(r"^[-*•]\s+", "", s.strip())
            if len(s) > 3:
                claims.append(s)
    out = []
    for c in claims:
        c = c.replace("§D§", ".")
        for i, a in enumerate(_ABBR):
            c = c.replace(a.replace(".", f"§{i}§"), a)
        out.append(c)
    return out


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2]


def quote_in_source(quote: str, source: str, min_ratio: float = 0.85) -> bool:
    """La citation extraite par le LLM doit réellement figurer (quasi mot pour mot) dans la source."""
    qt = tokens(quote)
    if len(qt) < 3:
        return False
    st = set(tokens(source))
    return sum(t in st for t in qt) / len(qt) >= min_ratio
