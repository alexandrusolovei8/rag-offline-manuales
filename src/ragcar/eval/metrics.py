"""P1 · Métricas baratas que no necesitan LLM juez.

- numeric_match: todas las cifras de referencia aparecen en la respuesta.
- keyword_match: todas las palabras clave aparecen.
- abstention_correct: en preguntas trampa, el sistema dice que no lo sabe; en las demás, no se abstiene.
- faithfulness_proxy: fracción de cifras de la respuesta que aparecen en el contexto recuperado
  (las cifras inventadas son la alucinación más peligrosa en un manual).
- retrieval_hit: alguna página fuente está entre los chunks recuperados (recall@k de páginas).
"""
from __future__ import annotations

import re

from ragcar.inference.llm import NOT_FOUND

_NUM = re.compile(r"\d{1,3}(?:\.\d{3})+(?!\d)|\d+(?:[.,]\d+)?")


def numbers(text: str) -> set[float]:
    """Extrae cifras en formato español: '4,2' -> 4.2 ; '15.000' -> 15000 ; '0.9' -> 0.9."""
    out = set()
    for m in _NUM.findall(text.replace("\u00a0", " ")):
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", m):
            m = m.replace(".", "")
        out.add(float(m.replace(",", ".")))
    return out


def is_abstention(answer: str) -> bool:
    a = answer.lower()
    return NOT_FOUND.lower().rstrip(".") in a or "no aparece" in a or "no se indica" in a


def numeric_match(answer: str, ref_nums: list[float]) -> bool | None:
    if not ref_nums:
        return None
    got = numbers(answer)
    return all(any(abs(g - r) < 1e-6 for g in got) for r in ref_nums)


def keyword_match(answer: str, keywords: list[str]) -> bool | None:
    if not keywords:
        return None
    a = answer.lower()
    return all(k.lower() in a for k in keywords)


def faithfulness_proxy(answer: str, contexts: list[str]) -> float | None:
    ans_nums = numbers(answer)
    if not ans_nums:
        return None
    ctx_nums = numbers(" ".join(contexts))
    return sum(n in ctx_nums for n in ans_nums) / len(ans_nums)


def retrieval_hit(source_pages: list[int], retrieved_pages: list[list[int]]) -> bool | None:
    if not source_pages:
        return None
    got = {p for pages in retrieved_pages for p in pages}
    return any(p in got for p in source_pages)


def score_item(item: dict, answer: str, contexts: list[str], retrieved_pages: list[list[int]]) -> dict:
    unans = bool(item.get("unanswerable"))
    abst = is_abstention(answer)
    nm = None if unans else numeric_match(answer, item.get("numeric", []))
    km = None if unans else keyword_match(answer, item.get("keywords", []))
    checks = [x for x in (nm, km) if x is not None]
    if unans:
        correct = abst
    elif checks:
        correct = all(checks) and not abst
    else:
        correct = None  # requiere juez (RAGAS / revisión manual)
    return {
        "correct": correct,
        "numeric_match": nm,
        "keyword_match": km,
        "abstention_correct": abst == unans,
        "faithfulness_proxy": faithfulness_proxy(answer, contexts),
        "retrieval_hit": retrieval_hit(item.get("source_pages", []), retrieved_pages),
    }
