"""P1 · Set de evaluación en JSONL.

Campos por pregunta:
  id, manual, type (dato_exacto | procedimiento | trampa_modelo | trampa_ausente),
  question, answer (referencia), source_pages,
  numeric (opcional, cifras que deben aparecer), keywords (opcional),
  unanswerable (true si la respuesta correcta es "No aparece en el manual.").
Objetivo: 40-50 preguntas, con al menos un 20 % de trampas.
"""
from __future__ import annotations

import json
from pathlib import Path


def load_questions(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
