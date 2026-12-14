"""Estructuras de datos compartidas entre módulos. Cambiadlas solo de acuerdo entre todos."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Page:
    doc_id: str          # nombre del manual sin extensión
    page: int            # número de página (1-based)
    text: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    pages: list[int]
    text: str
    n_tokens: int


@dataclass
class Retrieved:
    chunk: Chunk
    score: float


@dataclass
class Generation:
    text: str
    ttft_s: float | None = None          # tiempo hasta el primer token
    total_s: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None     # tokens servidos desde la caché de prefijo
    extra: dict = field(default_factory=dict)


@dataclass
class RAGAnswer:
    question: str
    answer: str
    contexts: list[Retrieved]
    generation: Generation
    prompt: str
    timings: dict = field(default_factory=dict)
