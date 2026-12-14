"""OfflineRAGRetriever: recuperación 100 % offline en CPU, con contexto estable para Prefix Caching.

Ejemplo (Colab):
    from src.rag.retriever import OfflineRAGRetriever
    rag = OfflineRAGRetriever("rag_index", local_files_only=True)        # índice + modelo en CPU
    res = rag.retrieve("¿Qué fases tiene el PLEGEM?", top_k=6)
    res.context      # bloque de texto listo para meter en el prompt
    res.chunks       # metadatos de cada chunk (doc_id, section, páginas, score...)

    # Varias preguntas seguidas sobre el mismo protocolo -> fijar el documento base al inicio:
    res = rag.retrieve("¿Quién dirige la fase de emergencia?", pin_document_id="plegem")

El chat template NO se aplica aquí: cada LLM Qwen lo hará con tokenizer.apply_chat_template().
Orden recomendado del prompt para maximizar el Cache Hit Rate (de más estable a menos):
    [system prompt fijo] + [bloque fijado (pin)] + [chunks recuperados ordenados] + [pregunta]

Toda la computación es en CPU: no se importa CUDA ni se reserva VRAM, que queda libre para el
LLM y su KV Cache.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_INDEX_DIR = Path(__file__).resolve().parents[2] / "rag_index"
CHUNK_SEPARATOR = "\n\n"
CHUNK_HEADER = "[{doc_title} | {section} | págs. {page_start}-{page_end}]"


@dataclass
class RetrievalResult:
    query: str
    context: str                                   # bloque de contexto ensamblado (sin chat template)
    chunks: list[dict[str, Any]]                   # metadatos en el MISMO orden que en `context`
    pinned_chunks: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def uids(self) -> list[str]:
        return [c["uid"] for c in self.chunks]


class OfflineRAGRetriever:
    """Carga el índice FAISS y el modelo de embeddings en CPU y recupera contextos deterministas.

    Args:
        index_dir: carpeta con index.faiss, chunks_metadata.json y rag_config.json.
        embedding_model: nombre HF o ruta local; por defecto el que figura en rag_config.json.
        local_files_only: True = no tocar la red (modo 100 % offline; el modelo debe estar en
            caché o en una ruta local, p. ej. copiado en Google Drive).
        top_k: nº de chunks recuperados por defecto (5-6 -> ~1.500-3.000 tokens).
        sort_for_prefix_cache: ordena los chunks recuperados por (doc_id, chunk_id) en vez de por score.
        pin_document_id / pin_section: bloque base fijo que se coloca al inicio del contexto.
        pin_max_chunks: tamaño del bloque fijado (en chunks).
        lazy_model: no cargar el modelo de embeddings hasta la primera consulta.
        num_threads: hilos de CPU para torch/FAISS (None = por defecto).
    """

    def __init__(self, index_dir: str | os.PathLike = DEFAULT_INDEX_DIR, embedding_model: str | None = None,
                 local_files_only: bool = True, top_k: int = 5, sort_for_prefix_cache: bool = True,
                 pin_document_id: str | None = None, pin_section: str | None = None, pin_max_chunks: int = 2,
                 lazy_model: bool = False, num_threads: int | None = None, tokenizer: Any = None):
        import faiss

        self.index_dir = Path(index_dir)
        t0 = time.perf_counter()
        self.config = json.loads((self.index_dir / "rag_config.json").read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(self.index_dir / "index.faiss"))
        self.metadata: list[dict] = json.loads((self.index_dir / "chunks_metadata.json").read_text(encoding="utf-8"))
        if self.index.ntotal != len(self.metadata):
            raise ValueError(f"índice ({self.index.ntotal}) y metadatos ({len(self.metadata)}) no coinciden")
        self.index_load_seconds = time.perf_counter() - t0

        self._by_uid = {m["uid"]: i for i, m in enumerate(self.metadata)}
        self.doc_ids = sorted({m["doc_id"] for m in self.metadata})
        self.embedding_model_name = embedding_model or self.config["embedding_model"]
        self.local_files_only = local_files_only
        self.top_k = top_k
        self.sort_for_prefix_cache = sort_for_prefix_cache
        self.pin_document_id = pin_document_id
        self.pin_section = pin_section
        self.pin_max_chunks = pin_max_chunks
        self.query_prompt_name = self.config.get("query_prompt_name")
        self._tokenizer = tokenizer
        self._model = None
        self.model_load_seconds = None
        if num_threads:
            faiss.omp_set_num_threads(num_threads)
            import torch
            torch.set_num_threads(num_threads)
        if not lazy_model:
            self._load_model()

    # ------------------------------------------------------------------ modelo / tokenizador
    def _load_model(self):
        if self._model is None:
            if self.local_files_only:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            from sentence_transformers import SentenceTransformer

            t0 = time.perf_counter()
            self._model = SentenceTransformer(self.embedding_model_name, device="cpu",
                                              local_files_only=self.local_files_only).float()
            self.model_load_seconds = time.perf_counter() - t0
        return self._model

    @property
    def tokenizer(self):
        """Tokenizador para medir longitudes (el del embedder Qwen3 = vocabulario de los LLM Qwen3).
        Se puede pasar el del LLM en el constructor para contar exactamente con él."""
        if self._tokenizer is None:
            self._tokenizer = self._load_model().tokenizer
        return self._tokenizer

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    # ------------------------------------------------------------------ búsqueda
    def embed_query(self, query: str):
        import numpy as np

        model = self._load_model()
        kw = {"prompt_name": self.query_prompt_name} if self.query_prompt_name else {}
        v = model.encode([query], normalize_embeddings=True, convert_to_numpy=True, **kw)
        return np.ascontiguousarray(v, dtype="float32")

    def search(self, query: str, k: int, doc_filter: list[str] | None = None) -> list[tuple[int, float]]:
        """Top-k (fila, score) por similitud coseno. doc_filter limita a ciertos doc_id."""
        qv = self.embed_query(query)
        fetch = k if not doc_filter else min(self.index.ntotal, max(k * 8, 64))
        scores, ids = self.index.search(qv, fetch)
        hits = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        if doc_filter:
            hits = [h for h in hits if self.metadata[h[0]]["doc_id"] in doc_filter]
        # desempate determinista: score desc, luego (doc_id, chunk_id)
        hits.sort(key=lambda h: (-round(h[1], 6), self.metadata[h[0]]["doc_id"], self.metadata[h[0]]["chunk_id"]))
        return hits[:k]

    def pinned_rows(self, doc_id: str, section: str | None = None, max_chunks: int | None = None) -> list[int]:
        """Bloque base fijo de un documento: sus primeros chunks (o los de una sección concreta).
        No depende de la consulta, así que su texto es idéntico entre preguntas -> prefijo cacheable."""
        if doc_id not in self.doc_ids:
            raise KeyError(f"doc_id desconocido: {doc_id}. Disponibles: {self.doc_ids}")
        n = max_chunks if max_chunks is not None else self.pin_max_chunks
        rows = [i for i, m in enumerate(self.metadata) if m["doc_id"] == doc_id and
                (section is None or section.lower() in m["section"].lower() or
                 any(section.lower() in s.lower() for s in m.get("sections", [])))]
        rows.sort(key=lambda i: self.metadata[i]["chunk_id"])
        return rows[:n]

    def retrieve(self, query: str, top_k: int | None = None, sort_for_prefix_cache: bool | None = None,
                 pin_document_id: str | None = ..., pin_section: str | None = ...,
                 pin_max_chunks: int | None = None, doc_filter: list[str] | None = None) -> RetrievalResult:
        """Recupera top_k chunks y ensambla el contexto.

        sort_for_prefix_cache=True -> chunks recuperados ordenados por (doc_id, chunk_id).
        pin_document_id="plegem"  -> se antepone un bloque fijo de ese documento (no cuenta en top_k).
        """
        k = top_k or self.top_k
        sort_pc = self.sort_for_prefix_cache if sort_for_prefix_cache is None else sort_for_prefix_cache
        pin_doc = self.pin_document_id if pin_document_id is ... else pin_document_id
        pin_sec = self.pin_section if pin_section is ... else pin_section

        t0 = time.perf_counter()
        hits = self.search(query, k, doc_filter)
        t_search = time.perf_counter() - t0
        score_of = dict(hits)

        pinned = self.pinned_rows(pin_doc, pin_sec, pin_max_chunks) if pin_doc else []
        rows = [r for r, _ in hits if r not in set(pinned)]
        if sort_pc:
            rows.sort(key=lambda r: (self.metadata[r]["doc_id"], self.metadata[r]["chunk_id"]))

        ordered = pinned + rows
        chunks = []
        for pos, r in enumerate(ordered):
            m = {k_: v for k_, v in self.metadata[r].items() if k_ != "text"}
            m.update(text=self.metadata[r]["text"], row=r, rank_in_context=pos, pinned=r in pinned,
                     score=round(score_of[r], 4) if r in score_of else None)
            chunks.append(m)
        context = self.format_context(chunks)
        stats = {"search_ms": round(t_search * 1000, 1), "context_chars": len(context),
                 "n_chunks": len(chunks), "n_pinned": len(pinned), "sort_for_prefix_cache": sort_pc,
                 "pin_document_id": pin_doc}
        try:
            stats["context_tokens"] = self.count_tokens(context)
            stats["pinned_prefix_tokens"] = self.count_tokens(self.format_context(chunks[:len(pinned)])) \
                if pinned else 0
        except Exception:  # noqa: BLE001  (sin tokenizador: aproximación)
            stats["context_tokens_approx"] = len(context) // 4
        return RetrievalResult(query=query, context=context, chunks=chunks,
                               pinned_chunks=chunks[:len(pinned)], stats=stats)

    # ------------------------------------------------------------------ ensamblado
    @staticmethod
    def format_context(chunks: list[dict]) -> str:
        """Formato fijo y determinista (mismo chunk -> mismos bytes -> mismos tokens)."""
        parts = []
        for c in chunks:
            header = CHUNK_HEADER.format(doc_title=c["doc_title"], section=c["section"],
                                         page_start=c["page_start"], page_end=c["page_end"])
            parts.append(f"{header}\n{c['text'].strip()}")
        return CHUNK_SEPARATOR.join(parts)

    @staticmethod
    def build_messages(question: str, result: RetrievalResult, system_prompt: str) -> list[dict]:
        """Mensajes en formato chat (sin aplicar template). El contexto va en el turno de usuario
        ANTES de la pregunta para que el prefijo común (system + contexto) sea lo más largo posible."""
        return [{"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Contexto:\n{result.context}\n\nPregunta: {question}"}]

    # ------------------------------------------------------------------ utilidades de prefix caching
    def shared_prefix_tokens(self, a: str, b: str) -> int:
        """Nº de tokens iniciales idénticos entre dos textos (cota del reuso de KV Cache)."""
        ta = self.tokenizer(a, add_special_tokens=False)["input_ids"]
        tb = self.tokenizer(b, add_special_tokens=False)["input_ids"]
        n = 0
        for x, y in zip(ta, tb):
            if x != y:
                break
            n += 1
        return n

    def info(self) -> dict:
        return {"n_chunks": self.index.ntotal, "dim": self.index.d, "docs": self.doc_ids,
                "embedding_model": self.embedding_model_name, "device": "cpu",
                "index_load_seconds": round(self.index_load_seconds, 4),
                "model_load_seconds": round(self.model_load_seconds, 2) if self.model_load_seconds else None}
