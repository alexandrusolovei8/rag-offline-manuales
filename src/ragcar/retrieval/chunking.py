"""P2 · Chunking por ventanas de tokens aproximados, respetando el documento.

Los tokens se aproximan como palabras * 1.3 para no depender de un tokenizador.
TODO(P2): probar chunking por secciones/párrafos y medir con el tokenizador real del LLM.
"""
from __future__ import annotations

from ragcar.schema import Chunk, Page

TOKENS_PER_WORD = 1.3


def approx_tokens(text: str) -> int:
    return int(round(len(text.split()) * TOKENS_PER_WORD))


def chunk_pages(pages: list[Page], chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    words_per_chunk = max(1, int(chunk_size / TOKENS_PER_WORD))
    words_overlap = min(int(overlap / TOKENS_PER_WORD), words_per_chunk - 1)
    chunks: list[Chunk] = []

    by_doc: dict[str, list[Page]] = {}
    for p in pages:
        by_doc.setdefault(p.doc_id, []).append(p)

    for doc_id, doc_pages in by_doc.items():
        # Secuencia de (palabra, página) para saber de qué páginas sale cada chunk.
        seq = [(w, p.page) for p in sorted(doc_pages, key=lambda x: x.page) for w in p.text.split()]
        step = words_per_chunk - words_overlap
        for n, start in enumerate(range(0, max(len(seq), 1), step)):
            window = seq[start : start + words_per_chunk]
            if not window:
                break
            text = " ".join(w for w, _ in window)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::{n}",
                    doc_id=doc_id,
                    pages=sorted({pg for _, pg in window}),
                    text=text,
                    n_tokens=approx_tokens(text),
                )
            )
            if start + words_per_chunk >= len(seq):
                break
    return chunks
