"""P4 · Pipeline RAG de extremo a extremo: recuperar -> (rerank) -> (comprimir) -> generar.

Orden del prompt pensado para el prefix caching: primero lo FIJO (system prompt), luego el
contexto y al final la pregunta. Si el contexto es el mismo en varias preguntas seguidas
(mismo manual / mismos chunks), el servidor puede reutilizar su KV cache.
"""
from __future__ import annotations

import time

from ragcar.config import resolve
from ragcar.data.ingest import load_dir, read_pages
from ragcar.inference.compression import compress
from ragcar.inference.llm import build_llm
from ragcar.retrieval.chunking import chunk_pages
from ragcar.retrieval.embeddings import build_embedder
from ragcar.retrieval.index import VectorIndex
from ragcar.retrieval.reranker import build_reranker
from ragcar.schema import RAGAnswer, Retrieved


def format_context(contexts: list[Retrieved], texts: list[str] | None = None) -> str:
    texts = texts or [r.chunk.text for r in contexts]
    blocks = []
    for r, t in zip(contexts, texts):
        pages = ", ".join(str(p) for p in r.chunk.pages)
        blocks.append(f"[{r.chunk.doc_id} | p. {pages}]\n{t}")
    return "\n\n".join(blocks)


def build_user_prompt(context: str, question: str) -> str:
    return f"CONTEXTO:\n{context}\n\nPREGUNTA: {question}"


class RAGPipeline:
    def __init__(self, cfg: dict, index: VectorIndex | None = None):
        self.cfg = cfg
        self.embedder = build_embedder(cfg)
        self.reranker = build_reranker(cfg)
        self.llm = build_llm(cfg)
        self.system = resolve(cfg["prompt"]["system_path"]).read_text(encoding="utf-8").strip()
        self.index = index

    # ---------- indexado ----------
    def load_pages(self):
        d = self.cfg["data"]
        processed = resolve(d["processed_path"])
        if processed.exists():
            return read_pages(processed)
        pages = load_dir(resolve(d["raw_dir"])) + load_dir(resolve(d["sample_dir"]))
        if not pages:
            raise FileNotFoundError("No hay manuales en data/raw ni data/sample")
        return pages

    def build_index(self, pages=None) -> VectorIndex:
        r = self.cfg["retrieval"]
        pages = pages if pages is not None else self.load_pages()
        chunks = chunk_pages(pages, r["chunk_size"], r["chunk_overlap"])
        emb = self.embedder.encode([c.text for c in chunks])
        self.index = VectorIndex(r.get("index", "numpy"))
        self.index.add(chunks, emb)
        return self.index

    # ---------- consulta ----------
    def retrieve(self, question: str) -> list[Retrieved]:
        r = self.cfg["retrieval"]
        q = self.embedder.encode([question], is_query=True)[0]
        n_cands = max(r["top_k"], r.get("rerank_candidates", r["top_k"])) if r.get("reranker", "none") != "none" else r["top_k"]
        cands = self.index.search(q, n_cands)
        return self.reranker.rerank(question, cands, r["top_k"])

    def answer(self, question: str) -> RAGAnswer:
        assert self.index is not None, "Llama antes a build_index() o carga un índice"
        t0 = time.perf_counter()
        contexts = self.retrieve(question)
        t1 = time.perf_counter()
        c = self.cfg.get("compression", {"method": "none"})
        texts = compress([x.chunk.text for x in contexts], c.get("method", "none"), c.get("target_ratio", 0.5), question)
        t2 = time.perf_counter()
        user = build_user_prompt(format_context(contexts, texts), question)
        gen = self.llm.generate(self.system, user)
        return RAGAnswer(
            question=question,
            answer=gen.text,
            contexts=contexts,
            generation=gen,
            prompt=user,
            timings={"retrieval_s": t1 - t0, "compression_s": t2 - t1, "end_to_end_s": time.perf_counter() - t0},
        )
