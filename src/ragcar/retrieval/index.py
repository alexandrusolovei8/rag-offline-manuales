"""P2 · Índice vectorial (producto interno sobre vectores normalizados = coseno)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ragcar.schema import Chunk, Retrieved


class VectorIndex:
    def __init__(self, backend: str = "numpy"):
        self.backend = backend
        self.chunks: list[Chunk] = []
        self._emb: np.ndarray | None = None
        self._faiss = None

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        self.chunks = list(chunks)
        self._emb = embeddings.astype(np.float32)
        if self.backend == "faiss":
            import faiss

            self._faiss = faiss.IndexFlatIP(self._emb.shape[1])
            self._faiss.add(self._emb)

    def search(self, query_emb: np.ndarray, k: int) -> list[Retrieved]:
        k = min(k, len(self.chunks))
        q = query_emb.reshape(1, -1).astype(np.float32)
        if self._faiss is not None:
            scores, idx = self._faiss.search(q, k)
            pairs = zip(idx[0], scores[0])
        else:
            sims = (self._emb @ q.T).ravel()
            top = np.argsort(-sims)[:k]
            pairs = ((i, sims[i]) for i in top)
        return [Retrieved(chunk=self.chunks[int(i)], score=float(s)) for i, s in pairs]

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "embeddings.npy", self._emb)
        with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.__dict__, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, directory: str | Path, backend: str = "numpy") -> "VectorIndex":
        d = Path(directory)
        with open(d / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(l)) for l in f if l.strip()]
        idx = cls(backend)
        idx.add(chunks, np.load(d / "embeddings.npy"))
        return idx
