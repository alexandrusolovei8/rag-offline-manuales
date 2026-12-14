"""P2 · Reranker neuronal opcional (cross-encoder, p. ej. BAAI/bge-reranker-v2-m3)."""
from __future__ import annotations

from ragcar.schema import Retrieved


class NoReranker:
    def rerank(self, query: str, cands: list[Retrieved], top_k: int) -> list[Retrieved]:
        return cands[:top_k]


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, cands: list[Retrieved], top_k: int) -> list[Retrieved]:
        scores = self.model.predict([(query, c.chunk.text) for c in cands])
        ranked = sorted(zip(cands, scores), key=lambda x: -x[1])[:top_k]
        return [Retrieved(chunk=c.chunk, score=float(s)) for c, s in ranked]


def build_reranker(cfg: dict):
    r = cfg["retrieval"]
    if r.get("reranker", "none") == "none":
        return NoReranker()
    return CrossEncoderReranker(r["reranker_model"])
