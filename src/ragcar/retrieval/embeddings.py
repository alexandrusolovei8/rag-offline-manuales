"""P2 · Modelos de embeddings.

- HashingEmbedder: sin dependencias ni descargas; solo para tests y para comprobar el pipeline.
- STEmbedder: sentence-transformers (bge-m3, multilingual-e5...). Es el que se usa en los experimentos.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

_WORD = re.compile(r"\w+", re.UNICODE)


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _features(self, text: str):
        toks = [t.lower() for t in _WORD.findall(text)]
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        # n-gramas de caracteres para tolerar variaciones morfológicas (aceite/aceites)
        for t in toks:
            feats += [t[i : i + 4] for i in range(max(1, len(t) - 3))]
        return feats

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for f in self._features(t):
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-8)


class STEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-m3", device: str | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install -e '.[retrieval]'") from e
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if "e5" in self.model_name.lower():  # los modelos e5 necesitan prefijo
            texts = [("query: " if is_query else "passage: ") + t for t in texts]
        return np.asarray(
            self.model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False),
            dtype=np.float32,
        )


def build_embedder(cfg: dict):
    r = cfg["retrieval"]
    if r["embedder"] == "hashing":
        return HashingEmbedder()
    if r["embedder"] == "sentence-transformers":
        return STEmbedder(r["embedder_model"])
    raise ValueError(f"embedder desconocido: {r['embedder']}")
