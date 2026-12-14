"""Demo sin GPU ni descargas: manual sintético + embeddings hashing + backend extractivo."""
import _path  # noqa: F401
from ragcar.config import load_config
from ragcar.pipeline import RAGPipeline

cfg = load_config("configs/base.yaml")
cfg["retrieval"].update(embedder="hashing", index="numpy", reranker="none", chunk_size=128, chunk_overlap=16, top_k=3)
cfg["llm"]["backend"] = "extractive"
pipe = RAGPipeline(cfg)
pipe.index = pipe.build_index(pipe.load_pages())
for q in [
    "¿Cuántos litros de aceite lleva el motor con cambio de filtro?",
    "¿A qué par se aprietan los tornillos de rueda?",
    "¿Cuál es la presión del turbo en bar?",
]:
    r = pipe.answer(q)
    print(f"P: {q}\nR: {r.answer}\n   fuentes: {[(c.chunk.doc_id, c.chunk.pages) for c in r.contexts]}\n")
