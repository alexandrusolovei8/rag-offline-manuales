"""P4 · Pregunta suelta por línea de comandos: python scripts/ask.py "¿Cuántos litros de aceite...?" """
import argparse

import _path  # noqa: F401
from ragcar.config import load_config, resolve
from ragcar.pipeline import RAGPipeline
from ragcar.retrieval.index import VectorIndex

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--config", default="configs/base.yaml")
ap.add_argument("--show-context", action="store_true")
a = ap.parse_args()
cfg = load_config(a.config)
pipe = RAGPipeline(cfg)
idx_dir = resolve(cfg["retrieval"]["index_dir"])
if (idx_dir / "chunks.jsonl").exists():
    pipe.index = VectorIndex.load(idx_dir, cfg["retrieval"].get("index", "numpy"))
else:
    pipe.build_index()
res = pipe.answer(a.question)
print(f"\nRespuesta: {res.answer}\n")
g = res.generation
print(f"TTFT={g.ttft_s}s  total={g.total_s}s  prompt_tokens={g.prompt_tokens}  cached_tokens={g.cached_tokens}")
for r in res.contexts:
    print(f"  - {r.chunk.doc_id} p.{r.chunk.pages} score={r.score:.3f}")
    if a.show_context:
        print("    " + r.chunk.text[:400])
