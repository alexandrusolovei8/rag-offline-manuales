"""P2 · Construye y guarda el índice vectorial según la configuración."""
import argparse

import _path  # noqa: F401
from ragcar.config import load_config, resolve
from ragcar.pipeline import RAGPipeline

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/base.yaml")
a = ap.parse_args()
cfg = load_config(a.config)
pipe = RAGPipeline(cfg)
idx = pipe.build_index()
idx.save(resolve(cfg["retrieval"]["index_dir"]))
print(f"{len(idx.chunks)} chunks indexados en {cfg['retrieval']['index_dir']}")
