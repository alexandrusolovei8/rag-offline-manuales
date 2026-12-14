"""P4 · Lanza una matriz de experimentos: python scripts/run_experiment.py --grid configs/experiments/chunk_topk.yaml"""
import argparse

import _path  # noqa: F401
from ragcar.config import load_config
from ragcar.experiments.runner import run_experiment

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/base.yaml")
ap.add_argument("--grid", required=True)
ap.add_argument("--kv-model", default="llama-3.1-8b", help="arquitectura para el KV cache teórico")
ap.add_argument("--limit", type=int, default=None, help="usar solo las N primeras preguntas")
a = ap.parse_args()
out = run_experiment(load_config(a.config), a.grid, kv_model=a.kv_model, limit=a.limit)
print(f"Resultados en {out}")
