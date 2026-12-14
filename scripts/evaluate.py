"""P1/P4 · Evalúa la configuración actual (sin grid) sobre el set de preguntas."""
import argparse
import tempfile
from pathlib import Path

import yaml

import _path  # noqa: F401
from ragcar.config import load_config
from ragcar.experiments.runner import run_experiment

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/base.yaml")
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
cfg = load_config(a.config)
with tempfile.TemporaryDirectory() as d:
    exp = Path(d) / "single.yaml"
    exp.write_text(yaml.safe_dump({"name": "single", "grid": {"retrieval.top_k": [cfg["retrieval"]["top_k"]]}}))
    out = run_experiment(cfg, exp, limit=a.limit)
print(f"Resultados en {out}")
