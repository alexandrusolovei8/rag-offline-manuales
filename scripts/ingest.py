"""P1 · Parsea los manuales de data/raw (PDF) y data/sample (MD) a data/processed/pages.jsonl."""
import argparse

import _path  # noqa: F401
from ragcar.config import load_config, resolve
from ragcar.data.ingest import load_dir, save_pages

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/base.yaml")
ap.add_argument("--no-sample", action="store_true", help="excluir el manual sintético de ejemplo")
a = ap.parse_args()
cfg = load_config(a.config)
pages = load_dir(resolve(cfg["data"]["raw_dir"]))
if not a.no_sample:
    pages += load_dir(resolve(cfg["data"]["sample_dir"]))
save_pages(pages, resolve(cfg["data"]["processed_path"]))
docs = sorted({p.doc_id for p in pages})
print(f"{len(pages)} páginas de {len(docs)} manuales -> {cfg['data']['processed_path']}: {docs}")
