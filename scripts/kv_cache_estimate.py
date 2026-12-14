"""P3 · Tabla del KV cache teórico por longitud de contexto."""
import argparse

import _path  # noqa: F401
from ragcar.inference.kv_cache import MODEL_SPECS, kv_cache_mb

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="llama-3.1-8b", choices=list(MODEL_SPECS))
ap.add_argument("--dtype", default="f16")
a = ap.parse_args()
print(f"KV cache teórico para {a.model} ({a.dtype})")
print(f"{'tokens':>8} | {'MB':>9}")
for n in [512, 1024, 2048, 4096, 8192, 16384, 32768]:
    print(f"{n:>8} | {kv_cache_mb(n, a.model, a.dtype):>9.1f}")
