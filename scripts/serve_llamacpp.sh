#!/usr/bin/env bash
# P3 · Lanza llama.cpp (llama-server) con API compatible con OpenAI en :8080.
# Instalación: https://github.com/ggml-org/llama.cpp (binarios precompilados o compilar con CUDA/Metal).
# El prefix caching se controla por petición con `cache_prompt` (llm.prefix_caching en la config).
set -euo pipefail
MODEL=${MODEL:-models/qwen2.5-7b-instruct-q4_k_m.gguf}
CTX=${CTX:-16384}
NGL=${NGL:-99}          # capas en GPU (0 = solo CPU)
KV_TYPE=${KV_TYPE:-f16} # tipo del KV cache: f16 | q8_0 | q4_0 (experimento de cuantización del KV)

# --metrics expone /metrics (Prometheus) con tokens procesados y uso del KV cache.
# Con KV_TYPE cuantizado (q8_0/q4_0) la caché V requiere flash attention: añadid "-fa on" (o "-fa" en versiones antiguas).
llama-server -m "$MODEL" -c "$CTX" -ngl "$NGL" \
  --cache-type-k "$KV_TYPE" --cache-type-v "$KV_TYPE" \
  --host 127.0.0.1 --port 8080 --parallel 1 --metrics "$@"
