#!/usr/bin/env bash
# P3 · Lanza vLLM (solo GPU NVIDIA/AMD, Linux) con API compatible con OpenAI en :8080.
# Uso: PREFIX=on ./scripts/serve_vllm.sh   |   PREFIX=off ./scripts/serve_vllm.sh
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct-AWQ}
PREFIX=${PREFIX:-on}
FLAG=$([ "$PREFIX" = "on" ] && echo --enable-prefix-caching || echo --no-enable-prefix-caching)

vllm serve "$MODEL" --host 127.0.0.1 --port 8080 \
  --max-model-len 16384 --gpu-memory-utilization 0.85 \
  $FLAG --enable-prompt-tokens-details "$@"
