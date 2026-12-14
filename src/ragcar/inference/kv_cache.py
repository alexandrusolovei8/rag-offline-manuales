"""P3 · Tamaño teórico del KV cache y medición de memoria de GPU.

KV bytes = 2 (K y V) * n_capas * n_kv_heads * head_dim * bytes_por_elemento * n_tokens
Con GQA (Llama 3, Qwen 2.5, Mistral) n_kv_heads < n_heads, lo que reduce mucho el KV cache.
Comprobad los valores en el config.json de cada modelo en Hugging Face.
"""
from __future__ import annotations

MODEL_SPECS = {
    "llama-3.1-8b": {"layers": 32, "kv_heads": 8, "head_dim": 128},
    "llama-3.2-3b": {"layers": 28, "kv_heads": 8, "head_dim": 128},
    "qwen2.5-7b": {"layers": 28, "kv_heads": 4, "head_dim": 128},
    "qwen2.5-3b": {"layers": 36, "kv_heads": 2, "head_dim": 128},
    "mistral-7b": {"layers": 32, "kv_heads": 8, "head_dim": 128},
}

BYTES = {"f16": 2, "bf16": 2, "q8_0": 1, "fp8": 1, "q4_0": 0.5}


def kv_cache_bytes(n_tokens: int, model: str = "llama-3.1-8b", dtype: str = "f16") -> float:
    s = MODEL_SPECS[model]
    return 2 * s["layers"] * s["kv_heads"] * s["head_dim"] * BYTES[dtype] * n_tokens


def kv_cache_mb(n_tokens: int, model: str = "llama-3.1-8b", dtype: str = "f16") -> float:
    return kv_cache_bytes(n_tokens, model, dtype) / 2**20


def gpu_memory_used_mb(device: int = 0) -> float | None:
    """Memoria usada en la GPU (todo el proceso del servidor). None si no hay GPU NVIDIA o pynvml."""
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(device)
        return pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
    except Exception:
        return None
