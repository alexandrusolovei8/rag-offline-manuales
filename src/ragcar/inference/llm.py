"""P3 · Clientes de LLM.

llama.cpp (`llama-server`) y vLLM exponen la misma API compatible con OpenAI
(`/v1/chat/completions`), así que un solo cliente con streaming sirve para ambos.
El TTFT se mide en el cliente: desde que se envía la petición hasta el primer token con contenido.

Prefix caching:
- llama.cpp: parámetro por petición `cache_prompt` (lo enviamos según `llm.prefix_caching`).
- vLLM: se activa/desactiva al lanzar el servidor (`--enable-prefix-caching` / `--no-enable-prefix-caching`),
  ver scripts/serve_vllm.sh. Para leer `cached_tokens` lanzad vLLM con `--enable-prompt-tokens-details`.
"""
from __future__ import annotations

import json
import re
import time

import requests

from ragcar.retrieval.chunking import approx_tokens
from ragcar.schema import Generation

NOT_FOUND = "No aparece en el manual."


class OpenAICompatibleLLM:
    def __init__(self, cfg: dict):
        c = cfg["llm"]
        self.backend = c["backend"]
        self.url = c["base_url"].rstrip("/") + "/v1/chat/completions"
        self.model = c["model"]
        self.max_tokens = c["max_tokens"]
        self.temperature = c["temperature"]
        self.prefix_caching = c.get("prefix_caching", True)
        self.timeout = c.get("timeout_s", 120)

    def generate(self, system: str, user: str) -> Generation:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.backend == "llamacpp":
            payload["cache_prompt"] = bool(self.prefix_caching)

        t0 = time.perf_counter()
        ttft, parts, usage, timings = None, [], {}, {}
        with requests.post(self.url, json=payload, stream=True, timeout=self.timeout) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                for ch in ev.get("choices", []):
                    delta = (ch.get("delta") or {}).get("content")
                    if delta:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        parts.append(delta)
                usage = ev.get("usage") or usage
                timings = ev.get("timings") or timings  # llama.cpp añade 'timings' al final
        total = time.perf_counter() - t0

        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens")
        if cached is None and "cache_n" in timings:
            cached = timings["cache_n"]
        return Generation(
            text="".join(parts).strip(),
            ttft_s=ttft,
            total_s=total,
            prompt_tokens=usage.get("prompt_tokens") or timings.get("prompt_n"),
            completion_tokens=usage.get("completion_tokens") or timings.get("predicted_n"),
            cached_tokens=cached,
            extra={"timings": timings},
        )


class ExtractiveLLM:
    """Backend de prueba SIN modelo: devuelve la frase del contexto que más palabras comparte con
    la pregunta. Sirve para probar el pipeline y como línea base 'tonta'. No es un LLM."""

    def __init__(self, cfg: dict | None = None, min_overlap: int = 2):
        self.min_overlap = min_overlap

    @staticmethod
    def _words(t: str) -> set[str]:
        return {w for w in re.findall(r"\w+", t.lower()) if len(w) > 3}

    def generate(self, system: str, user: str) -> Generation:
        t0 = time.perf_counter()
        question = user.rsplit("PREGUNTA:", 1)[-1]
        context = user.split("PREGUNTA:", 1)[0]
        qw = self._words(question)
        best, best_score = NOT_FOUND, 0
        for sent in re.split(r"(?<=[.;])\s+", context):
            score = len(qw & self._words(sent))
            if score > best_score:
                best, best_score = sent.strip(), score
        if best_score < self.min_overlap:
            best = NOT_FOUND
        dt = time.perf_counter() - t0
        return Generation(
            text=best,
            ttft_s=dt,
            total_s=dt,
            prompt_tokens=approx_tokens(system + user),
            completion_tokens=approx_tokens(best),
        )


def build_llm(cfg: dict):
    b = cfg["llm"]["backend"]
    if b == "extractive":
        return ExtractiveLLM(cfg)
    if b in ("llamacpp", "vllm"):
        return OpenAICompatibleLLM(cfg)
    raise ValueError(f"backend desconocido: {b}")
