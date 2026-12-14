"""P3 · Compresión de contexto antes de enviarlo al LLM.

- none: contexto completo.
- truncate: conserva el primer `target_ratio` de palabras de cada chunk (línea base trivial).
- llmlingua: LLMLingua-2 (modelo multilingüe), elimina tokens poco informativos.
TODO(P3): probar también un resumen previo con el propio LLM.
"""
from __future__ import annotations

_LLMLINGUA = None


def compress(chunks: list[str], method: str = "none", target_ratio: float = 0.5, question: str = "") -> list[str]:
    if method == "none":
        return chunks
    if method == "truncate":
        out = []
        for c in chunks:
            w = c.split()
            out.append(" ".join(w[: max(1, int(len(w) * target_ratio))]))
        return out
    if method == "llmlingua":
        global _LLMLINGUA
        if _LLMLINGUA is None:
            from llmlingua import PromptCompressor

            _LLMLINGUA = PromptCompressor(
                model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
                use_llmlingua2=True,
            )
        # Se comprime cada chunk por separado para mantener la cita de página.
        return [_LLMLINGUA.compress_prompt(c, rate=target_ratio)["compressed_prompt"] for c in chunks]
    raise ValueError(f"método de compresión desconocido: {method}")
