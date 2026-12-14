"""P1 · Evaluación con RAGAS usando el LLM local como juez.

TODO(P1):
 1. Configurar el juez apuntando al servidor local (llama.cpp / vLLM son compatibles con OpenAI):
      from langchain_openai import ChatOpenAI
      judge = ChatOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local", model="...")
    y envolverlo con ragas.llms.LangchainLLMWrapper. Embeddings: el mismo bge-m3 vía HuggingFaceEmbeddings.
 2. Métricas: Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference, LLMContextRecall.
 3. Comprobar a mano 10 preguntas para validar que el juez local es fiable (y documentarlo en el informe).
La API de RAGAS cambia entre versiones: fijad la versión en pyproject.toml cuando funcione.
"""
from __future__ import annotations


def to_ragas_rows(results: list[dict]) -> list[dict]:
    """Convierte las filas de results/*.jsonl al formato de muestras de RAGAS."""
    return [
        {
            "user_input": r["question"],
            "response": r["answer"],
            "retrieved_contexts": r["contexts"],
            "reference": r["reference"],
        }
        for r in results
    ]


def run_ragas(results: list[dict], cfg: dict) -> dict:  # pragma: no cover
    raise NotImplementedError("P1: implementar con el LLM local como juez (ver docstring del módulo)")
