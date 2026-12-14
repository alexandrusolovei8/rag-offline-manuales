# RAG local 100 % offline sobre manuales de coche

Proyecto de Deep Learning (Lec 5, 10, 13 y 14). Construimos un sistema RAG que funciona **sin conexión**
(embeddings abiertos + FAISS + reranker opcional + LLM cuantizado en llama.cpp o vLLM) sobre manuales de
coche, y **medimos** cómo el tamaño de chunk, el top-k, la compresión de contexto y el prefix caching
afectan al **TTFT**, al **crecimiento del KV cache** y a la **fidelidad** de las respuestas.

Los manuales funcionan bien para esto porque las respuestas son cifras exactas (litros, Nm, bar, km):
una alucinación se detecta sin ambigüedad.

## Preguntas de investigación

| # | Pregunta | Experimento | Responsable |
|---|----------|-------------|-------------|
| 1 | ¿Cómo afectan `chunk_size` y `top_k` a la precisión y al TTFT? | `configs/experiments/chunk_topk.yaml` | P2 |
| 2 | ¿Compensa un reranker neuronal? | `chunk_topk.yaml` (`reranker: cross-encoder`) | P2 |
| 3 | ¿Cuánto reduce el TTFT el prefix caching con un system prompt largo y preguntas seguidas sobre el mismo manual? | `prefix_cache.yaml` | P3 |
| 4 | ¿Cómo crece el KV cache con la longitud del contexto (teórico vs. medido)? ¿Y si se cuantiza el KV cache? | `kv_cache.yaml` + `KV_TYPE` en `serve_llamacpp.sh` | P3 |
| 5 | ¿Cuánto contexto se puede comprimir (LLMLingua-2) sin perder fidelidad? | `compression.yaml` | P3 |
| 6 | ¿Reconoce el sistema que no sabe (preguntas trampa)? | todas, métrica `abstention_correct` | P1 |

## Arranque rápido (sin GPU, sin descargas)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/demo.py      # manual sintético + embeddings hashing + backend extractivo
pytest -q                   # 5 tests
python scripts/evaluate.py  # evalúa las 10 preguntas de ejemplo -> results/single/<fecha>/
```

El backend `extractive` y el embedder `hashing` **no son modelos**: solo sirven para comprobar que todo el
pipeline funciona antes de tener los modelos descargados.

## Configuración real (portátil o 1 GPU)

```bash
pip install -e ".[all]"

# 1. Modelo GGUF (una vez, con conexión). Ejemplo con Qwen2.5-7B-Instruct Q4_K_M (~4,7 GB):
hf download Qwen/Qwen2.5-7B-Instruct-GGUF --include "*q4_k_m*.gguf" --local-dir models/
#    Si se descarga en varias partes, llama-server acepta la primera y carga el resto.

# 2. Servidor de inferencia (elige uno)
MODEL=models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf ./scripts/serve_llamacpp.sh   # CPU/GPU/Mac
PREFIX=on ./scripts/serve_vllm.sh                                                        # solo GPU, Linux

# 3. En configs/base.yaml (o en una copia):
#    retrieval.embedder: sentence-transformers   retrieval.index: faiss
#    llm.backend: llamacpp | vllm
python scripts/ingest.py         # PDFs de data/raw -> data/processed/pages.jsonl
python scripts/build_index.py
python scripts/ask.py "¿Cuántos litros de aceite lleva el motor con cambio de filtro?" --show-context
python scripts/run_experiment.py --grid configs/experiments/chunk_topk.yaml
```

Tras la primera descarga (modelo GGUF, bge-m3, bge-reranker, LLMLingua-2) todo funciona sin red.
Para comprobarlo: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

## Estructura y reparto

```
configs/
  base.yaml                     configuración por defecto (todas las claves)
  prompts/system_es.txt         system prompt fijo (prefijo cacheable)
  experiments/*.yaml            matrices de experimentos (grid de claves con puntos)
data/
  raw/                          PDFs de los manuales (NO se suben: copyright)
  sample/                       manual SINTÉTICO de un coche ficticio, para pruebas
  eval/preguntas_ejemplo.jsonl  10 preguntas de ejemplo con el formato del set final
src/ragcar/
  schema.py                     estructuras compartidas (Page, Chunk, Generation...)
  data/          [P1]           ingesta de PDF/MD (TODO: tablas)
  eval/          [P1]           set de preguntas, métricas propias, RAGAS (TODO)
  retrieval/     [P2]           chunking, embeddings, índice FAISS/numpy, reranker
  inference/     [P3]           cliente llama.cpp/vLLM con TTFT, KV cache, compresión
  pipeline.py    [P4]           RAG de extremo a extremo
  experiments/   [P4]           runner de la matriz y gráficas (TODO)
scripts/                        CLI: ingest, build_index, ask, evaluate, run_experiment, servidores, Gradio
tests/                          tests sin GPU
docs/                           reparto, plan semanal, corpus y plantilla del informe
```

Ver [`docs/reparto.md`](docs/reparto.md) para las tareas de cada persona y [`docs/plan.md`](docs/plan.md) para el calendario.
Los puntos pendientes están marcados en el código como `TODO(P1)`, `TODO(P2)`, etc.: `grep -rn "TODO(P" src scripts`.

## Métricas

Cada fila de `results/<exp>/<fecha>/runs.jsonl` guarda pregunta, respuesta, contextos, tiempos y métricas;
`summary.csv` agrega por configuración.

- **Calidad (sin juez):** `correct` (cifras y palabras clave de referencia en la respuesta), `abstention_correct`
  (dice "No aparece en el manual" solo cuando corresponde), `faithfulness_proxy` (fracción de cifras de la
  respuesta que están en el contexto), `retrieval_hit` (la página fuente se recuperó).
- **Calidad (con juez):** RAGAS con el propio LLM local como juez (`src/ragcar/eval/ragas_eval.py`, P1).
- **Eficiencia:** `ttft_s` (medido en cliente con streaming), `prompt_tokens`, `cached_tokens` (llama.cpp:
  `timings.cache_n`; vLLM: `usage.prompt_tokens_details.cached_tokens`), `kv_cache_mb_theoretical` y `gpu_mem_mb`.

KV cache teórico: `2 · n_capas · n_kv_heads · head_dim · bytes · tokens`. Llama 3.1 8B en f16 ocupa
128 KiB por token; Qwen2.5-7B, 56 KiB por token gracias a GQA con 4 cabezas KV (`python scripts/kv_cache_estimate.py`).

## Reglas del repo

- No subir PDFs, modelos ni índices (`.gitignore` ya lo impide). Anotar las fuentes en `docs/corpus.md`.
- Cada persona trabaja en una rama (`p1-datos`, `p2-recuperacion`, `p3-inferencia`, `p4-integracion`) y abre PR a `main`.
- `pytest -q` debe pasar antes de fusionar. Si cambiáis `schema.py`, avisad al resto.
- Fijad la semilla y guardad la config de cada ejecución (el runner copia `experiment.yaml` en la carpeta de resultados).
