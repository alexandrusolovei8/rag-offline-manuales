# Reparto de trabajo (4 personas)

La semana 1 se trabaja en conjunto para tener el pipeline real (bge-m3 + FAISS + llama.cpp) funcionando
con 1 manual. Después cada persona lleva su bloque y sus experimentos.

## P1 · Datos y evaluación (`src/ragcar/data`, `src/ragcar/eval`, `data/`)
- Elegir 3-5 manuales (propietario y, si es posible, taller) de modelos concretos y documentarlos en `docs/corpus.md`.
- Parseo de PDF con tablas: `TODO(P1)` en `data/ingest.py` (pdfplumber/camelot) y comparar con texto plano.
- Set de 40-50 preguntas en `data/eval/preguntas.jsonl`: dato exacto, procedimiento y al menos un 20 % de
  trampas (modelo equivocado, dato ausente). Cada una con página fuente.
- RAGAS con el LLM local como juez (`eval/ragas_eval.py`) y validación manual de 10 respuestas.
- Lecciones del informe: evaluación y alucinaciones.

## P2 · Recuperación (`src/ragcar/retrieval`)
- Embeddings bge-m3 vs multilingual-e5; índice FAISS.
- Chunking por ventanas (hecho) vs por secciones del manual (`TODO(P2)`).
- Reranker bge-reranker-v2-m3.
- Experimento `chunk_topk.yaml`: chunk 256/512/1024 × top-k 3/5/10 × reranker on/off.

## P3 · Inferencia (`src/ragcar/inference`, `scripts/serve_*.sh`)
- Montar llama.cpp (y vLLM si hay GPU NVIDIA en Linux); elegir modelo y cuantización (Q4_K_M vs Q8_0).
- Experimento `prefix_cache.yaml`: TTFT con caché on/off, preguntas agrupadas por manual vs aleatorias.
- Experimento `kv_cache.yaml`: KV cache teórico vs memoria GPU medida (`/metrics` de llama.cpp, pynvml) y KV cache cuantizado (`KV_TYPE=q8_0`).
- Experimento `compression.yaml`: LLMLingua-2 y truncado frente a contexto completo.
- Lecciones del informe: KV cache, prefix caching, cuantización.

## P4 · Integración y análisis (`pipeline.py`, `experiments/`, `scripts/`)
- Mantener el pipeline de extremo a extremo y el runner de experimentos.
- Gráficas (`experiments/plots.py`) e interfaz Gradio con fuentes y TTFT.
- Coordinar ramas/PR, lanzar la matriz completa y redactar el informe enlazando cada resultado con las lecciones 5, 10, 13 y 14.
