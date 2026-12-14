# RAG offline sobre documentación oficial de emergencias (España)

Proyecto de Deep Learning Systems (4 personas, Google Colab con T4 de 16 GB). Sistema de inferencia
LLM 100 % offline con Qwen3 (1.7B, 4B y 8B), optimización de KV Cache y Prefix Caching, conectado
a un **RAG fijo y compartido**: todos cargamos exactamente el mismo índice FAISS.

El RAG corre entero en **CPU** (embeddings + FAISS), así la VRAM de la T4 queda libre para el LLM y su KV Cache.

## Corpus (8 PDFs oficiales, 188 páginas, ~104k tokens)

| doc_id | Documento | Fuente |
|---|---|---|
| `plegem` | Plan Estatal General de Emergencias de Protección Civil (PLEGEM) | [BOE-A-2020-16349](https://www.boe.es/buscar/pdf/2020/BOE-A-2020-16349-consolidado.pdf) |
| `plan_sismico` | Plan Estatal de Protección Civil ante el Riesgo Sísmico | [BOE-A-2010-5661](https://www.boe.es/buscar/pdf/2010/BOE-A-2010-5661-consolidado.pdf) |
| `plan_inundaciones` | Plan Estatal de Protección Civil ante el Riesgo de Inundaciones | [BOE-A-2011-14277](https://www.boe.es/buscar/pdf/2011/BOE-A-2011-14277-consolidado.pdf) |
| `guia_inundaciones` | Guía de información al ciudadano ante el Riesgo de Inundaciones | proteccioncivil.es (Cultura Preventiva) |
| `guia_sismico` | Guía de información al ciudadano ante el Riesgo Sísmico | proteccioncivil.es (Cultura Preventiva) |
| `guia_incendios_forestales` | Guía de información al ciudadano ante Incendios Forestales | proteccioncivil.es (Cultura Preventiva) |
| `guia_autoproteccion` | Guía de información al ciudadano sobre Autoprotección | proteccioncivil.es (Cultura Preventiva) |
| `folleto_emergencia_nuclear` | Información a la población sobre medidas en caso de emergencia nuclear | proteccioncivil.es |

Los PDFs no se suben al repo (se descargan con `download_docs.py` y se comprueban por sha256 en
`data/raw_pdfs/manifest.json`); sí van en el zip de Google Drive.

## Estructura

```
data/raw_pdfs/        PDFs originales + manifest.json (sha256, páginas, tokens)
data/processed/       pages_clean.jsonl (texto limpio por página) y chunks.jsonl
rag_index/            index.faiss · chunks_metadata.json · rag_config.json
src/rag/              download_docs.py · ingest.py · retriever.py · smoke_test.py
benchmarks/           eval_queries.json (4 escenarios × 5 preguntas encadenadas)
tests/                tests ligeros (sin modelo ni GPU)
```

## Uso en Colab

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/rag_emergencias        # carpeta descomprimida del zip (o clon del repo)
!pip install -q faiss-cpu pymupdf "sentence-transformers>=3.0" "transformers>=4.51"

# Una sola vez (con red): guardar el modelo de embeddings en Drive para trabajar offline después
from sentence_transformers import SentenceTransformer
SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cpu").save("models/Qwen3-Embedding-0.6B")

from src.rag.retriever import OfflineRAGRetriever
rag = OfflineRAGRetriever("rag_index", embedding_model="models/Qwen3-Embedding-0.6B",
                          local_files_only=True, top_k=5)     # índice en <1 s, todo en CPU
res = rag.retrieve("¿Quién dirige el PLEGEM en una emergencia de interés nacional?")
print(res.stats); print(res.context[:500])

# Prompt para Qwen (el chat template lo aplica cada LLM):
messages = rag.build_messages(pregunta, res, system_prompt)
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
```

### Prefix Caching

- `sort_for_prefix_cache=True` (por defecto): los chunks recuperados se ordenan por `(doc_id, chunk_id)`,
  no por score, con un formato fijo; la misma selección de chunks produce siempre los mismos tokens.
- `pin_document_id="plegem"` (y opcionalmente `pin_section=`, `pin_max_chunks=`): antepone un bloque
  fijo del protocolo, idéntico en todas las preguntas del escenario, justo después del system prompt.
  Orden del prompt: `system fijo → bloque fijado → chunks ordenados → pregunta`.
- `rag.shared_prefix_tokens(prompt_a, prompt_b)` mide el prefijo común (cota del reuso de KV Cache).
- `benchmarks/eval_queries.json` trae `pin_document_id` por escenario para medir TTFT, TPOT, VRAM y Cache Hit Rate.

## Regenerar todo (opcional, ya está hecho)

```bash
pip install -r requirements.txt
python -m src.rag.download_docs        # descarga + valida (PDF real, texto seleccionable) + resumen
python -m src.rag.ingest               # limpieza, chunking 450/64 tokens, embeddings en CPU, FAISS
python -m src.rag.smoke_test --eval    # 3 consultas, verificación de orden y hit@k
pytest -q
```

Parámetros: `--embedding-model BAAI/bge-m3` (u otra ruta local), `--chunk-tokens`, `--overlap-tokens`,
`--no-ocr`. Las infografías de "Recomendaciones" de las guías no tienen capa de texto: la ingesta las lee
con Tesseract (`apt-get install tesseract-ocr tesseract-ocr-spa`) y marca esos chunks con `has_ocr=true`.
Si se cambia el modelo de embeddings hay que reconstruir el índice; el modelo usado queda en `rag_config.json`.
