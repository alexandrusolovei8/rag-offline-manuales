# Guía Homogénea de Pruebas entre Modelos (Qwen3 1.7B / 4B / 8B + Phi-4-mini) y Optimizaciones

> [!NOTE]
> Esta guía explica cómo se conecta el repositorio de GitHub (`rag-offline-manuales`) con los notebooks oficiales de Google Colab (`notebooks/*.ipynb`) y Google Drive (`rag_emergencias`), qué parámetros mantener **idénticos** en las pruebas base y cómo se organizan las **4 optimizaciones + el Stack Final Optimizado** sobre GPU Tesla T4 (16 GB).

---

## 1. Cómo se relaciona el repositorio de GitHub con el notebook de Google Colab

El proyecto separa de forma muy limpia **dos mundos**:
1. **El repositorio (`rag-offline-manuales`)** contiene el **RAG fijo y compartido** (corpus, limpieza, índice FAISS y `OfflineRAGRetriever`), que corre **100 % en CPU** y no consume VRAM.
2. **El notebook de Colab (`DeepLearning.ipynb`)** monta la carpeta del proyecto desde Google Drive (`/content/drive/MyDrive/rag_emergencias`), importa `OfflineRAGRetriever` desde `src/rag/retriever.py`, lee las preguntas de `benchmarks/eval_queries.json` y ejecuta el **LLM generativo en la GPU T4 (16 GB)**.

```mermaid
flowchart LR
    subgraph Repo ["Repositorio GitHub (sincronizado en Google Drive)"]
        PDF["data/raw_pdfs/ (8 PDFs + manifest.json)"] --> ING["src/rag/ingest.py"]
        ING --> IDX["rag_index/ (index.faiss + chunks_metadata.json + rag_config.json)"]
        IDX --> RET["src/rag/retriever.py (OfflineRAGRetriever en CPU)"]
        BM["benchmarks/eval_queries.json (6 escenarios, 30 preguntas)"]
    end

    subgraph Colab ["Notebook Google Colab (GPU T4 - 16 GB)"]
        NB["DeepLearning.ipynb"]
        LLM["LLM Generativo en GPU (Qwen3 1.7B / 4B / 8B GGUF)"]
        CSV["results/*.csv (Métricas unificadas)"]
    end

    RET -->|"res.context, res.chunks, res.stats"| NB
    BM -->|"preguntas, pin_document_id, keywords"| NB
    NB -->|"Prompt ChatML + Prefix Caching"| LLM
    LLM -->|"Respuesta + TTFT, TPOT, VRAM, Cache Hit"| CSV
```

### Mapa rápido: qué hace cada parte del repositorio y cómo afecta a Colab

| Archivo / Carpeta del repo | Qué hace | Si cambias esto, ¿cómo afecta a `DeepLearning.ipynb`? |
| :--- | :--- | :--- |
| **`rag_index/`** (`index.faiss`, `chunks_metadata.json`, `rag_config.json`) | Es el índice vectorial ya construido (279 chunks, `Qwen3-Embedding-0.6B`, dimensión 1024, `IndexFlatIP`). | **Impacto crítico.** Todos debemos usar exactamente el mismo `index_sha256` (`fd42f858...`). Si alguien reconstruye el índice o cambia el modelo de embeddings, los contextos recuperados cambian y las pruebas dejan de ser comparables. |
| **`src/rag/retriever.py`** | Implementa `OfflineRAGRetriever` (carga FAISS y embeddings en CPU, ordena chunks para Prefix Caching y fija bloques con `pin_document_id`). | **Impacto directo.** El notebook importa directamente `OfflineRAGRetriever` de este archivo. Cualquier cambio en `retrieve()`, `format_context()` o `build_messages()` altera los tokens del prompt, la latencia de búsqueda y el *Prefix Cache Hit Rate*. |
| **`benchmarks/eval_queries.json`** | Dataset de evaluación v1.1: **6 escenarios × 5 turnos = 30 preguntas** (S1–S5 cubren los 8 PDFs + S6 preguntas trampa fuera de corpus). | **Impacto directo en el bucle de evaluación.** El notebook debe leer este archivo para todas las pruebas. Al añadir `S6_out_of_scope` (`out_of_scope: true`), el runner debe evaluar abstención en S6 y no mezclarlo en `keyword_recall` ni `retrieval_hit@k`. |
| **`data/raw_pdfs/`** y **`src/rag/download_docs.py`** | Descarga y valida por `sha256` los 8 PDFs oficiales de Protección Civil/BOE. | **Sin impacto en Colab** durante inferencia normal (el notebook no lee los PDFs, solo lee `rag_index/`). Solo importa si se añaden manuales nuevos y se vuelve a ejecutar `ingest.py`. |
| **`data/processed/`** y **`src/rag/ingest.py`** | Limpia el texto, aplica OCR a infografías, trocea en chunks (450 tokens / 64 overlap) y genera `rag_index/`. | **Sin impacto en Colab** salvo que se re-ejecute `ingest.py` y se sobrescriba `rag_index/`. |
| **`notebooks/`** | Notebooks oficiales listos para Colab (Opción A: clonan GitHub en `/content/rag-offline-manuales` y enlazan `models/` + `results/` a Drive): `eval_benchmark_colab.ipynb` (base), `opt1`–`opt4` y `stack_final_optimizado_colab.ipynb`. | **Cero desincronización:** todos ejecutan siempre la última versión de `src/`, `rag_index/` y `benchmarks/eval_queries.json` desde GitHub, compartiendo los `.gguf` y `.csv` vía Drive. |
| **`src/rag/smoke_test.py`** | Script rápido para verificar el retriever y calcular `hit@k` en terminal (`python -m src.rag.smoke_test --eval`). | ✅ **Actualizado (`c906807`):** ya filtra `out_of_scope: true` para no penalizar S6. |
| **`tests/test_rag.py`** y **`.github/workflows/tests.yml`** | Tests automáticos ejecutados por GitHub Actions (`pytest -q`) en cada `push`/`PR`. | ✅ **Actualizado (`c906807`):** `test_eval_queries_schema()` ya valida los 6 escenarios (`pytest` en verde). |
| **`requirements.txt`** | Lista las dependencias del RAG en CPU (`pymupdf`, `faiss-cpu`, `sentence-transformers`, `transformers>=4.51`). | Define las versiones mínimas que instala Colab en la primera celda. No instalar `faiss-gpu` ni reinstalar `torch` en Colab. |

> [!IMPORTANT]
> **Sincronización GitHub + Google Drive (Opción A, adoptada en `notebooks/*.ipynb`):** los notebooks clonan/actualizan el repo de GitHub en `/content/rag-offline-manuales` y enlazan por *symlink* solo `models/` y `results/` hacia `/content/drive/MyDrive/rag_emergencias` (carpeta compartida con permisos de Editor para todo el equipo). Así nunca se desincroniza `eval_queries.json` ni `retriever.py`.

---

## 2. Aclaración fundamental antes de tocar modelos

Hay dos redes neuronales distintas trabajando a la vez en el sistema:

1. **Modelo de Embeddings (Retriever, en CPU):** `Qwen/Qwen3-Embedding-0.6B`.
   - **NO se cambia** entre pruebas de modelos.
   - **NO usar `Qwen3-Embedding-4B` como LLM:** es solo un modelo de embeddings (vectores de 2560 dimensiones), no genera texto y obligaría a regenerar `rag_index/` entero además de consumir ~8 GB de VRAM.
2. **Modelo LLM Generativo (en GPU T4):** **`Qwen3-1.7B`**, **`Qwen3-4B`** y **`Qwen3-8B`** (en formato GGUF cuantizado con `llama.cpp`).
   - **Este es el único modelo que cambiamos** para comparar pesos/tamaños y medir latencia, VRAM, caché y calidad.

---

## 3. Reglas de homogeneidad: qué dejar FIJO y qué MODIFICAR (1.7B / 4B / 8B)

Para que las gráficas y tablas comparativas del informe final sean válidas científicamente, todas las personas del equipo deben seguir exactamente esta separación:

### A. Parámetros CONSTANTES (iguales en 1.7B, 4B y 8B)

| Parámetro | Valor fijo obligatorio | Por qué debe ser idéntico |
| :--- | :--- | :--- |
| **Índice vectorial** | `rag_index/` (`index_sha256: fd42f858...`) | Garantiza que todos los modelos reciben exactamente los mismos chunks. |
| **Embedder** | `models/Qwen3-Embedding-0.6B` en **CPU** | Deja la GPU T4 libre para el LLM y mantiene constante `retrieval_ms`. |
| **`top_k` y `pin_max_chunks`** | `top_k=5`, `pin_max_chunks=2` | Mismo presupuesto de tokens de contexto (~2.000–2.800 tokens). |
| **Benchmark** | `benchmarks/eval_queries.json` (v1.1, 30 preguntas) | Mismo orden de escenarios y turnos. |
| **Modo de razonamiento Qwen3** | **Desactivado** (`/no_think` en el system prompt) | Qwen3 activa `<think>...</think>` por defecto; si un modelo "piensa" y otro no, `TPOT`, `completion_tokens` y `total_ms` quedan invalidados. |
| **Decodificación** | `temperature=0.0`, `seed=42`, `max_tokens=256` | Respuestas deterministas y comparables en longitud máxima. |
| **Ventana de contexto (`n_ctx`)** | `8192` | Mismo tamaño reservado de KV Cache en todos los modelos. |
| **Capas en GPU (`n_gpu_layers`)** | `-1` (todas en GPU T4) | Evita mezclar inferencia híbrida CPU/GPU entre un modelo y otro. |
| **KV Cache (experimento base)** | `type_k=1, type_v=1` (`f16`) | Mantiene la misma precisión del KV Cache al comparar 1.7B vs. 4B vs. 8B. *(Si hacéis un experimento extra de cuantización de KV Cache `f16` vs `q8_0` vs `q4_0`, dejad el modelo fijo en `Qwen3-4B`.)* |
| **Warm-up previo** | 1 `rag.retrieve(...)` + 1 generación corta antes del bucle | En tu primera celda de Colab se vio `search_ms = 1011.3 ms` en frío; el warm-up evita contaminar `S1_Q1`. |
| **Limpieza entre modelos** | `del llm; gc.collect(); torch.cuda.empty_cache()` (o reiniciar entorno Colab) | Evita que la memoria residual de un modelo infle el `peak_vram_mb` del siguiente. |

### B. Lo ÚNICO que se modifica al cambiar de modelo (1.7B / 4B / 8B)

Solo debes cambiar el bloque de configuración del modelo GGUF al principio del notebook y volver a lanzar el mismo runner:

| Configuración | `model_tag` (para el nombre del CSV) | Repositorio Hugging Face (`repo_id`) | Archivo (`filename`) | VRAM aprox. en T4 |
| :--- | :--- | :--- | :--- | :--- |
| **Pequeño (1.7B)** | `Qwen3-1.7B-Q4_K_M` | `unsloth/Qwen3-1.7B-GGUF` | `Qwen3-1.7B-Q4_K_M.gguf` | ~2,46 GB (total T4) |
| **Mediano (4B · base)** | `Qwen3-4B-Q4_K_M` | `Qwen/Qwen3-4B-GGUF` | `Qwen3-4B-Q4_K_M.gguf` | ~4,31 GB (total T4) |
| **Mediano (4B · alta precisión)** | `Qwen3-4B-Q8_0` | `Qwen/Qwen3-4B-GGUF` | `Qwen3-4B-Q8_0.gguf` | ~6,01 GB (total T4) |
| **Grande (8B)** | `Qwen3-8B-Q4_K_M` | `Qwen/Qwen3-8B-GGUF` | `Qwen3-8B-Q4_K_M.gguf` | ~6,40 GB (total T4) |
| **Alternativo (3.8B · Microsoft)** | `Phi-4-mini-instruct-Q4_K_M` | `unsloth/Phi-4-mini-instruct-GGUF` | `Phi-4-mini-instruct-Q4_K_M.gguf` | ~4,02 GB (total T4) |

> [!NOTE]
> **Chat template de `Phi-4-mini-instruct`:** usa `<|system|>...<|end|><|user|>...<|end|><|assistant|>` con `stop=["<|end|>", "<|endoftext|>"]` y **sin `/no_think`** (solo aplica a Qwen3). Todos los notebooks en `notebooks/*.ipynb` lo gestionan automáticamente mediante `format_prompt()` según el `MODEL_PRESET`.

> [!TIP]
> **¿Cabe `Qwen3-8B-Q4_K_M` en la T4 de 16 GB?** Sí, holgadamente (~5,3 GB de pesos + ~1,2 GB de KV Cache en `f16` con `n_ctx=8192` ≈ 6,5–7,5 GB en total), precisamente porque `src/rag/retriever.py` corre el modelo de embeddings **en CPU** y no ocupa VRAM.

---

## 4. Cómo comparar realmente CON RAG frente a SIN RAG usando este repositorio

Para aislar el efecto de **añadir RAG** y el efecto de **optimizar el Prefix Caching**, cada modelo (1.7B, 4B y 8B) debe ejecutarse en exactamente **3 modos** sobre las mismas 30 preguntas:

| Modo (`mode`) | ¿Llama a `rag.retrieve()`? | `pin_document_id` y `sort_for_prefix_cache` | KV Cache entre turnos (1→5) | Qué demuestra en el informe |
| :--- | :--- | :--- | :--- | :--- |
| **`no_rag`** | **No** (`context=None`, `retrieval_ms=0`) | No aplica | Se vacía en cada pregunta (`llm.reset()`) | **Línea base (memoria paramétrica).** Muestra velocidad mínima (prompt corto) pero menor precisión en datos específicos de España y alta alucinación en S6. |
| **`rag_no_cache`** | **Sí** (`top_k=5`) | `pin_document_id=None`, `sort_for_prefix_cache=False` | Se vacía en cada pregunta (`llm.reset()`) | **Coste puro del RAG.** Muestra la mejora de calidad y abstención gracias a los PDFs, y el aumento real de `ttft_ms` por procesar ~2.000 tokens de contexto desde cero. |
| **`rag_prefix_cache`** | **Sí** (`top_k=5`) | `pin_document_id=sc["pin_document_id"]`, `sort_for_prefix_cache=True` | Se vacía **solo al cambiar de escenario** (reutiliza prefijo en turnos 2–5) | **Sistema optimizado.** Mantiene la alta calidad del RAG mientras reduce drásticamente el `ttft_ms` en turnos 2–5 reutilizando el KV Cache del prefijo fijo. |

### Cómo funciona internamente `src/rag/retriever.py` en `rag_prefix_cache`

Al inspeccionar `src/rag/retriever.py` confirmamos dos propiedades clave que hacen que el diseño encaje perfectamente con `eval_queries.json`:
1. **Orden estable del prompt:** `rag.retrieve(..., pin_document_id=pin_id, sort_for_prefix_cache=True)` coloca primero los `pinned_chunks` (los 2 primeros chunks fijos del protocolo del escenario, idénticos en los 5 turnos) y después los `top_k=5` chunks dinámicos ordenados por `(doc_id, chunk_id)`. Así, al construir el prompt con `rag.build_messages(question, res, system_prompt)`, el inicio (`system_prompt + bloque pineado`) coincide token por token entre turnos.
2. **No bloquea el cambio de documento en los últimos turnos:** en `S2_Q5` (`guia_sismico`), `S3_Q4–Q5` (`guia_inundaciones`) y `S4_Q4–Q5` (`guia_autoproteccion`), `pin_document_id` fija el plan principal arriba para mantener la caché caliente, **pero NO pasa `doc_filter`**, así que la búsqueda FAISS sigue recuperando correctamente las guías ciudadanas debajo del bloque fijado.
3. **Atención con `S6_out_of_scope`:** tiene `pin_document_id: null`. En `rag.retrieve()`, cuando `pin_document_id=None`, no se fija ningún documento y se recuperan igualmente los 5 chunks más parecidos (que no contendrán la respuesta), poniendo a prueba si el LLM sabe responder `"No consta en los manuales disponibles."` sin inventarse protocolos de RCP, torniquetes o ransomware.

### Prompts oficiales (idénticos para todos los modelos)

- **Para `rag_no_cache` y `rag_prefix_cache` (`SYSTEM_PROMPT_RAG`):**
  > `Eres un asistente técnico de Protección Civil en emergencias en España. Responde de forma precisa y concisa usando EXCLUSIVAMENTE el contexto proporcionado. Cita el documento y página cuando sea posible. Si la información necesaria no aparece en el contexto, responde exactamente: 'No consta en los manuales disponibles.' /no_think`
- **Para `no_rag` (`SYSTEM_PROMPT_NO_RAG`):**
  > `Eres un asistente técnico de Protección Civil en emergencias en España. Responde de forma precisa y concisa. Si no conoces un protocolo oficial con certeza, indícalo claramente. /no_think`

---

## 5. Diccionario único de métricas (qué mide cada columna del CSV)

Todos los archivos de resultados deben tener exactamente estas columnas para poder unirlos con `pd.concat(...)` sin errores:

### Bloque A — Métricas de Sistemas (todas las preguntas, todos los modos)

| Columna | Definición exacta | Cómo reportarla en el informe |
| :--- | :--- | :--- |
| `retrieval_ms` | `res.stats["search_ms"]` en RAG (`0.0` en `no_rag`). | Media global (demuestra que el retrieval en CPU es una fracción pequeña frente al LLM). |
| `ttft_ms` | *Time To First Token* (ms desde enviar prompt hasta primer token generado). | **Separar Turno 1 (frío) vs. Media Turnos 2–5 (caliente)** para visibilizar el efecto del Prefix Caching. |
| `tpot_ms` | *Time Per Output Token*: `decode_ms / max(1, completion_tokens - 1)`. | Media global por modelo. |
| `decode_tps` | `1000 / tpot_ms` (tokens/segundo en fase Decode). | Comparar contra el techo teórico **Roofline** en T4 ($\approx 320\text{ GB/s} / \text{GB de pesos}$). |
| `total_ms` | `retrieval_ms + total_llm_ms`. | Latencia total percibida por el usuario. |
| `prompt_tokens` | Tokens totales de entrada al LLM. | Media por modo (`no_rag` vs `rag_*`). |
| `cached_tokens` | Tokens iniciales reutilizados del KV Cache (LCP con el turno anterior). | Media en Turnos 2–5. |
| `prefix_cache_hit_rate` | `cached_tokens / prompt_tokens`. | **Separar Turno 1 (≈0 %) vs. Media Turnos 2–5 (caliente).** |
| `completion_tokens` | Número de tokens generados en la respuesta. | Media global (verifica que `/no_think` funcionó). |
| `peak_vram_mb` | Memoria VRAM usada en GPU (`nvidia-smi`, incluye pesos + KV Cache). | Máximo por modelo y configuración. |

### Bloque B — Métricas de Retrieval (solo modos RAG y solo escenarios S1–S5)

> [!WARNING]
> **Detalle técnico importante de `src/rag/retriever.py`:** cuando `sort_for_prefix_cache=True`, `res.chunks` viene ordenado por `(doc_id, chunk_id)` y NO por `score`. Por eso, para calcular **`mrr`** de forma justa, siempre debemos ordenar primero los chunks no-pineados por `score` descendente.

| Columna | Definición exacta | Aplica a |
| :--- | :--- | :--- |
| `doc_hit@k` | `1` si al menos un `expected_doc_ids` está entre los `res.chunks`, si no `0`. | Solo RAG, S1–S5 (`None` en `no_rag` y en S6). |
| `page_hit@k` | `1` si alguna pareja `(doc_id, page)` esperada cae dentro de `[page_start, page_end]` de algún chunk recuperado. | Solo RAG, S1–S5 (`None` en `no_rag` y en S6). |
| `mrr` | $1 / \text{posición}$ del primer chunk relevante ordenando `res.chunks` por `score` descendente (`0.0` si no aparece). | Solo RAG, S1–S5 (`None` en `no_rag` y en S6). |

### Bloque C — Métricas de Calidad y Fidelidad (RAG vs. Sin RAG y entre modelos)

| Columna | Definición exacta | Aplica a |
| :--- | :--- | :--- |
| `keyword_recall` | Fracción de `keywords` presentes en la respuesta tras normalizar (minúsculas, sin tildes y unificando `" de "`/`" del "` para no penalizar `Ministro de/del Interior`). | Solo **S1–S5** (`None` en S6). |
| `semantic_sim` | Similitud coseno entre `answer` y `reference_answer` usando el mismo `rag._load_model()` en CPU (**0 MB de VRAM extra**). | Solo **S1–S5** (`None` en S6). |
| `abstention_ok` | `1` si la respuesta contiene una señal clara de abstención (`"no consta"`, `"no aparece"`, `"no se menciona"`, `"no contiene"`, `"manuales disponibles"`, `"no hay informacion"`) en una pregunta fuera de corpus; `0` si responde inventando un protocolo. | Solo **S6 (`out_of_scope: true`)** (`None` en S1–S5). Su media es `abstention_accuracy`. |

---

## 6. Código estándar listo para copiar en `DeepLearning.ipynb`

### Paso previo (Celda 1 — Montar Drive e instalar dependencias en cada sesión nueva de Colab)

Ejecuta esta celda al principio del notebook (y siempre que se reinicie el entorno de ejecución de Colab). Monta tu carpeta del proyecto en Google Drive, instala las dependencias del RAG y el binario precompilado de `llama-cpp-python` con CUDA (~15 s, compatible con el runtime actual de Colab con **CUDA 13 + Tesla T4**), y verifica que el offload a GPU esté activo:

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/rag_emergencias

# 1. Dependencias del RAG (CPU)
!pip install -q faiss-cpu "sentence-transformers>=3.0" "transformers>=4.51"

# 2. Wheel precompilado de llama-cpp-python (CUDA) + runtime CUDA 12 (necesario en Colab con CUDA 13)
!pip install -q --prefer-binary --only-binary=llama-cpp-python llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
!pip install -q nvidia-cuda-runtime-cu12 nvidia-cublas-cu12

# 3. Precargar librerías CUDA 12 antes de importar llama_cpp
import ctypes, glob, site, sys
for mod in [k for k in sys.modules if k.startswith("llama_cpp")]:
    del sys.modules[mod]
for sp in site.getsitepackages():
    for pattern in (
        "nvidia/cuda_runtime/lib/libcudart.so.12",
        "nvidia/cublas/lib/libcublasLt.so.12",
        "nvidia/cublas/lib/libcublas.so.12",
    ):
        for path in glob.glob(f"{sp}/{pattern}"):
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)

import llama_cpp
assert llama_cpp.llama_supports_gpu_offload(), "GPU offload inactivo: verifica que la GPU T4 está activada"
print("llama-cpp-python:", llama_cpp.__version__, "| GPU offload: OK")
```

> [!TIP]
> Asegúrate antes en Colab de tener seleccionada la GPU (**Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4**). Si alguna vez cambian el runtime de Colab y `--only-binary` no encuentra wheel, puedes compilarlo una única vez solo para la T4 (`sm_75`) guardando el `.whl` en Drive:
> ```python
> !CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=75" pip wheel --no-deps --wheel-dir=wheels llama-cpp-python
> ```

### Celda principal de evaluación (RAG vs. Sin RAG y Prefix Caching)

Este bloque está adaptado exactamente a los atributos y métodos reales de `src/rag/retriever.py` y al formato v1.1 de `benchmarks/eval_queries.json`:

```python
import gc, json, os, re, subprocess, time, unicodedata
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from src.rag.retriever import OfflineRAGRetriever

# ==============================================================================
# 1. CONFIGURACIÓN DEL EXPERIMENTO (CAMBIAR SOLO MODEL_TAG / REPO / FILENAME)
# ==============================================================================
MODEL_TAG = "Qwen3-4B-Q4_K_M"          # Cambiar por: Qwen3-1.7B-Q4_K_M | Qwen3-4B-Q4_K_M | Qwen3-8B-Q4_K_M
REPO_ID   = "Qwen/Qwen3-4B-GGUF"       # Cambiar por: Qwen/Qwen3-1.7B-GGUF | Qwen/Qwen3-4B-GGUF | Qwen/Qwen3-8B-GGUF
FILENAME  = "Qwen3-4B-Q4_K_M.gguf"     # Cambiar por el archivo GGUF correspondiente
KV_QUANT  = "f16"                      # "f16" (base) | "q8_0" | "q4_0"

# Parámetros FIJOS (NO modificar entre pruebas)
N_CTX      = 8192
MAX_TOKENS = 256
TOP_K      = 5
SEED       = 42

SYSTEM_PROMPT_RAG = (
    "Eres un asistente técnico de Protección Civil en emergencias en España. "
    "Responde de forma precisa y concisa usando EXCLUSIVAMENTE el contexto proporcionado. "
    "Cita el documento y página cuando sea posible. "
    "Si la información necesaria no aparece en el contexto, responde exactamente: "
    "'No consta en los manuales disponibles.' /no_think"
)

SYSTEM_PROMPT_NO_RAG = (
    "Eres un asistente técnico de Protección Civil en emergencias en España. "
    "Responde de forma precisa y concisa. "
    "Si no conoces un protocolo oficial con certeza, indícalo claramente. /no_think"
)

# ==============================================================================
# 2. CARGA DE RAG (CPU) Y LLM (GPU T4)
# ==============================================================================
rag = OfflineRAGRetriever(
    "rag_index",
    embedding_model="models/Qwen3-Embedding-0.6B",
    local_files_only=True,
    top_k=TOP_K,
)
embedder = rag._load_model()  # SentenceTransformer en CPU (reutilizado para semantic_sim)

os.makedirs("models/llm", exist_ok=True)
model_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME, local_dir="models/llm")

kv_map = {"f16": 1, "q8_0": 8, "q4_0": 2}
llm = Llama(
    model_path=model_path,
    n_gpu_layers=-1,
    n_ctx=N_CTX,
    type_k=kv_map[KV_QUANT],
    type_v=kv_map[KV_QUANT],
    verbose=False,
    seed=SEED,
)

# Warm-up obligatorio (evita medir la inicialización en frío en S1_Q1)
_ = rag.retrieve("¿Qué es el PLEGEM?")
_ = llm("<|im_start|>user\nHola /no_think<|im_end|>\n<|im_start|>assistant\n", max_tokens=8, temperature=0.0)
llm.reset()

# ==============================================================================
# 3. FUNCIONES DE MÉTRICAS Y FORMATO
# ==============================================================================
ABSTENTION_PATTERNS = (
    "no consta", "no aparece", "no se menciona", "no figura",
    "no contiene", "no hay informacion", "no dispone", "no tengo informacion",
    "manuales disponibles", "no esta incluido", "fuera del alcance"
)

def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"\bdel\b", "de", s)  # unifica "Ministro del Interior" y "Ministro de Interior"
    return re.sub(r"\s+", " ", s).strip()

def compute_keyword_recall(answer: str, keywords: list[str]) -> float | None:
    if not keywords:
        return None
    na = norm_text(answer)
    return sum(1 for kw in keywords if norm_text(kw) in na) / len(keywords)

def compute_semantic_sim(pred: str, ref: str) -> float:
    vecs = embedder.encode([pred, ref], normalize_embeddings=True)
    return float(np.dot(vecs[0], vecs[1]))

def compute_abstention_ok(answer: str) -> int:
    na = norm_text(answer)
    return int(any(p in na for p in ABSTENTION_PATTERNS))

def compute_retrieval_metrics(chunks: list[dict], expected_docs: list[str], expected_pages: list[int]):
    if not expected_docs:
        return None, None, None
    doc_hit = int(any(c["doc_id"] in expected_docs for c in chunks))
    pages_got = {(c["doc_id"], p) for c in chunks for p in range(c["page_start"], c["page_end"] + 1)}
    page_hit = int(any((d, p) in pages_got for d in expected_docs for p in expected_pages))
    # Para MRR reordenamos por score descendente (sort_for_prefix_cache ordena por doc_id/chunk_id)
    scored = sorted([c for c in chunks if c.get("score") is not None], key=lambda c: -c["score"])
    mrr = 0.0
    for rank, c in enumerate(scored, start=1):
        c_pages = set(range(c["page_start"], c["page_end"] + 1))
        if c["doc_id"] in expected_docs and (not expected_pages or any(p in c_pages for p in expected_pages)):
            mrr = 1.0 / rank
            break
    return doc_hit, page_hit, round(mrr, 4)

def get_vram_mb() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        encoding="utf-8",
    )
    return float(out.strip().splitlines()[0])

def messages_to_chatml(messages: list[dict]) -> str:
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)

def generate_with_metrics(prompt: str, use_prefix_cache: bool) -> dict:
    if not use_prefix_cache:
        llm.reset()
    _add_bos = llm._model.add_bos_token() if callable(getattr(getattr(llm, "_model", None), "add_bos_token", None)) else True
    prompt_ids = llm.tokenize(prompt.encode("utf-8"), add_bos=_add_bos, special=True)
    prev_ids = list(llm._input_ids[:llm.n_tokens]) if use_prefix_cache else []
    lcp = 0
    for a, b in zip(prev_ids, prompt_ids):
        if a == b:
            lcp += 1
        else:
            break
    cached_tokens = min(lcp, max(0, len(prompt_ids) - 1))

    t0 = time.perf_counter()
    first_t = None
    out_pieces, n_out = [], 0
    for tok in llm(prompt, max_tokens=MAX_TOKENS, temperature=0.0,
                   stop=["<|im_end|>", "<|endoftext|>"], stream=True):
        now = time.perf_counter()
        if first_t is None:
            first_t = now
        txt = tok["choices"][0]["text"]
        if txt:
            out_pieces.append(txt)
            n_out += 1
    t1 = time.perf_counter()

    ans = re.sub(r"<think>.*?</think>", "", "".join(out_pieces), flags=re.DOTALL).strip()
    ttft_ms = ((first_t or t1) - t0) * 1000.0
    decode_ms = (t1 - (first_t or t1)) * 1000.0
    tpot_ms = decode_ms / max(1, n_out - 1) if n_out > 1 else 0.0
    return {
        "answer": ans,
        "prompt_tokens": len(prompt_ids),
        "cached_tokens": cached_tokens,
        "prefix_cache_hit_rate": round(cached_tokens / max(1, len(prompt_ids)), 4),
        "completion_tokens": n_out,
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "decode_tps": round(1000.0 / tpot_ms, 2) if tpot_ms > 0 else 0.0,
        "total_llm_ms": round((t1 - t0) * 1000.0, 2),
        "peak_vram_mb": get_vram_mb(),
    }

# ==============================================================================
# 4. BUCLE DE EVALUACIÓN (EJECUTA LOS 3 MODOS Y GUARDA CSVs HOMOGÉNEOS)
# ==============================================================================
with open("benchmarks/eval_queries.json", encoding="utf-8") as f:
    benchmark = json.load(f)

def run_mode(mode: str) -> pd.DataFrame:
    assert mode in ("no_rag", "rag_no_cache", "rag_prefix_cache")
    use_rag = mode != "no_rag"
    use_cache = mode == "rag_prefix_cache"
    rows = []

    for sc in benchmark["scenarios"]:
        llm.reset()  # Escenario nuevo -> siempre limpiar KV cache
        pin_id = sc.get("pin_document_id")

        for q in sc["questions"]:
            is_oos = bool(q.get("out_of_scope", sc.get("out_of_scope", False)))
            retrieval_ms = 0.0
            doc_hit = page_hit = mrr = None

            if use_rag:
                res = rag.retrieve(
                    q["question"],
                    top_k=TOP_K,
                    pin_document_id=pin_id if use_cache else None,
                    sort_for_prefix_cache=use_cache,
                )
                retrieval_ms = float(res.stats["search_ms"])
                if not is_oos:
                    doc_hit, page_hit, mrr = compute_retrieval_metrics(
                        res.chunks, q["expected_doc_ids"], q["expected_pages"]
                    )
                messages = rag.build_messages(q["question"], res, SYSTEM_PROMPT_RAG)
            else:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT_NO_RAG},
                    {"role": "user", "content": q["question"]},
                ]

            prompt = messages_to_chatml(messages)
            gen = generate_with_metrics(prompt, use_prefix_cache=use_cache)

            rows.append({
                "model": MODEL_TAG,
                "kv_quant": KV_QUANT,
                "mode": mode,
                "scenario_id": sc["scenario_id"],
                "question_id": q["id"],
                "turn": q["turn"],
                "out_of_scope": is_oos,
                "retrieval_ms": round(retrieval_ms, 2),
                "ttft_ms": gen["ttft_ms"],
                "tpot_ms": gen["tpot_ms"],
                "decode_tps": gen["decode_tps"],
                "total_ms": round(retrieval_ms + gen["total_llm_ms"], 2),
                "prompt_tokens": gen["prompt_tokens"],
                "cached_tokens": gen["cached_tokens"],
                "prefix_cache_hit_rate": gen["prefix_cache_hit_rate"],
                "completion_tokens": gen["completion_tokens"],
                "peak_vram_mb": gen["peak_vram_mb"],
                "doc_hit@k": doc_hit,
                "page_hit@k": page_hit,
                "mrr": mrr,
                "keyword_recall": None if is_oos else round(compute_keyword_recall(gen["answer"], q["keywords"]), 4),
                "semantic_sim": None if is_oos else round(compute_semantic_sim(gen["answer"], q["reference_answer"]), 4),
                "abstention_ok": compute_abstention_ok(gen["answer"]) if is_oos else None,
                "answer": gen["answer"],
            })

    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    out_csv = f"results/{MODEL_TAG}__{mode}__kv-{KV_QUANT}.csv"
    df.to_csv(out_csv, index=False)
    print(f"Guardado: {out_csv} ({len(df)} filas)")
    return df

for mode in ("no_rag", "rag_no_cache", "rag_prefix_cache"):
    run_mode(mode)
```

### Cómo consolidar y comparar todos los modelos en una sola tabla

Cuando todos los miembros del equipo hayan guardado sus archivos `results/*.csv` en la misma carpeta:

```python
import glob, pandas as pd

all_df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/*.csv"))], ignore_index=True)

in_domain = all_df[~all_df["out_of_scope"]]
oos = all_df[all_df["out_of_scope"]]

summary = all_df.groupby(["model", "kv_quant", "mode"]).agg(
    ttft_t1_ms=("ttft_ms", lambda s: s[all_df.loc[s.index, "turn"] == 1].mean()),
    ttft_t2_5_ms=("ttft_ms", lambda s: s[all_df.loc[s.index, "turn"] > 1].mean()),
    tpot_ms=("tpot_ms", "mean"),
    decode_tps=("decode_tps", "mean"),
    cache_hit_t2_5=("prefix_cache_hit_rate", lambda s: s[all_df.loc[s.index, "turn"] > 1].mean()),
    avg_prompt_tok=("prompt_tokens", "mean"),
    peak_vram_mb=("peak_vram_mb", "max"),
    doc_hit=("doc_hit@k", "mean"),
    page_hit=("page_hit@k", "mean"),
    mrr=("mrr", "mean"),
    keyword_recall=("keyword_recall", "mean"),
    semantic_sim=("semantic_sim", "mean"),
    abstention_acc=("abstention_ok", "mean"),
).round(3)

display(summary)
```

---

## 7. Checklist rápido antes de compartir resultados entre el equipo

- [ ] Confirmar que `rag_index/rag_config.json` tiene el mismo `index_sha256` (`fd42f858...`) y `n_chunks: 279`.
- [ ] Confirmar que `benchmarks/eval_queries.json` está en la **versión `1.1`** (6 escenarios, 30 preguntas) dentro de Google Drive.
- [ ] Verificar que la GPU de Colab asignada es **Tesla T4** (`!nvidia-smi`) en todas las corridas.
- [ ] Mantener `/no_think` activo y verificar en el CSV que `completion_tokens` no se dispara por bloques `<think>` ocultos.
- [ ] Reiniciar el entorno de ejecución (o liberar VRAM) antes de cambiar entre `1.7B`, `4B` y `8B`.
- [ ] Subir los archivos `results/<MODEL_TAG>__<mode>__kv-<KV_QUANT>.csv` a la carpeta compartida para generar las gráficas finales.

---

## 8. Estado de `tests/test_rag.py` y `src/rag/smoke_test.py`

Ambas adaptaciones para los 6 escenarios de `eval_queries.json` v1.1 ya están aplicadas en `main` (`c906807`):
1. ✅ **`tests/test_rag.py`:** actualizado a `assert len(data["scenarios"]) == 6` (`pytest -q` pasa en verde).
2. ✅ **`src/rag/smoke_test.py`:** salta escenarios `out_of_scope: true` en `--eval`.

---

## 9. Resumen de resultados verificados y Stack Final Optimizado

### A. Línea base (5 modelos × 3 modos, `KV=f16`, `top_k=5`, `n_ctx=8192`)

| Modelo | Modo | `ttft` T1 / T2–5 (ms) | `cache_hit` (S1–S5) | `decode_tps` | `total_ms` | `peak_vram` (MB) | `kw_recall` | `sem_sim` | `abstention` (S6) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-1.7B-Q4** | `no_rag` / `rag_no_cache` / `rag_prefix_cache` | 63 · 760 / 784 · 983 / 832 | 34,0 % | 114,6 / **102,1** / 97,6 | 1.923 / **3.099** / 3.244 | **2.461** | 13,3 % / 81,3 % / 81,1 % | 0,617 / 0,776 / 0,758 | 0 % / **100 %** / **100 %** |
| **Phi-4-mini-Q4** | `no_rag` / `rag_no_cache` / `rag_prefix_cache` | 157 · 1.177 / 1.181 · 1.594 / 1.305 | 33,5 % | 61,4 / 53,7 / 47,7 | 2.904 / 3.799 / 3.767 | 4.021 | 12,9 % / 72,7 % / 71,9 % | 0,644 / 0,780 / **0,792** | 0 % / **100 %** / **100 %** |
| **Qwen3-4B-Q4** | `no_rag` / `rag_no_cache` / `rag_prefix_cache` | 186 · 1.821 / 1.848 · 2.388 / 1.986 | 34,0 % | 53,6 / 46,8 / 44,4 | 4.518 / 6.098 / 6.220 | 4.313 | 14,5 % / 79,4 % / 84,2 % | 0,654 / 0,764 / 0,763 | 0 % / **100 %** / **100 %** |
| **Qwen3-4B-Q8** | `no_rag` / `rag_no_cache` / `rag_prefix_cache` | 140 · 1.718 / 1.742 · 2.280 / 1.947 | 34,0 % | 41,3 / 37,3 / 34,8 | 5.867 / 6.738 / 7.086 | 6.013 | 18,1 % / **84,6 %** / 77,7 % | 0,653 / 0,779 / 0,746 | 0 % / **100 %** / **100 %** |
| **Qwen3-8B-Q4** | `no_rag` / `rag_no_cache` / `rag_prefix_cache` | 212 · 2.923 / 2.953 · 3.714 / 2.994 | 34,0 % | 27,6 / 22,0 / 21,4 | 8.496 / 10.647 / 10.693 | 6.397 | 24,2 % / **84,6 %** / 81,1 % | 0,649 / 0,770 / 0,762 | 0 % / **100 %** / **100 %** |

*(Retrieval idéntico en todos los modelos: `doc_hit@5 = 96 %`, `page_hit@5 = 96 %`, `mrr = 0,93`. Destaca que `Qwen3-4B-Q8` domina a `Qwen3-8B-Q4`: empata en `84,6 %` recall, gana en `semantic_sim`, usa menos VRAM y es `+70 %` más rápido).*

### B. Optimizaciones individuales y Stack Final (`Qwen3-4B-Q4_K_M`, `rag_no_cache`)

| Notebook / Config | Qué cambia | `ttft` T2–5 (ms) | `decode_tps` | `total_ms` | `peak_vram` (MB) | `energy_j` | `kw_rec` | `sem_sim` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`eval_benchmark_colab.ipynb`) | `KV=f16`, `top_k=5`, `llama-cpp-python` | 1.857 | 46,8 | 6.098 | 4.313 | 349,6 | 79,4 % | 0,764 |
| **Opt 1** (`opt1_flash_attn_kv_quant.ipynb`) | `flash_attn=True` + `KV=q8_0` | 1.347 (-27 %) | 48,4 | 5.453 (-10,6 %) | 3.449 (-20 %) | — | 81,4 % | 0,769 |
| **Opt 2** (`opt2_prefill_batch_state_cache.ipynb`) | `n_batch=1024`, `pin=1`, `save_state`/`load_state` | *(T1: 2.388→1.975 ms, -17 %)* | — | — | 4.341 | — | 83,5 % | 0,761 |
| **Opt 3** (`opt3_decode_prompt_lookup.ipynb`) | `Prompt-Lookup k=10` en `llama-server` C++ nativo | 1.603 | 74,8 (+60 %) | 4.617 (-24,3 %) | 3.741 (-572 MB) | — | 81,0 % | 0,766 |
| **Opt 4** (`opt4_rag_threshold_hardware_energy.ipynb`) | `top_k=3` + `score_threshold=0.55` (0 J en S6) | 1.096 (-40 %) | 44,2 | 4.889 (-22,1 %) | 4.792 | 257,5 (-26 %) | 82,8 % | 0,783 |
| **🏆 Stack Final** (`stack_final_optimizado_colab.ipynb`) | **Opt 1 + Opt 2 + Opt 3 (`llama-server`) + Opt 4** | **884 (-52 %)** *(T1 cache: 752 ms, -70 %)* | **77,2 (+65 %)** | **3.559 (-41,6 %)** | **3.217 (-25,4 %)** | **109,4 (-68,7 %)** | **82,8 %** | **0,786** |
