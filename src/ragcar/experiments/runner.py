"""P4 · Ejecuta una matriz de experimentos definida en configs/experiments/*.yaml.

Para cada combinación del grid: (re)construye el índice si cambian los parámetros de chunking,
responde todas las preguntas del set, puntúa cada respuesta y guarda:
  results/<nombre>/<fecha>/runs.jsonl    una fila por (configuración, pregunta, repetición)
  results/<nombre>/<fecha>/summary.csv   medias por configuración
"""
from __future__ import annotations

import csv
import itertools
import json
import random
import statistics
import time
from pathlib import Path

import yaml

from ragcar.config import get_dotted, resolve, with_overrides
from ragcar.eval.dataset import load_questions
from ragcar.eval.metrics import score_item
from ragcar.inference.kv_cache import gpu_memory_used_mb, kv_cache_mb
from ragcar.pipeline import RAGPipeline

INDEX_KEYS = ("retrieval.chunk_size", "retrieval.chunk_overlap", "retrieval.embedder", "retrieval.embedder_model")


def expand_grid(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def order_questions(qs: list[dict], order: str, seed: int) -> list[dict]:
    if order == "grouped_by_manual":
        return sorted(qs, key=lambda q: (q.get("manual", ""), q["id"]))
    qs = list(qs)
    random.Random(seed).shuffle(qs)
    return qs


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def run_experiment(base_cfg: dict, exp_path: str | Path, kv_model: str = "llama-3.1-8b", limit: int | None = None) -> Path:
    with open(resolve(exp_path), encoding="utf-8") as f:
        exp = yaml.safe_load(f)
    questions = load_questions(resolve(base_cfg["data"]["eval_path"]))[:limit]
    out_dir = resolve(base_cfg["output"]["results_dir"]) / exp["name"] / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "experiment.yaml").write_text(yaml.safe_dump({"experiment": exp, "base": base_cfg}, allow_unicode=True))

    index_cache: dict[tuple, object] = {}
    rows, summary = [], []
    combos = expand_grid(exp["grid"])
    for ci, overrides in enumerate(combos):
        cfg = with_overrides(base_cfg, overrides)
        pipe = RAGPipeline(cfg)
        ikey = tuple(get_dotted(cfg, k) for k in INDEX_KEYS)
        if ikey not in index_cache:
            index_cache[ikey] = pipe.build_index()
        pipe.index = index_cache[ikey]

        combo_rows = []
        for rep in range(exp.get("repeats", 1)):
            for q in order_questions(questions, exp.get("order", "shuffled"), cfg["seed"] + rep):
                res = pipe.answer(q["question"])
                ctx_texts = [r.chunk.text for r in res.contexts]
                g = res.generation
                row = {
                    "combo": ci,
                    **overrides,
                    "repeat": rep,
                    "id": q["id"],
                    "type": q.get("type"),
                    "question": q["question"],
                    "reference": q["answer"],
                    "answer": res.answer,
                    "contexts": ctx_texts,
                    "ttft_s": g.ttft_s,
                    "total_s": g.total_s,
                    "prompt_tokens": g.prompt_tokens,
                    "cached_tokens": g.cached_tokens,
                    "kv_cache_mb_theoretical": kv_cache_mb((g.prompt_tokens or 0) + (g.completion_tokens or 0), kv_model),
                    "gpu_mem_mb": gpu_memory_used_mb(),
                    **res.timings,
                    **score_item(q, res.answer, ctx_texts, [r.chunk.pages for r in res.contexts]),
                }
                combo_rows.append(row)
        rows += combo_rows
        summary.append(
            {
                "combo": ci,
                **overrides,
                "n": len(combo_rows),
                "accuracy": _mean(r["correct"] for r in combo_rows),
                "abstention_correct": _mean(r["abstention_correct"] for r in combo_rows),
                "faithfulness_proxy": _mean(r["faithfulness_proxy"] for r in combo_rows),
                "retrieval_hit": _mean(r["retrieval_hit"] for r in combo_rows),
                "ttft_s": _mean(r["ttft_s"] for r in combo_rows),
                "prompt_tokens": _mean(r["prompt_tokens"] for r in combo_rows),
                "cached_tokens": _mean(r["cached_tokens"] for r in combo_rows),
                "kv_cache_mb_theoretical": _mean(r["kv_cache_mb_theoretical"] for r in combo_rows),
            }
        )
        print(f"[{ci + 1}/{len(combos)}] {overrides} -> {summary[-1]}")

    with open(out_dir / "runs.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    return out_dir
