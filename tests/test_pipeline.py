"""Pruebas sin GPU ni descargas: manual sintético + hashing + backend extractivo."""
import yaml

from ragcar.config import load_config, with_overrides
from ragcar.eval.metrics import numbers, score_item
from ragcar.experiments.runner import run_experiment
from ragcar.inference.kv_cache import kv_cache_mb
from ragcar.pipeline import RAGPipeline
from ragcar.retrieval.chunking import chunk_pages
from ragcar.data.ingest import load_dir
from ragcar.config import resolve

FAST = {
    "retrieval.embedder": "hashing",
    "retrieval.index": "numpy",
    "retrieval.reranker": "none",
    "retrieval.chunk_size": 128,
    "retrieval.chunk_overlap": 16,
    "retrieval.top_k": 3,
    "llm.backend": "extractive",
    "data.processed_path": "data/processed/__no_existe__.jsonl",
    "data.raw_dir": "data/sample",
}


def cfg():
    return with_overrides(load_config(), FAST)


def test_ingest_and_chunk():
    pages = load_dir(resolve("data/sample"))
    assert len(pages) == 9 and pages[0].page == 1
    chunks = chunk_pages(pages, 128, 16)
    assert all(c.n_tokens <= 140 for c in chunks)
    assert {p for c in chunks for p in c.pages} == set(range(1, 10))


def test_end_to_end_answer():
    pipe = RAGPipeline(cfg())
    pipe.build_index(load_dir(resolve("data/sample")))
    r = pipe.answer("¿Cuántos litros de aceite lleva el motor con cambio de filtro?")
    assert "4,2" in r.answer
    assert any(3 in c.chunk.pages for c in r.contexts)


def test_metrics():
    assert numbers("4,2 litros y 15.000 km, 0.9 L") == {4.2, 15000.0, 0.9}
    s = score_item({"numeric": [30], "source_pages": [5]}, "Se aprieta a 30 Nm", ["... 30 Nm ..."], [[5]])
    assert s["correct"] and s["faithfulness_proxy"] == 1.0 and s["retrieval_hit"]
    s = score_item({"unanswerable": True}, "No aparece en el manual.", [], [[1]])
    assert s["correct"] and s["abstention_correct"]


def test_kv_cache():
    # Llama 3.1 8B en f16: 128 KiB por token -> 1024 tokens = 128 MB
    assert abs(kv_cache_mb(1024, "llama-3.1-8b") - 128) < 1e-6


def test_runner(tmp_path):
    exp = tmp_path / "exp.yaml"
    exp.write_text(yaml.safe_dump({"name": "t", "grid": {"retrieval.top_k": [1, 3]}}))
    c = cfg()
    c["output"]["results_dir"] = str(tmp_path)
    out = run_experiment(c, exp)
    assert (out / "runs.jsonl").exists() and (out / "summary.csv").exists()
