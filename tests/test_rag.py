"""Tests ligeros (sin modelo de embeddings ni GPU): limpieza, chunking y orden determinista."""
import json
from pathlib import Path

import pytest

from src.rag.ingest import Paragraph, _is_boilerplate, chunk_document, lines_to_paragraphs, Line

ROOT = Path(__file__).resolve().parents[1]


def count(t):  # contador aproximado para no depender del tokenizador
    return max(1, len(t) // 4)


def test_boilerplate():
    assert _is_boilerplate("BOLETÍN OFICIAL DEL ESTADO")
    assert _is_boilerplate("Página 12")
    assert _is_boilerplate("C O L E C C I Ó N C U LT U R A P R E V E N T I VA | G U Í A")
    assert not _is_boilerplate("La situación operativa 1 se declarará por la DGPCE.")


def test_dehyphenation_and_sections():
    lines = [Line("5.1 Dirección del plan. La dirección corresponde al Mi-", 3, 10, False),
             Line("nisterio del Interior en todas sus fases.", 3, 10, False)]
    paras = lines_to_paragraphs(lines, "Doc")
    assert paras[0].section.startswith("5.1 Dirección del plan")
    assert "Ministerio del Interior" in paras[0].text


def test_chunks_respect_size_and_order():
    paras = [Paragraph(("Frase de prueba número %d. " % i) * 20, i // 3 + 1, i // 3 + 1, f"Sec {i // 6}")
             for i in range(30)]
    chunks = chunk_document("doc", "Doc", paras, count, chunk_tokens=300, overlap_tokens=40, min_tokens=100)
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))
    assert all(c.n_tokens <= 300 for c in chunks)
    assert all(c.page_start <= c.page_end for c in chunks)


@pytest.mark.skipif(not (ROOT / "rag_index" / "index.faiss").exists(), reason="sin índice")
def test_retriever_deterministic_order_without_model():
    pytest.importorskip("faiss")
    from src.rag.retriever import OfflineRAGRetriever

    rag = OfflineRAGRetriever(ROOT / "rag_index", lazy_model=True)
    rag.embed_query = lambda q: rag.index.reconstruct(int(q)).reshape(1, -1)  # consulta = vector de un chunk
    for q in ("0", "100", "250"):
        res = rag.retrieve(q, top_k=6)
        keys = [(c["doc_id"], c["chunk_id"]) for c in res.chunks]
        assert keys == sorted(keys)
        assert res.context == rag.retrieve(q, top_k=6).context
        pinned = rag.retrieve(q, top_k=6, pin_document_id="plegem", pin_max_chunks=2)
        assert [c["uid"] for c in pinned.chunks[:2]] == ["plegem::0000", "plegem::0001"]


def test_eval_queries_schema():
    data = json.loads((ROOT / "benchmarks" / "eval_queries.json").read_text(encoding="utf-8"))
    assert len(data["scenarios"]) == 6
    for sc in data["scenarios"]:
        assert len(sc["questions"]) == 5
        assert [q["turn"] for q in sc["questions"]] == [1, 2, 3, 4, 5]
