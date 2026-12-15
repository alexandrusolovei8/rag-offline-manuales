"""Prueba rápida del OfflineRAGRetriever (CPU, offline).

    python -m src.rag.smoke_test             # 3 consultas + verificación del orden determinista
    python -m src.rag.smoke_test --eval      # además: hit@k sobre benchmarks/eval_queries.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from .retriever import OfflineRAGRetriever

ROOT = Path(__file__).resolve().parents[2]
QUERIES = [
    ("¿Quién dirige el PLEGEM en una emergencia de interés nacional?", None),
    ("¿Qué situaciones tiene la fase de emergencia del plan de inundaciones?", None),
    ("¿Qué dosis de yoduro potásico debe tomar un adulto en una emergencia nuclear?", None),
]


def show(res, max_text=160):
    print(f"  contexto: {res.stats['context_chars']} caracteres · "
          f"{res.stats.get('context_tokens', res.stats.get('context_tokens_approx'))} tokens · "
          f"búsqueda {res.stats['search_ms']} ms")
    for c in res.chunks:
        tag = "PIN" if c["pinned"] else f"{c['score']:.3f}"
        print(f"   [{tag:>5}] {c['uid']:<34} págs {c['page_start']}-{c['page_end']:<3} "
              f"§ {c['section'][:60]}")
        print(f"           {c['text'][:max_text].replace(chr(10), ' ')}…")


def check(cond: bool, msg: str) -> bool:
    print(f"  {'✔' if cond else '✘'} {msg}")
    return cond


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", default=str(ROOT / "rag_index"))
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--online", action="store_true", help="permitir descargar el modelo si falta")
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    rag = OfflineRAGRetriever(args.index_dir, local_files_only=not args.online, top_k=args.top_k)
    print("== OfflineRAGRetriever", json.dumps(rag.info(), ensure_ascii=False))
    print(f"   índice FAISS cargado en {rag.index_load_seconds * 1000:.1f} ms; total init "
          f"{time.perf_counter() - t0:.1f}s (incluye modelo de embeddings en CPU)")
    ok = True

    for q, _ in QUERIES:
        print(f"\n== Q: {q}")
        res = rag.retrieve(q)
        show(res)
        keys = [(c["doc_id"], c["chunk_id"]) for c in res.chunks]
        ok &= check(keys == sorted(keys), "chunks ordenados por (doc_id, chunk_id)")
        res2 = rag.retrieve(q)
        ok &= check(res.context == res2.context, "misma consulta -> contexto idéntico byte a byte")
        # el orden de llegada (scores) no influye: barajamos los resultados y reordenamos
        shuffled = res.chunks[:]
        random.Random(0).shuffle(shuffled)
        resorted = sorted(shuffled, key=lambda c: (c["doc_id"], c["chunk_id"]))
        ok &= check(rag.format_context(resorted) == res.context,
                    "contexto invariante al orden de scores (barajado + sort = mismo texto)")
        by_score = rag.retrieve(q, sort_for_prefix_cache=False)
        print(f"     orden por score   : {[c['uid'] for c in by_score.chunks]}")
        print(f"     orden prefix-cache: {res.uids}")

    # Prefix caching con pin_document_id: varias preguntas seguidas sobre el mismo protocolo.
    print("\n== Pin mode (pin_document_id='plegem'): prefijo compartido entre preguntas consecutivas")
    seq = ["¿Cuáles son las fases del PLEGEM?",
           "¿Quién declara la fase de preemergencia?",
           "¿Qué papel tiene el CENEM en la emergencia de interés nacional?"]
    system = "Eres un asistente de Protección Civil. Responde solo con el contexto."
    for pin in (None, "plegem"):
        prompts = []
        for q in seq:
            r = rag.retrieve(q, pin_document_id=pin, top_k=args.top_k)
            msgs = rag.build_messages(q, r, system)
            prompts.append(msgs[0]["content"] + "\n" + msgs[1]["content"])
        shared = [rag.shared_prefix_tokens(prompts[i - 1], prompts[i]) for i in range(1, len(prompts))]
        lens = [rag.count_tokens(p) for p in prompts]
        print(f"  pin={pin!s:<7} tokens prompt={lens}  prefijo común con la pregunta anterior={shared} "
              f"(≈{sum(shared) / sum(lens[1:]):.0%} reutilizable)")
        if pin:
            r = rag.retrieve(seq[0], pin_document_id=pin)
            ok &= check(bool(r.pinned_chunks) and all(c["pinned"] for c in r.pinned_chunks),
                        f"bloque fijado al inicio ({len(r.pinned_chunks)} chunks, "
                        f"{r.stats['pinned_prefix_tokens']} tokens)")

    if args.eval:
        data = json.loads((ROOT / "benchmarks" / "eval_queries.json").read_text(encoding="utf-8"))
        print(f"\n== Evaluación de recuperación (top_k={args.top_k}) sobre eval_queries.json")
        hits = n = 0
        for sc in data["scenarios"]:
            if sc.get("out_of_scope"):
                continue
            for qq in sc["questions"]:
                r = rag.retrieve(qq["question"])
                pages = {(c["doc_id"], p) for c in r.chunks for p in range(c["page_start"], c["page_end"] + 1)}
                hit = any((d, p) in pages for d in qq["expected_doc_ids"] for p in qq["expected_pages"])
                hits += hit
                n += 1
                print(f"  {'✔' if hit else '✘'} {qq['id']:<7} {qq['question'][:70]:<70} "
                      f"{r.stats.get('context_tokens', '?')} tok")
        print(f"  hit@{args.top_k} (doc+página esperada en el contexto): {hits}/{n} = {hits / n:.0%}")

    print("\nRESULTADO:", "OK" if ok else "FALLOS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
