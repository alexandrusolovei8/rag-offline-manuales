"""Descarga y valida el corpus oficial de Protección Civil (España).

Uso:
    python -m src.rag.download_docs            # descarga lo que falte en data/raw_pdfs/
    python -m src.rag.download_docs --force    # vuelve a descargar todo

Para cada documento:
  1. Se descarga a data/raw_pdfs/<doc_id>.pdf (con reintentos y User-Agent de navegador).
  2. Se comprueba que es un PDF real (cabecera %PDF y apertura con PyMuPDF), no una página HTML de error.
  3. Se comprueba que tiene texto seleccionable (no es un escaneo de solo imagen).
  4. Se escribe data/raw_pdfs/manifest.json con sha256, páginas, caracteres y tokens aproximados.

Los documentos que fallen se listan al final con su URL para descargarlos a mano
(basta con dejarlos en data/raw_pdfs/<doc_id>.pdf y volver a ejecutar el script).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw_pdfs"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
PC = "https://www.proteccioncivil.es/documents/20121/0"


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    category: str  # plan_estatal | guia_ciudadano
    source: str
    url: str


CATALOG: list[Doc] = [
    # 1. Plan Estatal General
    Doc("plegem", "Plan Estatal General de Emergencias de Protección Civil (PLEGEM)", "plan_estatal",
        "BOE-A-2020-16349 (texto consolidado)",
        "https://www.boe.es/buscar/pdf/2020/BOE-A-2020-16349-consolidado.pdf"),
    # 2. Planes estatales especiales
    Doc("plan_sismico", "Plan Estatal de Protección Civil ante el Riesgo Sísmico", "plan_estatal",
        "BOE-A-2010-5661 (texto consolidado)",
        "https://www.boe.es/buscar/pdf/2010/BOE-A-2010-5661-consolidado.pdf"),
    Doc("plan_inundaciones", "Plan Estatal de Protección Civil ante el Riesgo de Inundaciones", "plan_estatal",
        "BOE-A-2011-14277 (texto consolidado)",
        "https://www.boe.es/buscar/pdf/2011/BOE-A-2011-14277-consolidado.pdf"),
    # 3. Guías de información al ciudadano (Colección Cultura Preventiva, SGPCE 2024) y riesgo nuclear
    Doc("guia_inundaciones", "Guía de información al ciudadano ante el Riesgo de Inundaciones", "guia_ciudadano",
        "proteccioncivil.es · Colección Cultura Preventiva (NIPO 126-23-087-X)",
        f"{PC}/08-Inundaciones_accesible.pdf/9b11b38f-447a-5eea-38bd-088def20096f"),
    Doc("guia_sismico", "Guía de información al ciudadano ante el Riesgo Sísmico", "guia_ciudadano",
        "proteccioncivil.es · Colección Cultura Preventiva (NIPO 126-23-091-9)",
        f"{PC}/01-Riesgos_Sismico_accesible.pdf/4a195b9a-680e-6232-c471-8520f79af96e"),
    Doc("guia_incendios_forestales", "Guía de información al ciudadano ante Incendios Forestales", "guia_ciudadano",
        "proteccioncivil.es · Colección Cultura Preventiva",
        f"{PC}/02-Incendios_Forestales_accesible.pdf/ba63caa6-901f-31c0-a4f3-5f0b7c87d927"),
    Doc("guia_autoproteccion", "Guía de información al ciudadano sobre Autoprotección", "guia_ciudadano",
        "proteccioncivil.es · Colección Cultura Preventiva (NIPO 126-23-097-1)",
        f"{PC}/07-Autoproteccion_accesible.pdf/4344b9ea-05ef-6415-0223-10ab4257effd"),
    Doc("folleto_emergencia_nuclear",
        "Información a la población sobre medidas a adoptar en caso de emergencia nuclear", "guia_ciudadano",
        "proteccioncivil.es · Material de divulgación (riesgo nuclear/radiológico)",
        f"{PC}/Folleto-Informacion-a-la-poblacion-sobre-medidas-a-adoptar-en-caso-de-emerg.pdf/"
        "98ea65e0-86b0-d3eb-48c3-d09c16a5c940"),
]

MIN_CHARS_PER_TEXT_PAGE = 30   # por debajo, la página se considera "sin texto"
MIN_TEXT_PAGE_RATIO = 0.5      # si menos de la mitad de páginas tiene texto -> probable escaneo
CHARS_PER_TOKEN_ES = 4.0       # aproximación para español cuando no hay tokenizador


def approx_tokens(text: str, tokenizer=None) -> int:
    if tokenizer is not None:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])
    return int(len(text) / CHARS_PER_TOKEN_ES)


def download(doc: Doc, dest: Path, retries: int = 3) -> None:
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(doc.url, headers={"User-Agent": UA, "Accept": "application/pdf,*/*"},
                             timeout=120, allow_redirects=True)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * attempt)
    raise RuntimeError(f"descarga fallida tras {retries} intentos: {last}")


def validate(path: Path, tokenizer=None) -> dict:
    import pymupdf

    head = path.read_bytes()[:1024]
    if not head.lstrip().startswith(b"%PDF"):
        snippet = head[:80].decode("latin-1", "replace").replace("\n", " ")
        raise ValueError(f"no es un PDF (¿HTML de error?): {snippet!r}")
    with pymupdf.open(path) as pdf:
        if pdf.page_count == 0:
            raise ValueError("PDF sin páginas")
        texts = [p.get_text() for p in pdf]
    text_pages = sum(1 for t in texts if len(t.strip()) >= MIN_CHARS_PER_TEXT_PAGE)
    full = "\n".join(texts)
    if text_pages / len(texts) < MIN_TEXT_PAGE_RATIO and len(full.strip()) < 2000:
        raise ValueError(f"parece escaneado (solo {text_pages}/{len(texts)} páginas con texto): necesita OCR")
    return {
        "pages": len(texts),
        "pages_with_text": text_pages,
        "chars": len(full),
        "approx_tokens": approx_tokens(full, tokenizer),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


def load_tokenizer(name: str | None):
    if not name:
        return None
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(name)
    except Exception as e:  # noqa: BLE001
        print(f"[aviso] no se pudo cargar el tokenizador {name} ({e}); uso ~{CHARS_PER_TOKEN_ES} chars/token")
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RAW_DIR)
    ap.add_argument("--force", action="store_true", help="re-descargar aunque el fichero exista")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-Embedding-0.6B",
                    help="tokenizador para contar tokens (mismo vocabulario que Qwen3). '' = aproximación")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(args.tokenizer)

    ok, failed = [], []
    for doc in CATALOG:
        dest = args.out / f"{doc.doc_id}.pdf"
        try:
            if args.force or not dest.exists():
                print(f"↓ {doc.doc_id:<28} {doc.url}")
                download(doc, dest)
            stats = validate(dest, tok)
            ok.append({**asdict(doc), **stats})
        except Exception as e:  # noqa: BLE001
            failed.append({**asdict(doc), "error": str(e)})
            if dest.exists() and not str(e).startswith("parece escaneado"):
                dest.unlink()  # no dejar HTML basura con extensión .pdf

    manifest = {"documents": ok, "failed": failed,
                "token_counter": args.tokenizer or f"approx {CHARS_PER_TOKEN_ES} chars/token"}
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"{'doc_id':<28}{'págs':>6}{'c/texto':>9}{'chars':>10}{'tokens':>9}{'MB':>7}  categoría")
    print("-" * 96)
    for d in ok:
        print(f"{d['doc_id']:<28}{d['pages']:>6}{d['pages_with_text']:>9}{d['chars']:>10}"
              f"{d['approx_tokens']:>9}{d['bytes'] / 1e6:>7.1f}  {d['category']}")
    tp, tt = sum(d["pages"] for d in ok), sum(d["approx_tokens"] for d in ok)
    print("-" * 96)
    print(f"{'TOTAL':<28}{tp:>6}{'':>9}{sum(d['chars'] for d in ok):>10}{tt:>9}")
    status = "dentro" if 150 <= tp <= 450 else "FUERA"
    print(f"Corpus: {len(ok)} documentos, {tp} páginas ({status} del objetivo 150-450), ~{tt:,} tokens")
    if failed:
        print("\n⚠ Documentos que hay que descargar A MANO (guárdalos como data/raw_pdfs/<doc_id>.pdf):")
        for d in failed:
            print(f"  - {d['doc_id']}: {d['title']}\n    {d['url']}\n    motivo: {d['error']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
