"""Ingesta: PDFs -> texto limpio -> chunks por sección -> embeddings (CPU) -> índice FAISS.

Uso:
    python -m src.rag.ingest                                   # parámetros por defecto
    python -m src.rag.ingest --embedding-model BAAI/bge-m3     # otro modelo de embeddings
    python -m src.rag.ingest --chunk-tokens 450 --overlap-tokens 64

Salidas (todas deterministas para el mismo corpus y parámetros):
    data/processed/pages_clean.jsonl   texto limpio por página
    data/processed/chunks.jsonl        chunks con metadatos
    rag_index/index.faiss              IndexFlatIP sobre vectores L2-normalizados (coseno)
    rag_index/chunks_metadata.json     metadatos alineados con las filas del índice
    rag_index/rag_config.json          modelo, parámetros, hashes del corpus y estadísticas

Los tokens se cuentan con el tokenizador del modelo de embeddings Qwen3 (mismo vocabulario
que los LLM Qwen3 1.7B/4B/8B), así las longitudes de contexto coinciden con las del LLM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw_pdfs"
PROCESSED_DIR = ROOT / "data" / "processed"
INDEX_DIR = ROOT / "rag_index"
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"

# ---------------------------------------------------------------------------------------------
# 1. Extracción y limpieza
# ---------------------------------------------------------------------------------------------
BOILERPLATE_PATTERNS = [
    r"^BOLET[ÍI]N OFICIAL DEL ESTADO$",
    r"^LEGISLACI[ÓO]N CONSOLIDADA$",
    r"^P[áa]gina \d+$",
    r"^\d{1,3}$",                                   # número de página suelto
    r"^(?:[A-ZÁÉÍÓÚÑÜ|] ?){12,}.*$",                # cabeceras con letras espaciadas "C O L E C C I Ó N ..."
    r"^www\.proteccioncivil\.es$",
    r"^cve: BOE-[A-Z]-\d{4}-\d+",
    r"^Verificable en https?://www\.boe\.es",
]
BOILERPLATE_RE = [re.compile(p) for p in BOILERPLATE_PATTERNS]
MARGIN_FRAC = 0.08          # franja superior/inferior donde viven cabeceras y pies
REPEAT_FRAC = 0.30          # una línea que se repite en >=30% de páginas en el margen es cabecera/pie
NUMBERED_HEADING_RE = re.compile(
    r"^(?P<num>(?:\d{1,2}\.){1,5}\d{0,2}|ANEXO [IVXLC]+|Anexo [IVXLC]+|CAP[ÍI]TULO [IVXLC]+|Art[íi]culo \d+)"
    r"\.?\s+(?P<title>[A-ZÁÉÍÓÚÑ¿][^.\n]{2,120}?)(?:\.\s|\.$|$|(?=\s\d{1,2}\.\s+[A-ZÁÉÍÓÚÑ]))"
)
BULLET_RE = re.compile(r"^(?:[-–—•·▪●]|[a-z]\)|\d{1,2}\)|\d{1,2}\.\s|[ivx]+\))\s*")


def _norm_line(s: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", s)).strip()


def _is_boilerplate(line: str) -> bool:
    return any(r.match(line) for r in BOILERPLATE_RE)


@dataclass
class Line:
    text: str
    page: int            # 1-based
    size: float
    bold: bool
    block_lines: int = 1   # nº de líneas del bloque PyMuPDF al que pertenece


OCR_MIN_CHARS = 120   # una página con menos texto nativo útil que esto se intenta leer por OCR


def tesseract_available() -> bool:
    import shutil
    return shutil.which("tesseract") is not None


def ocr_page_blocks(page, dpi: int = 200, lang: str = "spa") -> list[str]:
    """OCR de una página (infografías vectoriales sin capa de texto) con el CLI de Tesseract.
    Devuelve bloques de texto (separados por línea en blanco en la salida de Tesseract)."""
    import subprocess
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        page.get_pixmap(dpi=dpi).save(tmp.name)
        out = subprocess.run(["tesseract", tmp.name, "-", "-l", lang, "--psm", "3"],
                             capture_output=True, text=True, check=False).stdout
    blocks = [re.sub(r"\s*\n\s*", " ", b).strip() for b in re.split(r"\n\s*\n", out)]
    return [b for b in blocks if len(re.findall(r"[A-Za-zÁÉÍÓÚáéíóúñÑ]", b)) >= 12]


def extract_lines(pdf_path: Path, ocr: bool = True) -> tuple[list[Line], int, list[int]]:
    """Lee el PDF con PyMuPDF y devuelve las líneas sin cabeceras, pies ni números de página.

    Si ocr=True y Tesseract está instalado, las páginas sin capa de texto útil (infografías)
    se leen por OCR. Devuelve también la lista de páginas (1-based) procesadas por OCR."""
    import pymupdf

    pages_lines: list[list[tuple[str, float, bool, float, float, int]]] = []
    with pymupdf.open(pdf_path) as pdf:
        n_pages = pdf.page_count
        for page in pdf:
            h = page.rect.height
            out = []
            d = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
            for block in d["blocks"]:
                if block.get("type") != 0:
                    continue
                nb = sum(1 for x in block["lines"] if "".join(s["text"] for s in x["spans"]).strip())
                for ln in block["lines"]:
                    spans = [s for s in ln["spans"] if s["text"].strip()]
                    if not spans:
                        continue
                    text = "".join(s["text"] for s in ln["spans"]).strip()
                    # guion blando: al final de línea actúa como guion de corte; en medio se elimina
                    text = re.sub(r"\xad\s*$", "-", text)
                    text = re.sub(r"\xad\s*", "", text)
                    text = re.sub(r"(?:Â[\s\xa0]*)+", "• ", text).replace("\xa0", " ")  # viñetas mal codificadas
                    size = max(s["size"] for s in spans)
                    bold = all(("Bold" in s["font"]) or (s["flags"] & 16) for s in spans)
                    y0, y1 = ln["bbox"][1], ln["bbox"][3]
                    out.append((text, size, bold, y0 / h, y1 / h, nb))
            pages_lines.append(out)

    # Cabeceras/pies repetidos: misma línea normalizada en el margen de muchas páginas.
    margin_counts: Counter[str] = Counter()
    for pl in pages_lines:
        seen = {_norm_line(t) for t, _, _, y0, y1, _ in pl if y0 < MARGIN_FRAC or y1 > 1 - MARGIN_FRAC}
        margin_counts.update(seen)
    min_rep = max(3, int(REPEAT_FRAC * n_pages))
    repeated = {k for k, c in margin_counts.items() if c >= min_rep and k}

    lines: list[Line] = []
    ocr_pages: list[int] = []
    do_ocr = ocr and tesseract_available()
    pdf = pymupdf.open(pdf_path) if do_ocr else None
    for pno, pl in enumerate(pages_lines, start=1):
        page_lines = []
        for text, size, bold, y0, y1, nb in pl:
            in_margin = y0 < MARGIN_FRAC or y1 > 1 - MARGIN_FRAC
            if _is_boilerplate(text) or (in_margin and _norm_line(text) in repeated):
                continue
            page_lines.append(Line(text=unicodedata.normalize("NFC", text), page=pno, size=size, bold=bold,
                                   block_lines=nb))
        if do_ocr and sum(len(l.text) for l in page_lines) < OCR_MIN_CHARS:
            blocks = [b for b in ocr_page_blocks(pdf[pno - 1])
                      if not _is_boilerplate(b) and _norm_line(b) not in repeated
                      and not re.match(r"^(?:[A-ZÁÉÍÓÚÑÜ]+ ){2,}.*\|", b)]   # pie "COLECCIÓN ... | GUÍA ..."
            if sum(len(b) for b in blocks) >= OCR_MIN_CHARS:
                ocr_pages.append(pno)
                # size=-1 -> nunca se interpreta como encabezado; cada bloque OCR acaba en punto
                page_lines = [Line(text=unicodedata.normalize("NFC", b if _ends_sentence(b) else b + "."),
                                   page=pno, size=-1, bold=False, block_lines=99) for b in blocks]
        lines.extend(page_lines)
    if pdf is not None:
        pdf.close()
    return lines, n_pages, ocr_pages


@dataclass
class Paragraph:
    text: str
    page_start: int
    page_end: int
    section: str
    is_heading: bool = False


def _ends_sentence(s: str) -> bool:
    return bool(re.search(r"[.:;!?»)]$", s))


def lines_to_paragraphs(lines: list[Line], doc_title: str, numbered_headings: bool = True) -> list[Paragraph]:
    """Une líneas rotas en párrafos, repara guiones de fin de línea y detecta secciones.

    numbered_headings=True (textos BOE): "5.1.3 Título." abre sección.
    En las guías ilustradas las secciones se detectan por tamaño de letra."""
    if not lines:
        return []
    size_chars: Counter[float] = Counter()
    for l in lines:
        size_chars[round(l.size, 1)] += len(l.text)
    body_size = size_chars.most_common(1)[0][0]    # tamaño de letra con más texto = cuerpo
    paragraphs: list[Paragraph] = []
    section = doc_title
    buf: list[str] = []
    p_start = p_end = lines[0].page

    def flush():
        nonlocal buf
        if buf:
            txt = re.sub(r"\s+", " ", " ".join(buf)).strip()
            if txt:
                paragraphs.append(Paragraph(txt, p_start, p_end, section))
        buf = []

    i = 0
    while i < len(lines):
        ln = lines[i]
        t = ln.text
        # Encabezado tipográfico (guías): letra grande o negrita, línea corta.
        is_typo_heading = not numbered_headings and ln.size >= body_size * 1.15 and len(t) <= 90 \
            and ln.block_lines <= 3 \
            and not BULLET_RE.match(t) and not t.endswith(",") and re.search(r"[A-Za-zÁÉÍÓÚáéíóúñÑ]{3}", t)
        m = NUMBERED_HEADING_RE.match(t) if numbered_headings else None
        if is_typo_heading:
            flush()
            # encabezados multilínea con el mismo tamaño
            parts = [t]
            while i + 1 < len(lines) and abs(lines[i + 1].size - ln.size) < 0.3 \
                    and lines[i + 1].page == ln.page and len(" ".join(parts)) < 120 \
                    and not _ends_sentence(parts[-1]):
                i += 1
                parts.append(lines[i].text)
            section = re.sub(r"\s+", " ", " ".join(parts)).strip(" .:")
            paragraphs.append(Paragraph(section, ln.page, lines[i].page, section, is_heading=True))
            p_start = p_end = lines[min(i + 1, len(lines) - 1)].page
            i += 1
            continue
        if m and (not buf or _ends_sentence(buf[-1])):
            flush()
            section = f"{m.group('num')} {m.group('title').strip()}".strip()
            p_start = p_end = ln.page
        elif BULLET_RE.match(t) and buf and _ends_sentence(buf[-1]):
            flush()
            p_start = p_end = ln.page
        if not buf:
            p_start = ln.page
        # Guion de corte de palabra al final de línea: "Mi-" + "nisterio".
        if buf and re.search(r"[A-Za-záéíóúñ]-$", buf[-1]) and re.match(r"^[a-záéíóúñ]", t):
            buf[-1] = buf[-1][:-1] + t
        else:
            buf.append(t)
        p_end = ln.page
        # Fin de párrafo: línea que termina en punto y la siguiente empieza en mayúscula/viñeta.
        nxt = lines[i + 1].text if i + 1 < len(lines) else ""
        if _ends_sentence(t) and (not nxt or re.match(r"^[A-ZÁÉÍÓÚÑ¿¡\d–—•-]", nxt)) and len(" ".join(buf)) > 200:
            flush()
        i += 1
    flush()
    return paragraphs


# ---------------------------------------------------------------------------------------------
# 2. Chunking por documento y sección
# ---------------------------------------------------------------------------------------------
@dataclass
class Chunk:
    doc_id: str
    doc_title: str
    section: str
    chunk_id: int                 # posición del chunk dentro del documento (orden de lectura)
    uid: str                      # "<doc_id>::<chunk_id:04d>" (único en el corpus)
    page_start: int
    page_end: int
    text: str
    n_tokens: int = 0
    sections: list[str] = field(default_factory=list)
    has_ocr: bool = False         # contiene texto leído por OCR (infografías de las guías)


class TokenCounter:
    def __init__(self, name_or_path: str | None, local_files_only: bool = False):
        self.tok = None
        if name_or_path:
            try:
                from transformers import AutoTokenizer
                self.tok = AutoTokenizer.from_pretrained(name_or_path, local_files_only=local_files_only)
            except Exception as e:  # noqa: BLE001
                print(f"[aviso] tokenizador no disponible ({e}); uso aproximación 4 chars/token")
        self.name = name_or_path if self.tok else "approx-4-chars"

    def __call__(self, text: str) -> int:
        if self.tok is None:
            return max(1, len(text) // 4)
        return len(self.tok(text, add_special_tokens=False)["input_ids"])


_SENT_SPLIT = re.compile(r"(?<=[.;:!?])\s+(?=[A-ZÁÉÍÓÚÑ¿¡\d(–—-])")


def _split_long(text: str, max_tokens: int, count) -> list[str]:
    """Divide un párrafo demasiado largo por frases (y por palabras si hace falta)."""
    if count(text) <= max_tokens:
        return [text]
    out, cur = [], ""
    for sent in _SENT_SPLIT.split(text):
        cand = f"{cur} {sent}".strip()
        if cur and count(cand) > max_tokens:
            out.append(cur)
            cur = sent
        else:
            cur = cand
    if cur:
        out.append(cur)
    final = []
    for piece in out:
        if count(piece) <= max_tokens:
            final.append(piece)
            continue
        words, cur = piece.split(), []
        for w in words:
            cur.append(w)
            if count(" ".join(cur)) >= max_tokens:
                final.append(" ".join(cur))
                cur = []
        if cur:
            final.append(" ".join(cur))
    return final


def _tail_overlap(texts: list[str], overlap_tokens: int, count) -> str:
    """Últimas frases del chunk anterior hasta ~overlap_tokens (para el solapamiento)."""
    if overlap_tokens <= 0 or not texts:
        return ""
    sents = _SENT_SPLIT.split(" ".join(texts))
    acc: list[str] = []
    for s in reversed(sents):
        cand = " ".join([s] + acc)
        if count(cand) > overlap_tokens:
            if not acc:  # frase más larga que el overlap: recorta por palabras
                words = s.split()
                while words and count(" ".join(words)) > overlap_tokens:
                    words = words[1:]
                acc = [" ".join(words)] if words else []
            break
        acc.insert(0, s)
    return " ".join(acc).strip()


def chunk_document(doc_id: str, doc_title: str, paragraphs: list[Paragraph], count,
                   chunk_tokens: int = 450, overlap_tokens: int = 64, min_tokens: int = 250) -> list[Chunk]:
    """Agrupa párrafos consecutivos en chunks de ~chunk_tokens sin cruzar de sección,
    salvo para absorber secciones muy pequeñas (< min_tokens) en el chunk siguiente."""
    units: list[Paragraph] = []
    pending_heading = ""
    for p in paragraphs:
        if p.is_heading:  # el título se conserva como primera línea del siguiente párrafo
            pending_heading = (pending_heading + " " + p.text).strip() if pending_heading else p.text
            continue
        if pending_heading.endswith("-") and p.text[:1].islower():
            text = pending_heading[:-1] + p.text          # palabra partida entre título y cuerpo
        else:
            text = f"{pending_heading}\n{p.text}" if pending_heading else p.text
        pending_heading = ""
        for piece in _split_long(text, chunk_tokens - overlap_tokens, count):
            units.append(Paragraph(piece, p.page_start, p.page_end, p.section))

    chunks: list[Chunk] = []
    cur: list[Paragraph] = []
    cur_tokens = 0
    overlap_prefix = ""

    def emit():
        nonlocal cur, cur_tokens, overlap_prefix
        if not cur:
            return
        body = [u.text for u in cur]
        text = (overlap_prefix + "\n" if overlap_prefix else "") + "\n".join(body)
        secs = list(dict.fromkeys(u.section for u in cur))
        cid = len(chunks)
        by_sec = cur_tokens_by_section(cur)
        main_sec = max(secs, key=lambda s: (by_sec[s], -secs.index(s)))  # sección dominante del chunk
        chunks.append(Chunk(doc_id, doc_title, main_sec, cid, f"{doc_id}::{cid:04d}",
                            min(u.page_start for u in cur), max(u.page_end for u in cur), text,
                            count(text), secs))
        overlap_prefix = _tail_overlap(body, overlap_tokens, count)
        cur, cur_tokens = [], 0

    def cur_tokens_by_section(units_):
        c: Counter[str] = Counter()
        for u in units_:
            c[u.section] += count(u.text)
        return c

    for u in units:
        t = count(u.text)
        section_change = cur and u.section != cur[-1].section
        if section_change and cur_tokens >= min_tokens:
            emit()
            overlap_prefix = ""          # no arrastrar texto de otra sección
        elif cur and cur_tokens + t > chunk_tokens - (count(overlap_prefix) if overlap_prefix else 0):
            emit()
        cur.append(u)
        cur_tokens += t
    emit()
    return chunks


# ---------------------------------------------------------------------------------------------
# 3. Embeddings (CPU) e índice FAISS
# ---------------------------------------------------------------------------------------------
def load_embedder(name_or_path: str, local_files_only: bool = False):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name_or_path, device="cpu", local_files_only=local_files_only,
                                trust_remote_code=False)
    return model.float()  # fp32 en CPU: más rápido que bf16 en CPU y reproducible entre máquinas


def embed_passages(model, texts: list[str], batch_size: int = 8):
    import numpy as np

    vecs = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=True)
    return np.ascontiguousarray(vecs, dtype="float32")


def build_faiss(vecs):
    import faiss

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_catalog(raw_dir: Path) -> list[dict]:
    manifest = raw_dir / "manifest.json"
    if manifest.exists():
        docs = json.loads(manifest.read_text(encoding="utf-8"))["documents"]
        return [d for d in docs if (raw_dir / f"{d['doc_id']}.pdf").exists()]
    # Sin manifest: usar los PDFs presentes con el catálogo de download_docs si coincide el nombre.
    from .download_docs import CATALOG
    by_id = {d.doc_id: asdict(d) for d in CATALOG}
    return [by_id.get(p.stem, {"doc_id": p.stem, "title": p.stem.replace("_", " "), "category": "otro",
                                "source": "manual", "url": ""}) for p in sorted(raw_dir.glob("*.pdf"))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    ap.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    ap.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL,
                    help="nombre HF o ruta local (p. ej. BAAI/bge-m3 o /content/drive/.../Qwen3-Embedding-0.6B)")
    ap.add_argument("--chunk-tokens", type=int, default=450)
    ap.add_argument("--overlap-tokens", type=int, default=64)
    ap.add_argument("--min-tokens", type=int, default=250,
                    help="una sección más corta se une al chunk siguiente")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--local-files-only", action="store_true", help="no tocar la red (modelo ya en caché)")
    ap.add_argument("--no-ocr", action="store_true",
                    help="no aplicar OCR (Tesseract) a las infografías de las guías sin capa de texto")
    ap.add_argument("--skip-embeddings", action="store_true", help="solo limpieza y chunking")
    args = ap.parse_args(argv)

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.index_dir.mkdir(parents=True, exist_ok=True)
    docs = load_catalog(args.raw_dir)
    if not docs:
        print(f"No hay PDFs en {args.raw_dir}. Ejecuta antes: python -m src.rag.download_docs")
        return 1

    t0 = time.perf_counter()
    count = TokenCounter(args.embedding_model, args.local_files_only)
    all_chunks: list[Chunk] = []
    pages_out = []
    ocr_report: dict[str, list[int]] = {}
    print(f"{'doc_id':<28}{'págs':>6}{'párrafos':>10}{'chunks':>8}{'tokens':>9}")
    for d in sorted(docs, key=lambda x: x["doc_id"]):
        pdf = args.raw_dir / f"{d['doc_id']}.pdf"
        # OCR solo en guías ilustradas (en los planes BOE las páginas sin texto son organigramas)
        use_ocr = not args.no_ocr and d.get("category") == "guia_ciudadano"
        lines, n_pages, ocr_pages = extract_lines(pdf, ocr=use_ocr)
        ocr_report[d["doc_id"]] = ocr_pages
        paras = lines_to_paragraphs(lines, d["title"], numbered_headings=d.get("category") == "plan_estatal")
        for pno in range(1, n_pages + 1):
            txt = "\n".join(p.text for p in paras if p.page_start == pno)
            pages_out.append({"doc_id": d["doc_id"], "page": pno, "text": txt})
        chunks = chunk_document(d["doc_id"], d["title"], paras, count,
                                args.chunk_tokens, args.overlap_tokens, args.min_tokens)
        for c in chunks:
            c.has_ocr = any(c.page_start <= pg <= c.page_end for pg in ocr_pages)
        all_chunks.extend(chunks)
        print(f"{d['doc_id']:<28}{n_pages:>6}{len(paras):>10}{len(chunks):>8}{sum(c.n_tokens for c in chunks):>9}"
              + (f"   OCR págs {ocr_pages}" if ocr_pages else ""))

    with (args.processed_dir / "pages_clean.jsonl").open("w", encoding="utf-8") as f:
        for p in pages_out:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    meta = [asdict(c) for c in all_chunks]
    with (args.processed_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    toks = [c.n_tokens for c in all_chunks]
    print(f"Total: {len(all_chunks)} chunks · tokens/chunk media={statistics.mean(toks):.0f} "
          f"mín={min(toks)} máx={max(toks)} · {time.perf_counter() - t0:.1f}s")

    config = {
        "embedding_model": args.embedding_model,
        "embedding_device": "cpu",
        "normalize_embeddings": True,
        "faiss_index": "IndexFlatIP",
        "similarity": "cosine (inner product on L2-normalized vectors)",
        "token_counter": count.name,
        "chunking": {"chunk_tokens": args.chunk_tokens, "overlap_tokens": args.overlap_tokens,
                     "min_tokens": args.min_tokens, "boundary": "section"},
        "n_chunks": len(all_chunks),
        "ocr_pages": {k: v for k, v in ocr_report.items() if v},
        "documents": [{"doc_id": d["doc_id"], "title": d["title"], "category": d.get("category"),
                       "source": d.get("source"), "url": d.get("url"),
                       "sha256": sha256(args.raw_dir / f"{d['doc_id']}.pdf"),
                       "n_chunks": sum(1 for c in all_chunks if c.doc_id == d["doc_id"])}
                      for d in sorted(docs, key=lambda x: x["doc_id"])],
        "chunk_tokens_stats": {"mean": round(statistics.mean(toks), 1), "min": min(toks), "max": max(toks),
                               "total": sum(toks)},
    }
    if args.skip_embeddings:
        (args.index_dir / "chunks_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                                            encoding="utf-8")
        print("--skip-embeddings: no se construye el índice")
        return 0

    import faiss

    t1 = time.perf_counter()
    model = load_embedder(args.embedding_model, args.local_files_only)
    # Se indexa el texto con su contexto de documento/sección para mejorar la recuperación.
    passages = [f"{c.doc_title} — {c.section}\n{c.text}" for c in all_chunks]
    vecs = embed_passages(model, passages, args.batch_size)
    index = build_faiss(vecs)
    faiss.write_index(index, str(args.index_dir / "index.faiss"))
    (args.index_dir / "chunks_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                                        encoding="utf-8")
    config.update({
        "embedding_dim": int(vecs.shape[1]),
        "query_prompt_name": "query" if "query" in (getattr(model, "prompts", {}) or {}) else None,
        "passage_template": "{doc_title} — {section}\n{text}",
        "embedding_seconds_cpu": round(time.perf_counter() - t1, 1),
        "index_sha256": sha256(args.index_dir / "index.faiss"),
    })
    (args.index_dir / "rag_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
    print(f"Índice FAISS: {index.ntotal} vectores × {vecs.shape[1]} dims · embeddings en CPU "
          f"{config['embedding_seconds_cpu']}s → {args.index_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
