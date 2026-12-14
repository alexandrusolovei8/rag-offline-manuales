"""P1 · Ingesta de manuales.

- PDF: PyMuPDF página a página. TODO(P1): extraer tablas (pdfplumber / camelot) y
  convertirlas a texto "clave: valor" para no perder las especificaciones.
- Markdown sintético (data/sample): las páginas se marcan con '## Página N'.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ragcar.schema import Page

PAGE_RE = re.compile(r"^##\s*P[áa]gina\s+(\d+)\s*$", re.MULTILINE)


def load_markdown(path: Path) -> list[Page]:
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    parts = PAGE_RE.split(text)
    pages: list[Page] = []
    # parts = [preambulo, n1, texto1, n2, texto2, ...]
    for i in range(1, len(parts) - 1, 2):
        body = " ".join(parts[i + 1].split())
        if body:
            pages.append(Page(doc_id=path.stem, page=int(parts[i]), text=body))
    return pages


def load_pdf(path: Path) -> list[Page]:
    try:
        import fitz  # PyMuPDF
    except ImportError as e:  # pragma: no cover
        raise ImportError("Instala las dependencias de datos: pip install -e '.[data]'") from e
    pages: list[Page] = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = " ".join(page.get_text("text").split())
            # TODO(P1): extraer tablas de esta página y añadirlas como texto estructurado.
            if text:
                pages.append(Page(doc_id=path.stem, page=i, text=text))
    return pages


def load_dir(directory: Path) -> list[Page]:
    pages: list[Page] = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() == ".pdf":
            pages += load_pdf(path)
        elif path.suffix.lower() == ".md" and path.name.lower() != "readme.md":
            pages += load_markdown(path)
    return pages


def save_pages(pages: list[Page], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p.__dict__, ensure_ascii=False) + "\n")


def read_pages(path: Path) -> list[Page]:
    with open(path, encoding="utf-8") as f:
        return [Page(**json.loads(line)) for line in f if line.strip()]
