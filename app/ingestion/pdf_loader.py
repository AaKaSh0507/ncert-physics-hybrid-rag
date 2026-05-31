"""Page-aware PDF loader.

Extracts text from the source PDF one page at a time using PyMuPDF, preserving
the 1-indexed PDF page number for every page. Front-matter pages (cover,
imprint) before ``first_content_page`` are skipped but still counted so that
reported page numbers always match the physical PDF.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF

from app.config import configure_logging, get_config

logger = configure_logging()


@dataclass
class Page:
    """A single extracted PDF page."""

    pdf_page: int                 # 1-indexed page number in the physical PDF
    text: str                     # normalised full-page text
    lines: list[str] = field(default_factory=list)  # non-empty stripped lines
    word_count: int = 0

    @property
    def is_empty(self) -> bool:
        return self.word_count == 0


_WS_RE = re.compile(r"[ \t]+")
_MULTINEWLINE_RE = re.compile(r"\n{3,}")


def _normalise(text: str) -> str:
    """Collapse runaway whitespace while keeping line structure intact.

    Line breaks carry meaning here (headings, equation refs), so we preserve
    single newlines and only squash horizontal whitespace and blank-line runs.
    """
    text = text.replace("\r", "\n")
    # Repair words split across line breaks by hyphenation: "electro-\nmagnetic".
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [_WS_RE.sub(" ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    return _MULTINEWLINE_RE.sub("\n\n", text).strip()


def load_pdf(pdf_path: str | Path | None = None) -> list[Page]:
    """Load the PDF and return a list of :class:`Page` for content pages.

    Front-matter pages (before ``first_content_page``) are dropped, but page
    numbering remains the true physical PDF page index.
    """
    cfg = get_config()
    path = Path(pdf_path) if pdf_path else cfg.source_pdf
    if not path.exists():
        raise FileNotFoundError(
            f"Source PDF not found at {path}. Place the NCERT Physics PDF there "
            f"or set SOURCE_PDF in your .env."
        )

    logger.info("Opening PDF: %s", path)
    doc = fitz.open(path)
    logger.info("PDF has %d physical pages", doc.page_count)

    pages: list[Page] = []
    skipped = 0
    for idx in range(doc.page_count):
        pdf_page = idx + 1
        if pdf_page < cfg.first_content_page:
            skipped += 1
            continue
        raw = doc[idx].get_text("text")
        norm = _normalise(raw)
        lines = [ln for ln in norm.split("\n") if ln.strip()]
        words = len(norm.split())
        pages.append(Page(pdf_page=pdf_page, text=norm, lines=lines, word_count=words))

    doc.close()
    empty = sum(1 for p in pages if p.is_empty)
    logger.info(
        "Loaded %d content pages (skipped %d front-matter, %d empty)",
        len(pages),
        skipped,
        empty,
    )
    return pages
