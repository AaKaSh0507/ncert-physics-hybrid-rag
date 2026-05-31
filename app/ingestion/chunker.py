"""Section-aware, page-aware, overlap-aware chunking.

Chunks are produced from the section-tagged segments emitted by
``metadata_extractor.iter_segments``. The strategy, in priority order:

  1. Section-aware  - a chunk never crosses a section boundary (segments are
     already split at headings), so every chunk has one chapter/section.
  2. Page-aware     - a chunk never crosses a page boundary, so its cited page
     number is exact.
  3. Overlap-aware  - long segments are split into fixed word windows with a
     configurable overlap to preserve context across chunk edges.

Each chunk carries: chunk_id, pdf_page, chapter (number + title), section
(number + title), text, detected_formulas, has_table, and word_count.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from app.config import Config, configure_logging, get_config
from app.ingestion.metadata_extractor import Segment, detect_formulas, has_table

logger = configure_logging()


@dataclass
class Chunk:
    chunk_id: str
    pdf_page: int
    chapter_number: int
    chapter_title: str
    section_number: str
    section_title: str
    text: str
    detected_formulas: list[str] = field(default_factory=list)
    has_table: bool = False
    word_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _windows(words: list[str], size: int, overlap: int) -> list[list[str]]:
    """Sliding word windows with overlap. ``overlap`` < ``size`` guaranteed."""
    if len(words) <= size:
        return [words]
    step = max(1, size - overlap)
    out: list[list[str]] = []
    for start in range(0, len(words), step):
        window = words[start : start + size]
        out.append(window)
        if start + size >= len(words):
            break
    return out


def chunk_segments(segments, cfg: Config | None = None) -> list[Chunk]:
    cfg = cfg or get_config()
    size = cfg.chunk_size_words
    overlap = min(cfg.chunk_overlap_words, max(0, size - 1))
    min_words = cfg.min_chunk_words

    chunks: list[Chunk] = []
    counter = 0
    discarded = 0
    merged = 0

    for seg in segments:
        words = seg.text.split()
        if not words:
            continue
        for window in _windows(words, size, overlap):
            text = " ".join(window).strip()
            wc = len(window)

            if wc < min_words:
                # Try to fold tiny fragments into the previous chunk when it
                # belongs to the same page and section; otherwise discard.
                if chunks and chunks[-1].pdf_page == seg.pdf_page \
                        and chunks[-1].section_number == seg.section_number:
                    prev = chunks[-1]
                    prev.text = (prev.text + " " + text).strip()
                    prev.word_count = len(prev.text.split())
                    prev.detected_formulas = detect_formulas(prev.text)
                    prev.has_table = has_table(prev.text)
                    merged += 1
                else:
                    discarded += 1
                continue

            counter += 1
            chunks.append(
                Chunk(
                    chunk_id=f"chunk-{counter:05d}",
                    pdf_page=seg.pdf_page,
                    chapter_number=seg.chapter_number,
                    chapter_title=seg.chapter_title,
                    section_number=seg.section_number,
                    section_title=seg.section_title,
                    text=text,
                    detected_formulas=detect_formulas(text),
                    has_table=has_table(text),
                    word_count=wc,
                )
            )

    logger.info(
        "Chunking complete: %d chunks (merged %d tiny fragments, discarded %d)",
        len(chunks),
        merged,
        discarded,
    )
    return chunks
