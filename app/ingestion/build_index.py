"""Ingestion entry point.

Runs the full Phase-1 ingestion pipeline against the source PDF:

    load_pdf -> extract_structure -> iter_segments -> chunk_segments

and persists the processed corpus to ``data/processed/``:

    chunks.jsonl        one JSON object per chunk (the retrieval corpus)
    chapters.json       chapter/section structure (input for the Phase-2 graph)
    corpus_stats.json   summary counts used for observability and the report

The vector, keyword and graph indexes are built in Phase 2 directly from
``chunks.jsonl``; this stage produces the clean, metadata-rich corpus they need.

Usage:
    python -m app.ingestion.build_index
    python -m app.ingestion.build_index --pdf data/raw/NCERT-Class-12-Physics-Part-1.pdf
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from app.config import configure_logging, get_config
from app.ingestion.chunker import Chunk, chunk_segments
from app.ingestion.metadata_extractor import extract_structure, iter_segments
from app.ingestion.pdf_loader import load_pdf

logger = configure_logging()


def _write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_stats(chunks: list[Chunk], structure, pages) -> dict:
    per_chapter = Counter(c.chapter_number for c in chunks)
    words = [c.word_count for c in chunks] or [0]
    with_formulas = sum(1 for c in chunks if c.detected_formulas)
    with_tables = sum(1 for c in chunks if c.has_table)
    return {
        "content_pages": len(pages),
        "page_range": [pages[0].pdf_page, pages[-1].pdf_page] if pages else [],
        "chapters": len(structure.chapters),
        "sections": len(structure.headings),
        "chunks": len(chunks),
        "chunks_per_chapter": {str(k): per_chapter[k] for k in sorted(per_chapter)},
        "words_per_chunk": {
            "min": min(words),
            "max": max(words),
            "avg": round(sum(words) / len(words), 1),
        },
        "chunks_with_formulas": with_formulas,
        "chunks_with_tables": with_tables,
    }


def run(pdf_path: str | None = None) -> dict:
    cfg = get_config()
    t0 = time.perf_counter()
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=== Phase 1 ingestion started ===")
    pages = load_pdf(pdf_path)

    structure = extract_structure(pages)
    segments = list(iter_segments(pages, structure))
    logger.info("Produced %d section-tagged page segments", len(segments))

    chunks = chunk_segments(segments, cfg)

    # Persist artifacts.
    _write_jsonl(cfg.chunks_path, (c.to_dict() for c in chunks))
    cfg.chapters_path.write_text(
        json.dumps(structure.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    stats = _build_stats(chunks, structure, pages)
    cfg.corpus_stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    elapsed = time.perf_counter() - t0
    logger.info("Wrote %s (%d chunks)", cfg.chunks_path, len(chunks))
    logger.info("Wrote %s (%d chapters)", cfg.chapters_path, len(structure.chapters))
    logger.info("Wrote %s", cfg.corpus_stats_path)
    logger.info("=== Phase 1 ingestion finished in %.2fs ===", elapsed)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the processed RAG corpus from the PDF.")
    parser.add_argument("--pdf", default=None, help="Path to source PDF (defaults to SOURCE_PDF).")
    parser.add_argument("--log-level", default=None, help="DEBUG / INFO / WARNING.")
    args = parser.parse_args()
    if args.log_level:
        configure_logging(args.log_level)
    stats = run(args.pdf)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
