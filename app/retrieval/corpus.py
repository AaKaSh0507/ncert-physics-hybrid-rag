"""Shared access to the processed chunk corpus produced by Phase-1 ingestion.

All retrieval backends return lightweight ``(chunk_id, score)`` results; the
full chunk text and metadata are enriched from the master corpus loaded here,
so each backend stays small and there is a single source of truth.
"""

from __future__ import annotations

import json
from functools import lru_cache

from app.config import configure_logging, get_config

logger = configure_logging()


@lru_cache(maxsize=1)
def load_chunks() -> list[dict]:
    """Load all chunks from ``data/processed/chunks.jsonl`` (cached)."""
    cfg = get_config()
    if not cfg.chunks_path.exists():
        raise FileNotFoundError(
            f"{cfg.chunks_path} not found. Run `python -m app.ingestion.build_index` first."
        )
    rows = [json.loads(line) for line in cfg.chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    logger.info("Loaded %d chunks from %s", len(rows), cfg.chunks_path)
    return rows


@lru_cache(maxsize=1)
def chunk_index() -> dict[str, dict]:
    """Map chunk_id -> chunk dict."""
    return {c["chunk_id"]: c for c in load_chunks()}


def get_chunk(chunk_id: str) -> dict | None:
    return chunk_index().get(chunk_id)
