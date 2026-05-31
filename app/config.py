"""Central, environment-driven configuration for the Hybrid RAG app.

All settings are read from environment variables (optionally loaded from a
`.env` file) with safe defaults, so the ingestion pipeline runs out of the box.
A single `Config` instance is exposed as `get_config()` and reused everywhere.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# Project root = parent of the `app/` package directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv

    # Load the project's .env explicitly so the key/config is found regardless
    # of the directory the app is launched from (e.g. `streamlit run`).
    load_dotenv(PROJECT_ROOT / ".env")
except Exception:  # python-dotenv is optional at runtime
    pass


def _resolve(path_str: str) -> Path:
    """Resolve a path string relative to the project root unless absolute."""
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _get_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Config:
    # Paths
    source_pdf: Path = field(
        default_factory=lambda: _resolve(
            os.getenv("SOURCE_PDF", "data/raw/NCERT-Class-12-Physics-Part-1.pdf")
        )
    )
    processed_dir: Path = field(
        default_factory=lambda: _resolve(os.getenv("PROCESSED_DIR", "data/processed"))
    )

    # Ingestion / chunking
    first_content_page: int = field(default_factory=lambda: _get_int("FIRST_CONTENT_PAGE", 5))
    chunk_size_words: int = field(default_factory=lambda: _get_int("CHUNK_SIZE_WORDS", 220))
    chunk_overlap_words: int = field(default_factory=lambda: _get_int("CHUNK_OVERLAP_WORDS", 40))
    min_chunk_words: int = field(default_factory=lambda: _get_int("MIN_CHUNK_WORDS", 25))

    # Embeddings (consumed from Phase 2)
    embedding_provider: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "sentence-transformers")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    openai_embedding_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )

    # Retrieval (consumed from Phase 2)
    vector_top_k: int = field(default_factory=lambda: _get_int("VECTOR_TOP_K", 8))
    keyword_top_k: int = field(default_factory=lambda: _get_int("KEYWORD_TOP_K", 8))
    graph_top_k: int = field(default_factory=lambda: _get_int("GRAPH_TOP_K", 8))
    final_top_k: int = field(default_factory=lambda: _get_int("FINAL_TOP_K", 6))
    rerank_enabled: bool = field(default_factory=lambda: _get_bool("RERANK_ENABLED", True))
    rerank_model: str = field(
        default_factory=lambda: os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )

    # LLM generation (consumed from Phase 3)
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini"))
    llm_temperature: float = field(default_factory=lambda: _get_float("LLM_TEMPERATURE", 0.0))

    # Grounding gate (consumed in Phase 3). A query is answered only if it shows
    # a grounding signal in the evidence; otherwise the app refuses. The gate
    # passes if ANY holds: lexical overlap > 0, a graph concept matched, or the
    # top vector similarity >= the floor below.
    answer_max_evidence: int = field(default_factory=lambda: _get_int("ANSWER_MAX_EVIDENCE", 5))
    grounding_min_vector_sim: float = field(
        default_factory=lambda: _get_float("GROUNDING_MIN_VECTOR_SIM", 0.35)
    )
    # Fraction of the query's content words that must appear in some evidence
    # chunk for the lexical clause of the grounding gate to pass.
    grounding_min_overlap_ratio: float = field(
        default_factory=lambda: _get_float("GROUNDING_MIN_OVERLAP_RATIO", 0.6)
    )

    # Logging
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())

    # Derived artifact locations
    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"

    @property
    def chapters_path(self) -> Path:
        return self.processed_dir / "chapters.json"

    @property
    def corpus_stats_path(self) -> Path:
        return self.processed_dir / "corpus_stats.json"

    @property
    def has_openai(self) -> bool:
        return bool(self.openai_api_key.strip())


@lru_cache(maxsize=1)
def get_config() -> Config:
    return Config()


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure root logging once and return the package logger.

    Logs are intentionally explicit so the retrieval/ingestion path can be
    narrated step by step during a live demo.
    """
    lvl = (level or get_config().log_level).upper()
    logging.basicConfig(
        level=getattr(logging, lvl, logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("hybrid_rag")
