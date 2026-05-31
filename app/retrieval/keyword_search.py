"""Lexical retrieval with BM25 (rank_bm25).

The BM25 index is built in memory from ``chunks.jsonl`` at load time. The
corpus is small (well under 1k chunks) so construction is sub-second and needs
no persistence. BM25 complements the vector store by matching exact terms,
symbols and rare physics vocabulary that embeddings can blur together.
"""

from __future__ import annotations

import re
import time

from app.config import Config, configure_logging, get_config
from app.retrieval.corpus import load_chunks

logger = configure_logging()

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class KeywordSearch:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or get_config()
        self._bm25 = None
        self._ids: list[str] = []

    def load(self):
        from rank_bm25 import BM25Okapi

        chunks = load_chunks()
        t0 = time.perf_counter()
        self._ids = [c["chunk_id"] for c in chunks]
        corpus_tokens = [tokenize(c["text"]) for c in chunks]
        self._bm25 = BM25Okapi(corpus_tokens)
        logger.info(
            "Built BM25 index: %d docs in %.2fs", len(self._ids), time.perf_counter() - t0
        )
        return self

    # build() is an alias: BM25 is always (re)built in memory.
    build = load

    def query(self, query: str, k: int | None = None) -> list[tuple[str, float]]:
        if self._bm25 is None:
            self.load()
        k = k or self.cfg.keyword_top_k
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self._ids, scores), key=lambda x: x[1], reverse=True)
        # Drop zero-score docs (no shared terms) to keep diagnostics honest.
        return [(cid, round(float(s), 4)) for cid, s in ranked[:k] if s > 0]
