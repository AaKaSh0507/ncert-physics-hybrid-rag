"""Cross-encoder reranking with a graceful fusion fallback.

A cross-encoder (``ms-marco-MiniLM-L-6-v2`` by default) scores each
(query, chunk) pair jointly, which is far more precise than the first-stage
retrieval scores. If reranking is disabled in config or the model cannot be
loaded, the candidates are returned in their fused order unchanged so the
pipeline never breaks during a live demo.
"""

from __future__ import annotations

import time

from app.config import Config, configure_logging, get_config

logger = configure_logging()


class Reranker:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or get_config()
        self._model = None
        self._available = self.cfg.rerank_enabled

    def load(self):
        if not self.cfg.rerank_enabled:
            logger.info("Reranking disabled -> using fusion order")
            self._available = False
            return self
        try:
            from sentence_transformers import CrossEncoder

            logger.info("Loading reranker: %s", self.cfg.rerank_model)
            self._model = CrossEncoder(self.cfg.rerank_model)
            self._available = True
        except Exception as exc:  # missing weights/offline -> fall back, don't crash
            logger.warning("Reranker unavailable (%s) -> using fusion order", exc)
            self._available = False
        return self

    @property
    def active(self) -> bool:
        return self._available and self._model is not None

    def rerank(self, query: str, candidates: list[dict], top_k: int | None = None) -> list[dict]:
        """Return candidates ordered by relevance, annotated with a score.

        ``candidates`` are dicts carrying at least ``text`` and ``fused_score``.
        """
        top_k = top_k or self.cfg.final_top_k
        if not candidates:
            return []
        if not self.active:
            ordered = sorted(candidates, key=lambda c: c["fused_score"], reverse=True)
            for c in ordered:
                c["rerank_score"] = None
            return ordered[:top_k]

        t0 = time.perf_counter()
        pairs = [(query, c["text"]) for c in candidates]
        scores = self._model.predict(pairs)
        for c, s in zip(candidates, scores):
            c["rerank_score"] = round(float(s), 4)
        ordered = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
        logger.info(
            "Reranked %d candidates in %.3fs", len(candidates), time.perf_counter() - t0
        )
        return ordered[:top_k]
