"""Hybrid retriever: vector + BM25 + graph, fused with RRF and reranked.

Flow per query:
    1. Run the three retrievers independently (semantic, lexical, graph).
    2. Fuse their ranked lists with Reciprocal Rank Fusion (RRF), which needs
       only rank positions and so combines incomparable score scales cleanly.
    3. Deduplicate by chunk_id, recording which sources contributed.
    4. Enrich candidates with full text + metadata from the master corpus.
    5. Rerank the fused candidates with a cross-encoder (fallback: fused order).
    6. Return the top evidence plus retrieval diagnostics (hit counts + latency).
"""

from __future__ import annotations

import time

from app.config import Config, configure_logging, get_config
from app.retrieval.corpus import get_chunk
from app.retrieval.graph_store import GraphStore
from app.retrieval.keyword_search import KeywordSearch
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore

logger = configure_logging()

_RRF_K = 60  # standard RRF dampening constant


class HybridRetriever:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or get_config()
        self.vector = VectorStore(self.cfg)
        self.keyword = KeywordSearch(self.cfg)
        self.graph = GraphStore(self.cfg)
        self.reranker = Reranker(self.cfg)
        self._loaded = False

    def build_all(self):
        """Build every index from the processed corpus (one-time setup)."""
        logger.info("=== Building all retrieval indexes ===")
        self.vector.load(build_if_empty=True)
        self.keyword.build()
        self.graph.build()
        self.reranker.load()
        self._loaded = True
        return self

    def load(self):
        """Load all backends, building any that are missing."""
        self.vector.load(build_if_empty=True)
        self.keyword.load()
        self.graph.load(build_if_missing=True)
        self.reranker.load()
        self._loaded = True
        return self

    @staticmethod
    def _rrf(ranked_ids: list[str]) -> dict[str, float]:
        return {cid: 1.0 / (_RRF_K + rank) for rank, cid in enumerate(ranked_ids, start=1)}

    def retrieve(self, query: str) -> dict:
        if not self._loaded:
            self.load()

        timings: dict[str, float] = {}

        t = time.perf_counter()
        vec = self.vector.query(query, self.cfg.vector_top_k)
        timings["vector_ms"] = round((time.perf_counter() - t) * 1000, 1)

        t = time.perf_counter()
        kw = self.keyword.query(query, self.cfg.keyword_top_k)
        timings["keyword_ms"] = round((time.perf_counter() - t) * 1000, 1)

        t = time.perf_counter()
        gr = self.graph.query(query, self.cfg.graph_top_k)
        timings["graph_ms"] = round((time.perf_counter() - t) * 1000, 1)

        # --- fusion ---------------------------------------------------------
        t = time.perf_counter()
        vec_rrf = self._rrf([c for c, _ in vec])
        kw_rrf = self._rrf([c for c, _ in kw])
        gr_rrf = self._rrf([c for c, _ in gr])

        vec_scores = dict(vec)
        kw_scores = dict(kw)
        gr_scores = dict(gr)

        candidates: dict[str, dict] = {}
        for cid in set(vec_rrf) | set(kw_rrf) | set(gr_rrf):
            fused = vec_rrf.get(cid, 0) + kw_rrf.get(cid, 0) + gr_rrf.get(cid, 0)
            sources = {}
            if cid in vec_scores:
                sources["vector"] = vec_scores[cid]
            if cid in kw_scores:
                sources["keyword"] = kw_scores[cid]
            if cid in gr_scores:
                sources["graph"] = gr_scores[cid]
            candidates[cid] = {"chunk_id": cid, "fused_score": round(fused, 6), "sources": sources}

        # enrich with corpus text + metadata
        enriched: list[dict] = []
        for cid, cand in candidates.items():
            chunk = get_chunk(cid)
            if not chunk:
                continue
            cand.update(
                {
                    "text": chunk["text"],
                    "pdf_page": chunk["pdf_page"],
                    "chapter_number": chunk["chapter_number"],
                    "chapter_title": chunk["chapter_title"],
                    "section_number": chunk["section_number"],
                    "section_title": chunk["section_title"],
                    "detected_formulas": chunk.get("detected_formulas", []),
                    "has_table": chunk.get("has_table", False),
                }
            )
            enriched.append(cand)
        timings["fuse_ms"] = round((time.perf_counter() - t) * 1000, 1)

        # --- rerank (cap candidates passed to the cross-encoder) -----------
        t = time.perf_counter()
        enriched.sort(key=lambda c: c["fused_score"], reverse=True)
        pool = enriched[: max(self.cfg.final_top_k * 3, 15)]
        evidence = self.reranker.rerank(query, pool, self.cfg.final_top_k)
        timings["rerank_ms"] = round((time.perf_counter() - t) * 1000, 1)
        for rank, ev in enumerate(evidence, start=1):
            ev["rank"] = rank

        timings["total_ms"] = round(sum(timings.values()), 1)
        diagnostics = {
            "vector_hits": len(vec),
            "keyword_hits": len(kw),
            "graph_hits": len(gr),
            "graph_matched_concepts": self.graph.last_matched_concepts,
            "fused_candidates": len(enriched),
            "returned": len(evidence),
            "reranker_active": self.reranker.active,
            "latency_ms": timings,
        }
        logger.info(
            "Retrieve(%r): vec=%d kw=%d graph=%d -> %d candidates -> %d evidence (%.1fms)",
            query, len(vec), len(kw), len(gr), len(enriched), len(evidence),
            timings["total_ms"],
        )
        return {"query": query, "evidence": evidence, "diagnostics": diagnostics}


if __name__ == "__main__":
    import json
    import sys

    q = " ".join(sys.argv[1:]) or "State Gauss's law and its applications"
    retriever = HybridRetriever().load()
    result = retriever.retrieve(q)
    # compact view
    print(json.dumps(result["diagnostics"], indent=2))
    for ev in result["evidence"]:
        print(f"\n#{ev['rank']} {ev['chunk_id']} p{ev['pdf_page']} "
              f"[{ev['section_number']} {ev['section_title']}] "
              f"sources={list(ev['sources'])} fused={ev['fused_score']} rerank={ev['rerank_score']}")
        print("   " + ev["text"][:160] + "...")
