"""Thin orchestration layer: retrieval -> grounded generation.

``RAGPipeline`` is the single entry point used by the UI (and usable from a
script or future API). It does not change any backend behaviour; it only wires
the existing ``HybridRetriever`` and ``AnswerGenerator`` together.
"""

from __future__ import annotations

from app.config import Config, configure_logging, get_config
from app.generation.answer_generator import AnswerGenerator
from app.retrieval.hybrid_retriever import HybridRetriever

logger = configure_logging()


class RAGPipeline:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or get_config()
        self.retriever = HybridRetriever(self.cfg)
        self.generator = AnswerGenerator(self.cfg)
        self._loaded = False

    def load(self):
        """Load/build all indexes and models once."""
        self.retriever.load()
        self._loaded = True
        return self

    def answer(self, query: str) -> dict:
        """Retrieve evidence then generate a grounded, cited answer."""
        if not self._loaded:
            self.load()
        retrieval = self.retriever.retrieve(query)
        return self.generator.generate(retrieval)


if __name__ == "__main__":
    import json
    import sys

    q = " ".join(sys.argv[1:]) or "State Gauss's law"
    out = RAGPipeline().load().answer(q)
    print(json.dumps(
        {k: out[k] for k in ("query", "answer", "supported", "generator", "citations")},
        indent=2, ensure_ascii=False,
    ))
