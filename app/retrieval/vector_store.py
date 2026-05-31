"""Semantic retrieval backed by ChromaDB.

Embeddings are produced by SentenceTransformers by default (local, free) or by
OpenAI when ``EMBEDDING_PROVIDER=openai``. The collection is persisted under
``data/processed/chroma`` and rebuilt automatically if empty, so the first run
indexes the corpus and later runs load instantly.
"""

from __future__ import annotations

import time

from app.config import Config, configure_logging, get_config
from app.retrieval.corpus import load_chunks

logger = configure_logging()

_COLLECTION = "ncert_physics"


class Embedder:
    """Pluggable text embedder selected by configuration."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.provider = cfg.embedding_provider
        self._st_model = None
        self._openai = None
        if self.provider == "sentence-transformers":
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", cfg.embedding_model)
            self._st_model = SentenceTransformer(cfg.embedding_model)
        elif self.provider == "openai":
            from openai import OpenAI

            self._openai = OpenAI(api_key=cfg.openai_api_key, base_url=cfg.openai_base_url)
        else:
            raise ValueError(f"Unknown EMBEDDING_PROVIDER: {self.provider}")

    def encode(self, texts: list[str]) -> list[list[float]]:
        if self._st_model is not None:
            vecs = self._st_model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            )
            return [v.tolist() for v in vecs]
        resp = self._openai.embeddings.create(model=self.cfg.openai_embedding_model, input=texts)
        return [d.embedding for d in resp.data]


class VectorStore:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or get_config()
        self._client = None
        self._collection = None
        self._embedder: Embedder | None = None

    # -- lifecycle ----------------------------------------------------------
    def _client_handle(self):
        if self._client is None:
            import chromadb
            from chromadb.config import Settings

            persist = str(self.cfg.processed_dir / "chroma")
            # Disable anonymized telemetry: newer posthog releases changed the
            # capture() signature, so chromadb 0.5.5's telemetry calls spam
            # harmless ERROR logs. Turning it off keeps the retrieval logs clean.
            self._client = chromadb.PersistentClient(
                path=persist, settings=Settings(anonymized_telemetry=False)
            )
        return self._client

    def _embedder_handle(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(self.cfg)
        return self._embedder

    def load(self, build_if_empty: bool = True):
        client = self._client_handle()
        self._collection = client.get_or_create_collection(
            name=_COLLECTION, metadata={"hnsw:space": "cosine"}
        )
        if build_if_empty and self._collection.count() == 0:
            logger.info("Vector collection empty -> building index")
            self.build()
        else:
            logger.info("Vector collection ready (%d vectors)", self._collection.count())
        return self

    def build(self):
        """Embed every chunk and (re)populate the Chroma collection."""
        client = self._client_handle()
        try:
            client.delete_collection(_COLLECTION)
        except Exception:
            pass
        self._collection = client.create_collection(
            name=_COLLECTION, metadata={"hnsw:space": "cosine"}
        )
        chunks = load_chunks()
        embedder = self._embedder_handle()
        t0 = time.perf_counter()
        batch = 128
        for i in range(0, len(chunks), batch):
            part = chunks[i : i + batch]
            self._collection.add(
                ids=[c["chunk_id"] for c in part],
                documents=[c["text"] for c in part],
                embeddings=embedder.encode([c["text"] for c in part]),
                metadatas=[
                    {
                        "pdf_page": c["pdf_page"],
                        "chapter_number": c["chapter_number"],
                        "chapter_title": c["chapter_title"],
                        "section_number": c["section_number"],
                        "section_title": c["section_title"],
                        "has_table": c["has_table"],
                        "formula_count": len(c.get("detected_formulas", [])),
                    }
                    for c in part
                ],
            )
        logger.info(
            "Built vector index: %d vectors in %.2fs", len(chunks), time.perf_counter() - t0
        )
        return self

    # -- query --------------------------------------------------------------
    def query(self, query: str, k: int | None = None) -> list[tuple[str, float]]:
        if self._collection is None:
            self.load()
        k = k or self.cfg.vector_top_k
        emb = self._embedder_handle().encode([query])[0]
        res = self._collection.query(query_embeddings=[emb], n_results=k)
        ids = res["ids"][0]
        dists = res["distances"][0]
        # cosine distance -> similarity in [0, 1]
        return [(cid, round(1.0 - float(d), 4)) for cid, d in zip(ids, dists)]
