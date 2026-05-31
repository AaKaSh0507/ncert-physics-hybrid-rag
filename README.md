# NCERT Physics — Hybrid RAG Application

A grounded question-answering application over the **NCERT Class 12 Physics, Part 1**
textbook. It combines three retrieval strategies — semantic (vector), lexical
(BM25), and a knowledge graph — fuses them, reranks, and generates answers that
are **grounded only in retrieved evidence** with **page + section citations**.
If the document does not support an answer, the app replies exactly:

> This information is not available in the source document.

The system is built to behave like a textbook-grounded assistant, not a general
chatbot.

---

## Architecture

```
PDF → ingestion → page/section-aware chunking → metadata extraction
        │
        ├──────────────► Vector DB (Chroma, semantic)
        ├──────────────► Keyword index (BM25)
        └──────────────► Graph DB (NetworkX/GraphML)
                                  │
                          Hybrid retriever (RRF fusion + dedup)
                                  │
                              Reranker (cross-encoder)
                                  │
                       LLM / extractive generation
                                  │
                     Answer + citations + evidence + diagnostics
```

Full diagram: [`diagrams/architecture.md`](diagrams/architecture.md).

**Data flow.** Ingestion parses the PDF page by page, detects chapter/section
headings and formulas, and writes section-tagged, page-accurate chunks to
`data/processed/chunks.jsonl`. Indexing builds a Chroma vector collection, an
in-memory BM25 index, and a NetworkX knowledge graph (chapters, sections,
concepts, formulas, definitions, chunks). At query time the three retrievers run
independently, their ranked lists are merged with Reciprocal Rank Fusion,
deduplicated, reranked by a cross-encoder, and the top evidence is passed to the
generator. A grounding gate decides whether to answer or refuse.

---

## Repository structure

```
use_case_3_hybrid_rag/
  app/
    config.py                  environment-driven settings + logging
    main.py                    RAGPipeline: retrieval -> generation
    ingestion/   pdf_loader.py  metadata_extractor.py  chunker.py  build_index.py
    retrieval/   vector_store.py  keyword_search.py  graph_store.py
                 hybrid_retriever.py  reranker.py  corpus.py
    generation/  prompt_builder.py  answer_generator.py  citation_formatter.py
    evaluation/  eval_questions.json  evaluate.py
    ui/          streamlit_app.py
  data/raw/                     source PDF goes here
  data/processed/               generated chunks, graph, vector index
  diagrams/architecture.md      Mermaid architecture diagram
  reports/limitations_and_improvements.md
```

---

## Setup

Requires Python 3.10+.

```bash
cd use_case_3_hybrid_rag
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                # optional; defaults work out of the box
```

No API key is required: the app defaults to a local SentenceTransformers
embedder and a local extractive answerer. To use an LLM for generation, set
`OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`, `LLM_MODEL`) in `.env`.

### Adding the PDF

Place the source document at:

```
data/raw/NCERT-Class-12-Physics-Part-1.pdf
```

(or point `SOURCE_PDF` in `.env` to another path).

---

## Ingestion

Build the processed corpus from the PDF:

```bash
python -m app.ingestion.build_index
```

This writes `data/processed/chunks.jsonl`, `chapters.json`, and `corpus_stats.json`.
Expected output: 8 chapters, 85 sections, ~772 chunks. The vector index and graph
are built automatically on first query / first app launch from these artifacts.

---

## Running the app

```bash
streamlit run app/ui/streamlit_app.py
```

The first launch builds the Chroma vector index and downloads the local
embedding + reranker models (one-time); subsequent launches are fast. The UI
shows the answer, citations, retrieved evidence (per-chunk, with scores and
contributing sources), and retrieval diagnostics with per-stage latency.

Command-line alternatives:

```bash
# end-to-end answer for one question
python -m app.main "State Gauss's law and give one application."

# retrieval only (evidence + diagnostics)
python -m app.retrieval.hybrid_retriever "Explain electromagnetic induction"
```

### Sample questions

- *Factual:* "What is Coulomb's law?"
- *Conceptual:* "Explain the phenomenon of electromagnetic induction."
- *Formula:* "Give the formula for the capacitance of a parallel plate capacitor."
- *Comparison:* "What is the difference between conductors and insulators?"
- *Unsupported:* "Who won the 1998 cricket world cup?" → returns the refusal string.

---

## Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `sentence-transformers` / `all-MiniLM-L6-v2` | semantic embeddings |
| `OPENAI_API_KEY` | empty | enables LLM generation; empty → extractive fallback |
| `LLM_MODEL` | `gpt-4o-mini` | generation model |
| `VECTOR_TOP_K` / `KEYWORD_TOP_K` / `GRAPH_TOP_K` / `FINAL_TOP_K` | 8 / 8 / 8 / 6 | per-retriever and final candidate counts |
| `RERANK_ENABLED` / `RERANK_MODEL` | `true` / `ms-marco-MiniLM-L-6-v2` | cross-encoder reranking |
| `GROUNDING_MIN_VECTOR_SIM` | `0.35` | vector-similarity floor for the refusal gate |
| `GROUNDING_MIN_OVERLAP_RATIO` | `0.6` | query-word overlap fraction for the refusal gate |

---

## Evaluation

```bash
python -m app.evaluation.evaluate
```

Runs `eval_questions.json` (factual, conceptual, formula, comparison, and
unsupported questions) through the full pipeline and reports, per category:
decision accuracy (answer vs. correct refusal), retrieval grounding hit-rate
(expected section/page present in the evidence), citation rate, and mean
latency. Results are written to `app/evaluation/eval_results.json`.

---

## Design trade-offs

**Server-free components.** Chroma (embedded), in-memory BM25, and a NetworkX
GraphML graph were chosen over Neo4j / Elasticsearch / a hosted vector DB to keep
the demo reproducible and stable — no Docker, no services to start. The graph
layer is isolated behind `GraphStore`, so Neo4j can replace it without touching
the retriever.

**RRF for fusion.** Reciprocal Rank Fusion combines the three retrievers using
only rank positions, avoiding fragile score normalization across incomparable
scales (cosine similarity vs. BM25 vs. graph hop weights).

**Local-first models with optional LLM.** Default embeddings/answers run locally
and free; an LLM is opt-in via `.env`. The extractive fallback copies evidence
sentences verbatim, so the app stays grounded — and demoable — even with no key.

**Page-accurate chunking.** Chunks never cross a page or section boundary, which
makes citations exact at the cost of some short chunks; a small-fragment merge
step limits fragmentation.

**Heuristic graph.** Concepts are derived from section titles and concept
mentions are exact phrase matches — precise and explainable, though not
exhaustive (see limitations).

---

## Failure modes

- **Refusal calibration.** Out-of-domain queries that share incidental vocabulary
  with physics (e.g. "boiling **point** of water") can pass the lexical clause;
  the ratio threshold and the vector floor mitigate this but it is not perfect.
- **Formula fidelity.** Equations are extracted as text; symbols, superscripts,
  and layout can be garbled by PDF extraction, so formula snippets are best-effort
  evidence rather than typeset math.
- **Graph recall.** Title-derived concepts miss synonyms and cross-chapter links,
  so graph expansion helps precision more than recall.
- **Chunk-boundary context loss.** A fact split across a page boundary may be
  partially retrieved despite overlap.
- **Latency / cost.** First run pays a one-time index-build and model-download
  cost; LLM generation adds network latency and per-token cost when enabled.

See [`reports/limitations_and_improvements.md`](reports/limitations_and_improvements.md)
for the full analysis and improvement plan.
