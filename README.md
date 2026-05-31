<div align="center">

# 📘 NCERT Physics — Hybrid RAG

**Grounded question answering over the NCERT Class 12 Physics (Part 1) textbook**, combining
vector search, BM25 keyword search, and a knowledge graph — with reranking, page/section
citations, deterministic math, and strict refusal of anything not in the source.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-Chroma-5A2EBB)
![BM25](https://img.shields.io/badge/Keyword-rank__bm25-0A7E8C)
![NetworkX](https://img.shields.io/badge/Graph-NetworkX-2C5BB4)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

## Overview

This is an end-to-end Retrieval-Augmented Generation application that answers physics
questions **only** from the provided textbook. It is built to behave like a textbook-grounded
assistant, not a general chatbot: every answer is backed by retrieved evidence with page and
section citations, calculations are computed deterministically in Python, and any question the
document cannot support returns a single, explicit refusal:

> This information is not available in the source document.

Three complementary retrievers (semantic, lexical, and graph) are fused with Reciprocal Rank
Fusion and reranked by a cross-encoder, so answers draw on the most relevant passages across
the whole book.

## Key features

- **Hybrid retrieval** — dense vector search (Chroma) + BM25 keyword search (`rank_bm25`) +
  knowledge-graph traversal (NetworkX), merged with Reciprocal Rank Fusion and a cross-encoder
  reranker.
- **Grounded generation** — answers are constrained to retrieved evidence; an out-of-document
  query is refused rather than answered from parametric knowledge.
- **Accurate citations** — every answer cites page number and chapter/section, de-duplicated
  and traceable back to specific chunks.
- **Deterministic math** — the LLM delegates all arithmetic to a sandboxed calculator tool, so
  numerical answers (e.g. Coulomb's law) are exact, not hallucinated.
- **Page/section-aware ingestion** — chunks never cross a page or section boundary, so a
  citation always points to the right place; formulas and tables are detected and preserved.
- **Provider-agnostic** — local SentenceTransformers embeddings by default; any
  OpenAI-compatible LLM (OpenAI, OpenRouter, …) via `.env`, with a local extractive fallback
  that runs with no API key.
- **Observability** — the UI surfaces per-retriever hit counts, matched graph concepts, the
  grounding signal, and per-stage latency for every query.

## Architecture

```mermaid
flowchart TD
    PDF["NCERT Physics PDF"] --> ING["Ingestion (PyMuPDF)<br/>page-aware extraction"]
    ING --> META["Metadata extraction<br/>chapter · section · formulas · tables"]
    META --> CHUNK["Chunking<br/>section → page → overlap"]
    CHUNK --> STORE["chunks.jsonl + chapters.json"]

    STORE --> VEC["Vector DB — Chroma"]
    STORE --> BM25["Keyword — BM25"]
    STORE --> GRAPH["Graph — NetworkX/GraphML"]

    Q["User question"] --> HR["Hybrid retriever"]
    VEC --> HR
    BM25 --> HR
    GRAPH --> HR

    HR --> FUSE["RRF fusion + dedup"]
    FUSE --> RR["Cross-encoder rerank"]
    RR --> GATE{"Grounding gate"}
    GATE -- "not grounded" --> REF["Refusal"]
    GATE -- "grounded" --> GEN["LLM (+ calculator tool)<br/>or extractive fallback"]
    GEN --> OUT["Answer + citations + evidence + diagnostics"]
    REF --> OUT
```

Detailed diagram and query walkthrough: [`diagrams/architecture.md`](diagrams/architecture.md).

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Ingestion | PyMuPDF | Reliable page-aware text extraction |
| Vector DB | Chroma (persistent, embedded) | No server to run; metadata filtering |
| Embeddings | SentenceTransformers `all-MiniLM-L6-v2` | Local, free, fast (OpenAI optional) |
| Keyword search | `rank_bm25` | Exact-term recall, in-memory, zero-config |
| Graph | NetworkX + GraphML | Server-free knowledge graph; swappable for Neo4j |
| Reranker | Cross-encoder `ms-marco-MiniLM-L-6-v2` | Precise (query, passage) scoring |
| Generation | OpenAI-compatible LLM via `.env` | Pluggable; local extractive fallback |
| UI | Streamlit | Fast, stable live demo |

## Repository structure

```
use_case_3_hybrid_rag/
├── app/
│   ├── config.py                 # env-driven settings + logging
│   ├── main.py                   # RAGPipeline: retrieval → generation
│   ├── ingestion/                # pdf_loader · metadata_extractor · chunker · build_index
│   ├── retrieval/                # vector_store · keyword_search · graph_store · hybrid_retriever · reranker
│   ├── generation/               # prompt_builder · answer_generator · citation_formatter · calculator
│   ├── evaluation/               # eval_questions.json · evaluate.py
│   └── ui/streamlit_app.py       # live demo
├── data/raw/                     # source PDF
├── data/processed/               # generated chunks, graph, vector index
├── diagrams/architecture.md      # Mermaid architecture
└── reports/limitations_and_improvements.md
```

## Quickstart

```bash
# 1. Clone
git clone https://github.com/AaKaSh0507/ncert-physics-hybrid-rag.git
cd ncert-physics-hybrid-rag

# 2. Environment
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Configure (optional — defaults run locally with no API key)
cp .env.example .env

# 4. Add the source PDF (if not already present)
#    -> data/raw/NCERT-Class-12-Physics-Part-1.pdf

# 5. Build the corpus, then launch
python -m app.ingestion.build_index
streamlit run app/ui/streamlit_app.py
```

Open http://localhost:8501. The first launch builds the vector index and downloads the local
models once; later launches are fast.

### Using an LLM

Set these in `.env` to switch from the extractive fallback to a hosted LLM (example: OpenRouter):

```ini
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=openai/gpt-4o-mini
```

## Usage

```bash
# Full answer (retrieval + grounded generation)
python -m app.main "State Gauss's law and give one application."

# Retrieval only (evidence + diagnostics)
python -m app.retrieval.hybrid_retriever "Explain electromagnetic induction"
```

**Sample questions** — factual (*"What is Coulomb's law?"*), conceptual (*"Explain
electromagnetic induction"*), formula (*"Capacitance of a parallel plate capacitor?"*),
calculation (*"Force between +2 µC and +3 µC charges 0.5 m apart"* → computed exactly),
comparison (*"Conductors vs insulators?"*), and out-of-document (*"Who won the 1998 cricket
world cup?"* → refusal).

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `sentence-transformers` / `all-MiniLM-L6-v2` | Semantic embeddings |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `LLM_MODEL` | empty / OpenAI / `gpt-4o-mini` | LLM generation (empty key → extractive) |
| `VECTOR_TOP_K` · `KEYWORD_TOP_K` · `GRAPH_TOP_K` · `FINAL_TOP_K` | 8 · 8 · 8 · 6 | Per-retriever and final candidate counts |
| `RERANK_ENABLED` / `RERANK_MODEL` | `true` / `ms-marco-MiniLM-L-6-v2` | Cross-encoder reranking |
| `GROUNDING_MIN_VECTOR_SIM` / `GROUNDING_MIN_OVERLAP_RATIO` | `0.35` / `0.6` | Refusal-gate thresholds |

## Evaluation

```bash
python -m app.evaluation.evaluate
```

Runs a labelled question set (factual, conceptual, formula, comparison, and unsupported) and
reports, per category: decision accuracy (answer vs. correct refusal), retrieval grounding
hit-rate, citation rate, and mean latency. Results are written to
`app/evaluation/eval_results.json`.

## Design decisions & trade-offs

- **Server-free components** (Chroma, in-memory BM25, NetworkX GraphML) for reproducibility and
  demo stability — no Docker or external services. The graph sits behind an interface, so Neo4j
  can replace it without touching the retriever.
- **RRF over score normalization** — fuses incomparable score scales (cosine vs. BM25 vs. graph)
  using rank position only.
- **Local-first, LLM-optional** — runs free and offline by default; an LLM is opt-in.
- **Page-accurate chunking** — exact citations at the cost of some short chunks, mitigated by a
  small-fragment merge step.

See [`reports/limitations_and_improvements.md`](reports/limitations_and_improvements.md) for
limitations (chunking, formula fidelity, graph recall, refusal calibration, latency, cost) and
the improvement roadmap.

## Acknowledgements

Source material: *NCERT Class 12 Physics, Part 1* (National Council of Educational Research and
Training). This project is for educational and research use.

## License

Released under the MIT License.
