# Architecture — NCERT Physics Hybrid RAG

End-to-end data flow from the source PDF to a cited, grounded answer.

```mermaid
flowchart TD
    PDF["NCERT Physics Part 1 PDF"] --> ING["Ingestion (PyMuPDF)<br/>page-aware text extraction"]
    ING --> META["Metadata extraction<br/>chapter, section, formulas, tables"]
    META --> CHUNK["Chunking<br/>section-aware → page-aware → overlap"]
    CHUNK --> STORE["chunks.jsonl + chapters.json"]

    STORE --> VEC["Vector DB — Chroma<br/>SentenceTransformers embeddings"]
    STORE --> BM25["Keyword index — BM25<br/>rank_bm25"]
    STORE --> GRAPH["Graph DB — NetworkX / GraphML<br/>Chapter·Section·Concept·Formula·Definition·Chunk"]

    Q["User question"] --> HR
    VEC --> HR["Hybrid retriever<br/>semantic + keyword + graph"]
    BM25 --> HR
    GRAPH --> HR

    HR --> FUSE["RRF fusion + dedup"]
    FUSE --> RR["Reranker<br/>cross-encoder (fusion fallback)"]
    RR --> GATE{"Grounding gate<br/>overlap / graph / vector sim"}

    GATE -- "not grounded" --> REF["Refusal:<br/>'This information is not available<br/>in the source document.'"]
    GATE -- "grounded" --> GEN["Answer generation<br/>OpenAI LLM or extractive fallback"]
    GEN --> CITE["Citations<br/>page + section + chapter"]
    CITE --> OUT["Answer + citations + evidence + diagnostics"]
    REF --> OUT
```

## Knowledge graph schema

```mermaid
graph LR
    C["Chapter"] -->|CHAPTER_HAS_SECTION| S["Section"]
    S -->|SECTION_HAS_CONCEPT| K["Concept"]
    K -->|CONCEPT_RELATED_TO| K2["Concept / Definition"]
    K -->|CONCEPT_HAS_FORMULA| F["Formula"]
    CH["Chunk"] -->|CHUNK_FROM_SECTION| S
    CH -->|CHUNK_MENTIONS_CONCEPT| K
```

## Query path (what happens for one question)

1. **Embed + search** the query against Chroma (semantic top-k).
2. **BM25** scores the query against the tokenized corpus (lexical top-k).
3. **Graph** matches query terms to concept nodes, then traverses to chunks via
   mentions, same-section membership, and one hop through related concepts.
4. **RRF fusion** merges the three ranked lists by rank position; duplicates are
   collapsed and tagged with their contributing sources.
5. **Rerank** the fused pool with a cross-encoder (or keep fused order if
   disabled/offline).
6. **Grounding gate**: answer only if lexical overlap ratio, a graph concept
   match, or top vector similarity clears its threshold; otherwise refuse.
7. **Generate** from evidence (LLM or extractive) and **attach citations** with
   page and section/chapter references.

Component choices and trade-offs are documented in the
[README](../README.md#design-trade-offs).
