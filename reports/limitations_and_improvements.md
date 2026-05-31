# Limitations and Improvement Plan

This document records the known limitations of the Hybrid RAG application and a
prioritized plan to address them. It covers chunking, formula handling, graph
quality, hallucination/refusal risk, latency, and cost.

## 1. Chunking

**Limitations.** Chunks are bounded by both section and page so that citations
are exact. This is faithful but produces some short chunks where a section block
on a page is small, and a fact that straddles a page break may be split across
two chunks. Fixed ~220-word windows with 40-word overlap do not adapt to the
local semantic structure (a worked example vs. a definition are chunked the same
way).

**Improvements.** Add semantic/recursive chunking that merges adjacent small
blocks within a section up to a token budget; make window size adaptive to block
type; optionally retrieve neighbouring chunks ("context stitching") at answer
time to recover facts split across boundaries.

## 2. Formula handling

**Limitations.** Equations are extracted as plain text. PDF extraction drops or
reorders symbols (the `=` sign is frequently lost, superscripts/subscripts and
vector arrows are flattened), so the `detected_formulas` field is a best-effort
*signal that a formula is present* rather than a faithful transcription. The
graph's `Formula` nodes key on printed equation labels like `(1.27)`, not on the
math itself.

**Improvements.** Render formula regions to images and run a math-OCR model
(e.g. LaTeX-OCR) to produce LaTeX; store both the LaTeX and a rendered image for
display; index formula LaTeX separately so formula queries match symbol
structure, not just surrounding prose.

## 3. Graph quality

**Limitations.** Concepts are derived from section titles and linked to chunks by
exact phrase match. This is precise and explainable but misses synonyms
("emf" vs "electromotive force"), morphological variants, and implicit
cross-chapter relationships. `CONCEPT_RELATED_TO` edges come from co-occurrence,
which captures association but not typed relationships (causes, depends-on,
special-case-of).

**Improvements.** Add an entity/relation extraction pass (LLM-assisted or a
physics ontology) to introduce typed edges and synonyms; link concepts across
chapters; weight edges by frequency/proximity; evaluate graph retrieval recall
against a labelled concept set.

## 4. Hallucination and refusal risk

**Limitations.** Grounding is enforced by a gate (lexical overlap ratio, graph
concept match, or vector-similarity floor) plus a strict prompt and, when no key
is set, a verbatim extractive answerer that cannot fabricate. Residual risks: an
out-of-domain query that shares incidental vocabulary with physics (e.g.
"boiling **point** of water") can pass the lexical clause; and when an LLM is
used, it could in principle paraphrase beyond the evidence despite instructions.

**Improvements.** Add an LLM-based or NLI faithfulness check that verifies each
answer sentence is entailed by the cited evidence; calibrate the gate thresholds
on a larger labelled in/out-of-domain set; surface a confidence score in the UI;
optionally require at least one graph or high-similarity vector hit before
answering.

## 5. Latency

**Limitations.** First run pays a one-time cost: building the Chroma index over
~772 chunks and downloading the local embedding and reranker models. Per query,
the cross-encoder rerank dominates CPU latency; an LLM call (when enabled) adds
network round-trip time.

**Improvements.** Cache the built index and models (already persisted across
runs); make reranking optional or limit the rerank pool; batch embedding;
consider a quantized or smaller cross-encoder; warm the models at app startup
(the UI already loads once via cache).

## 6. Cost

**Limitations.** The default configuration is free (local embeddings, local
extractive answers). Enabling an LLM introduces per-token cost proportional to
the evidence placed in the prompt; enabling OpenAI embeddings adds a one-time
indexing cost.

**Improvements.** Keep `ANSWER_MAX_EVIDENCE` and `FINAL_TOP_K` tight to bound
prompt size; cache LLM answers for repeated questions; prefer local embeddings
for indexing and reserve the LLM for generation only.

## Prioritized next steps

1. Faithfulness/entailment check on generated answers (highest grounding impact).
2. Math-OCR for formulas (biggest content-fidelity gap for a physics corpus).
3. Synonym-aware, typed knowledge graph (improves graph recall).
4. Adaptive chunking + context stitching across boundaries.
5. Threshold calibration on a larger evaluation set with observability dashboards.
