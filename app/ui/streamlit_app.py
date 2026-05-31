"""Streamlit live demo for the Hybrid RAG application.

Minimal, stable layout for an assessment demo:
  * question input + sample questions
  * grounded answer (or the exact refusal)
  * citations (page + section)
  * retrieved evidence (per-chunk expanders with scores and sources)
  * retrieval diagnostics + latency metrics

Run:  streamlit run app/ui/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Make the project root importable when launched via `streamlit run`.
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_config          # noqa: E402
from app.main import RAGPipeline           # noqa: E402

st.set_page_config(page_title="NCERT Physics Hybrid RAG", page_icon="📘", layout="wide")

SAMPLE_QUESTIONS = [
    "State Gauss's law and give one application.",
    "What is Coulomb's law?",
    "Explain electromagnetic induction.",
    "Give the formula for energy stored in a capacitor.",
    "Difference between AC and DC.",
    "Who won the 1998 cricket world cup?",  # out-of-document -> refusal
]


@st.cache_resource(show_spinner="Loading indexes and models (first run builds the vector index)…")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline().load()


def render_sidebar(cfg) -> None:
    with st.sidebar:
        st.header("⚙️ Configuration")
        backend = "OpenAI: " + cfg.llm_model if cfg.has_openai else "Local extractive (no API key)"
        st.markdown(
            f"**Answer backend:** {backend}\n\n"
            f"**Embeddings:** `{cfg.embedding_model.split('/')[-1]}`\n\n"
            f"**Reranker:** {'on' if cfg.rerank_enabled else 'off'} "
            f"(`{cfg.rerank_model.split('/')[-1]}`)\n\n"
            f"**Top-k:** vec {cfg.vector_top_k} · kw {cfg.keyword_top_k} · "
            f"graph {cfg.graph_top_k} → final {cfg.final_top_k}"
        )
        st.divider()
        st.caption("Source: NCERT Class 12 Physics, Part 1")
        st.markdown("**Sample questions**")
        for i, q in enumerate(SAMPLE_QUESTIONS):
            if st.button(q, key=f"sample_{i}", use_container_width=True):
                st.session_state["question"] = q


def render_answer(result: dict) -> None:
    if result["refused"]:
        st.warning(f"🚫 {result['answer']}")
        st.caption(f"Decision path: {result['generator']} · grounding gate not passed")
        return

    badge = {"openai": "🤖 LLM (grounded)", "extractive": "📑 Extractive (verbatim)"}.get(
        result["generator"], result["generator"]
    )
    st.markdown("✅ **Grounded answer**")
    # st.markdown renders LaTeX written as $...$ / $$...$$ (KaTeX).
    st.markdown(result["answer"])
    st.caption(f"Answer source: {badge}")
    gen_error = result.get("diagnostics", {}).get("generator_error")
    if gen_error:
        st.warning(f"LLM unavailable, used extractive fallback. Reason: {gen_error}")

    if result["citations"]:
        st.markdown("**Citations**")
        for ref in result["citations"]:
            st.markdown(f"- `[{ref['marker']}]` {ref['label']}")


def render_evidence(result: dict) -> None:
    evidence = result.get("evidence", [])
    st.markdown(f"**Retrieved evidence ({len(evidence)} chunks)**")
    for ev in evidence:
        srcs = ", ".join(ev.get("sources", {}).keys()) or "—"
        rr = ev.get("rerank_score")
        title = (
            f"#{ev.get('rank', '?')} · p.{ev['pdf_page']} · §{ev['section_number']} "
            f"{ev['section_title']}  ·  sources: {srcs}"
        )
        with st.expander(title):
            st.caption(
                f"chunk_id `{ev['chunk_id']}` · Ch.{ev['chapter_number']} "
                f"{ev['chapter_title']} · fused={ev['fused_score']}"
                + (f" · rerank={rr}" if rr is not None else "")
                + (" · 📊 table" if ev.get("has_table") else "")
            )
            st.write(ev["text"])
            if ev.get("detected_formulas"):
                st.caption("Detected formulas: " + " | ".join(ev["detected_formulas"][:4]))


def render_diagnostics(result: dict) -> None:
    diag = result.get("diagnostics", {})
    lat = diag.get("latency_ms", {})
    st.markdown("**Retrieval diagnostics**")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Vector hits", diag.get("vector_hits", 0))
    c2.metric("Keyword hits", diag.get("keyword_hits", 0))
    c3.metric("Graph hits", diag.get("graph_hits", 0))
    c4.metric("Fused candidates", diag.get("fused_candidates", 0))
    c5.metric("Total latency", f"{lat.get('total_ms', 0)} ms")

    concepts = diag.get("graph_matched_concepts") or []
    if concepts:
        st.caption("Graph concepts matched: " + ", ".join(concepts))

    grounding = diag.get("grounding", {})
    if grounding:
        st.caption(
            f"Grounding → overlap={grounding.get('lexical_overlap')} · "
            f"graph_match={grounding.get('graph_concept_match')} · "
            f"top_vec_sim={grounding.get('top_vector_similarity')} · "
            f"reranker_active={diag.get('reranker_active')}"
        )
    if lat:
        st.markdown("**Latency breakdown (ms)**")
        st.table(
            {
                "stage": ["vector", "keyword", "graph", "fuse", "rerank", "total"],
                "ms": [
                    lat.get("vector_ms", 0), lat.get("keyword_ms", 0), lat.get("graph_ms", 0),
                    lat.get("fuse_ms", 0), lat.get("rerank_ms", 0), lat.get("total_ms", 0),
                ],
            }
        )


def main() -> None:
    cfg = get_config()
    st.title("📘 NCERT Physics — Hybrid RAG")
    st.caption(
        "Grounded question answering over NCERT Class 12 Physics (Part 1) using "
        "vector + keyword (BM25) + graph retrieval, RRF fusion, reranking, and "
        "cited, evidence-grounded generation."
    )
    render_sidebar(cfg)

    pipeline = get_pipeline()

    question = st.text_input(
        "Ask a question about the textbook",
        value=st.session_state.get("question", ""),
        placeholder="e.g. State Gauss's law and give one application.",
    )
    ask = st.button("Ask", type="primary")

    if ask and question.strip():
        try:
            with st.spinner("Retrieving evidence and generating a grounded answer…"):
                result = pipeline.answer(question.strip())
        except Exception as exc:  # keep the demo stable on any backend error
            st.error(f"Something went wrong while answering: {exc}")
            return

        render_answer(result)
        st.divider()
        render_diagnostics(result)
        st.divider()
        render_evidence(result)
    else:
        st.info("Enter a question or pick a sample from the sidebar, then press **Ask**.")


# Streamlit executes this module top-to-bottom on each run.
main()
