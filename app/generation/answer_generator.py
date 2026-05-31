"""Grounded answer generation.

Given a hybrid-retrieval result, produce an answer that is grounded only in the
retrieved evidence, with page/section citations, and refuse when the evidence
does not support an answer.

Two backends:
  * OpenAI-compatible LLM (used when an API key is configured).
  * A local extractive fallback that copies the most relevant evidence
    sentences verbatim (used when no key is set) - it cannot hallucinate.

A grounding gate runs before either backend: if the query shows no lexical
overlap with the evidence, no graph concept matched, and the top vector
similarity is below the floor, the system refuses without generating.
"""

from __future__ import annotations

import json
import re

from app.config import Config, configure_logging, get_config
from app.generation.calculator import safe_calculate
from app.generation.citation_formatter import build_references, filter_cited
from app.generation.prompt_builder import REFUSAL, build_messages

# Tool exposed to the LLM so all arithmetic is computed deterministically in
# Python rather than by the model (which is unreliable with powers of ten).
_CALC_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": (
            "Evaluate an arithmetic expression and return the exact numeric "
            "result. Use this for EVERY calculation, especially anything with "
            "powers of ten or scientific notation."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Python arithmetic, e.g. '8.99e9 * (2e-6*3e-6) / 0.5**2'",
                }
            },
            "required": ["expression"],
        },
    },
}

logger = configure_logging()

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENT_RE = re.compile(r"(?<=[.?!])\s+")
# Cues that mark a definitional sentence, used to order extractive output.
_DEF_CUE_RE = re.compile(
    r"\b(is|are)\b.*\b(defined|called|known as|a measure|the ratio|the property)\b"
    r"|\bis\s+(a|an|the)\b|\bdefined as\b|\bcalled\b",
    re.IGNORECASE,
)

# Words that carry no topical signal for the grounding gate / extraction.
_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are",
    "was", "were", "be", "been", "what", "which", "who", "whom", "how", "why",
    "when", "where", "explain", "define", "definition", "state", "describe",
    "formula", "equation", "difference", "between", "compare", "comparison",
    "give", "list", "does", "do", "did", "with", "that", "this", "these",
    "those", "from", "by", "as", "at", "it", "its", "can", "you", "me",
}


def _content_words(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


def _normalize_math(text: str) -> str:
    """Convert LaTeX delimiters to Markdown/KaTeX so Streamlit renders the math.

    ``\\[ ... \\]`` -> ``$$ ... $$`` (display) and ``\\( ... \\)`` -> ``$ ... $``
    (inline). Streamlit's markdown renders LaTeX only inside ``$``/``$$``.
    """
    text = text.replace("\\[", "\n$$\n").replace("\\]", "\n$$\n")
    text = text.replace("\\(", " $").replace("\\)", "$ ")
    return text


class AnswerGenerator:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or get_config()
        self._client = None

    # -- grounding gate -----------------------------------------------------
    def _grounding_signal(self, query: str, result: dict) -> dict:
        evidence = result.get("evidence", [])
        q_words = _content_words(query)
        best_overlap = 0
        for ev in evidence:
            best_overlap = max(best_overlap, len(q_words & _content_words(ev["text"])))
        overlap_ratio = best_overlap / len(q_words) if q_words else 0.0
        graph_hit = bool(result.get("diagnostics", {}).get("graph_matched_concepts"))
        top_vec = max((ev.get("sources", {}).get("vector", 0.0) for ev in evidence), default=0.0)
        # Three independent grounding signals; any one is sufficient. The lexical
        # clause uses a ratio (not a raw count) so an incidental shared word
        # (e.g. "point" in "boiling point") cannot ground an off-topic query.
        lexical_ok = overlap_ratio >= self.cfg.grounding_min_overlap_ratio
        grounded = (
            len(evidence) > 0
            and (lexical_ok or graph_hit or top_vec >= self.cfg.grounding_min_vector_sim)
        )
        return {
            "grounded": grounded,
            "lexical_overlap": best_overlap,
            "lexical_overlap_ratio": round(overlap_ratio, 3),
            "graph_concept_match": graph_hit,
            "top_vector_similarity": round(top_vec, 4),
        }

    # -- backends -----------------------------------------------------------
    def _openai_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self.cfg.openai_api_key, base_url=self.cfg.openai_base_url)
        return self._client

    def _generate_llm(self, query: str, evidence: list[dict], marker_map: dict[str, int]) -> str:
        client = self._openai_client()
        messages = build_messages(query, evidence, marker_map)
        # Tool-calling loop: the model may call `calculate` (computed in Python)
        # before producing its final grounded answer.
        for _ in range(5):
            resp = client.chat.completions.create(
                model=self.cfg.llm_model,
                temperature=self.cfg.llm_temperature,
                messages=messages,
                tools=[_CALC_TOOL],
                tool_choice="auto",
            )
            msg = resp.choices[0].message
            if not getattr(msg, "tool_calls", None):
                return (msg.content or "").strip()
            messages.append(msg)  # assistant message carrying the tool calls
            for tc in msg.tool_calls:
                try:
                    expr = json.loads(tc.function.arguments).get("expression", "")
                    value = safe_calculate(expr)
                    content = repr(value)
                except Exception as exc:
                    content = f"error: {exc}"
                logger.info("calculate(%s) = %s", expr if 'expr' in dir() else '?', content)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})
        # Safety valve: ask once more without tools for a final answer.
        final = client.chat.completions.create(
            model=self.cfg.llm_model, temperature=self.cfg.llm_temperature, messages=messages,
        )
        return (final.choices[0].message.content or "").strip()

    def _generate_extractive(self, query: str, evidence: list[dict],
                             marker_map: dict[str, int]) -> str:
        """Copy the most relevant evidence sentences verbatim, with markers."""
        q_words = _content_words(query)
        scored = sorted(
            evidence,
            key=lambda ev: (len(q_words & _content_words(ev["text"])), ev.get("fused_score", 0)),
            reverse=True,
        )
        picked: list[str] = []
        for ev in scored[:3]:
            marker = marker_map[ev["chunk_id"]]
            sentences = [s.strip() for s in _SENT_RE.split(ev["text"]) if len(s.strip()) > 20]
            hits = [s for s in sentences if q_words & _content_words(s)]
            # Prefer definition-style sentences first (e.g. "A capacitor is ...").
            hits.sort(key=lambda s: _DEF_CUE_RE.search(s) is not None, reverse=True)
            chosen = hits[:2] if hits else sentences[:1]
            for s in chosen:
                picked.append(f"{s} [{marker}]")
            if len(picked) >= 4:
                break
        return " ".join(picked).strip()

    # -- public API ---------------------------------------------------------
    def generate(self, result: dict) -> dict:
        query = result["query"]
        evidence = result.get("evidence", [])[: self.cfg.answer_max_evidence]
        references, marker_map = build_references(evidence)
        for ev in evidence:
            ev["citation_marker"] = marker_map[ev["chunk_id"]]

        signal = self._grounding_signal(query, result)

        base = {
            "query": query,
            "evidence": evidence,
            "references": references,
            "diagnostics": {**result.get("diagnostics", {}), "grounding": signal},
        }

        # Hard refusal gate.
        if not signal["grounded"]:
            logger.info("Refusing (ungrounded): %r overlap=%d", query, signal["lexical_overlap"])
            return {**base, "answer": REFUSAL, "supported": False, "refused": True,
                    "generator": "refusal", "citations": []}

        # Choose a backend.
        gen_error = None
        base["diagnostics"]["backend_requested"] = "openai" if self.cfg.has_openai else "extractive"
        if self.cfg.has_openai:
            try:
                answer = self._generate_llm(query, evidence, marker_map)
                backend = "openai"
            except Exception as exc:
                gen_error = f"{type(exc).__name__}: {exc}"
                logger.warning("LLM call failed -> extractive fallback. Reason: %s", gen_error)
                answer = self._generate_extractive(query, evidence, marker_map)
                backend = "extractive"
        else:
            logger.info("No OPENAI_API_KEY -> using local extractive answerer")
            answer = self._generate_extractive(query, evidence, marker_map)
            backend = "extractive"
        base["diagnostics"]["generator_error"] = gen_error

        # Normalise contradictory output: if the model gave a substantive answer
        # but also appended the refusal sentence, drop the refusal tail and keep
        # the answer (it did answer). A bare refusal is left intact.
        answer = answer.strip()
        if REFUSAL in answer and answer != REFUSAL:
            answer = answer.replace(REFUSAL, "").strip(" \n.")

        # The model may itself refuse if the evidence is off-topic.
        if answer == REFUSAL or not answer:
            return {**base, "answer": REFUSAL, "supported": False, "refused": True,
                    "generator": backend, "citations": []}

        # Render-ready math for the UI (LaTeX delimiters -> Markdown/KaTeX).
        answer = _normalize_math(answer)

        used = {int(m) for m in re.findall(r"\[(\d+)\]", answer)}
        citations = filter_cited(references, used) if used else references
        logger.info("Answered (%s): %r -> %d citations", backend, query, len(citations))
        return {**base, "answer": answer, "supported": True, "refused": False,
                "generator": backend, "citations": citations}


if __name__ == "__main__":
    import json
    import sys

    from app.retrieval.hybrid_retriever import HybridRetriever

    q = " ".join(sys.argv[1:]) or "State Gauss's law"
    retrieval = HybridRetriever().load().retrieve(q)
    out = AnswerGenerator().generate(retrieval)
    print(json.dumps(
        {k: out[k] for k in ("query", "answer", "supported", "generator", "citations")},
        indent=2, ensure_ascii=False,
    ))
