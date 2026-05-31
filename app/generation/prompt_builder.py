"""Prompt construction for grounded answer generation.

The prompt is deliberately short and deterministic: a strict system instruction
that forbids outside knowledge and mandates the exact refusal string, plus a
user message containing the question and the numbered evidence (each block
carries its page/section so the model can cite accurately).
"""

from __future__ import annotations

from app.generation.citation_formatter import format_citation

# The exact string the system must emit when the evidence does not answer the
# question. Kept as a module constant so generator and UI stay in sync.
REFUSAL = "This information is not available in the source document."

SYSTEM_PROMPT = (
    "You answer questions about the NCERT Class 12 Physics (Part 1) textbook "
    "using ONLY the numbered EVIDENCE passages in the user message. Rules:\n"
    "1. Base every physical fact, law, formula, definition and constant on the "
    "evidence. Do not introduce physics that the evidence does not support.\n"
    "2. You MAY apply the laws, formulas and constants found in the evidence to "
    "the specific quantities in the question. For EVERY arithmetic step you MUST "
    "call the `calculate` tool rather than computing in your head — never do "
    "mental math, especially with powers of ten. Show the formula, the values "
    "substituted, and the tool's exact result with units. Performing a "
    "calculation with an evidence-based formula is allowed even if that exact "
    "worked example is not printed in the text. Standard physical constants "
    "(e.g. Coulomb's constant k = 1/(4πε₀) ≈ 8.99×10⁹ N·m²/C²) may be used.\n"
    "3. Cite the evidence marker for each law/formula/fact you use, e.g. [1] or [2][3].\n"
    "4. Preserve formulas, symbols and units as written in the evidence. Format "
    "ALL mathematics in Markdown/KaTeX: use $$ ... $$ for displayed equations "
    "and $ ... $ for inline symbols. Do NOT use \\[ \\] or \\( \\) delimiters.\n"
    "5. Refuse ONLY when the evidence does not contain the law, formula, "
    "definition or facts needed to answer. In that case reply with EXACTLY this "
    f"sentence and nothing else: {REFUSAL}\n"
    "6. Never both answer and refuse. Be concise and precise."
)


def build_evidence_block(evidence: list[dict], marker_map: dict[str, int]) -> str:
    """Render the numbered evidence passages for the prompt."""
    lines: list[str] = []
    seen_markers: set[int] = set()
    for chunk in evidence:
        marker = marker_map[chunk["chunk_id"]]
        if marker in seen_markers:
            # Same citation already shown; still include text under its marker.
            header = f"[{marker}] (cont.)"
        else:
            header = f"[{marker}] ({format_citation(chunk)})"
            seen_markers.add(marker)
        lines.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(lines)


def build_messages(query: str, evidence: list[dict], marker_map: dict[str, int]) -> list[dict]:
    """Build the chat messages for the LLM call."""
    evidence_block = build_evidence_block(evidence, marker_map)
    user = (
        f"QUESTION:\n{query}\n\n"
        f"EVIDENCE:\n{evidence_block}\n\n"
        "Answer using only the evidence above, citing markers. You may compute "
        "with evidence-based formulas and standard constants, showing the steps. "
        f"If the needed law/formula/facts are absent, reply exactly: {REFUSAL}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
