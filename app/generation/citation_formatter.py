"""Citation formatting.

Turns retrieved evidence chunks into numbered, de-duplicated references that
carry a page number and a section/chapter label, and provides a chunk_id ->
marker map so claims in an answer can be tied back to a specific source.

Citations are de-duplicated by (page, section) so two chunks from the same
page/section share one reference marker.
"""

from __future__ import annotations


def section_ref(chunk: dict) -> str:
    """Human-readable section/chapter portion of a citation."""
    parts = []
    sec_num = chunk.get("section_number")
    sec_title = chunk.get("section_title")
    if sec_num:
        parts.append(f"§{sec_num} {sec_title}".strip())
    ch_num = chunk.get("chapter_number")
    ch_title = chunk.get("chapter_title")
    if ch_title:
        parts.append(f"Ch.{ch_num} {ch_title}".strip())
    return " · ".join(parts)


def format_citation(chunk: dict) -> str:
    """Full single-line citation: ``p.38 · §1.14 GAUSS'S LAW · Ch.1 ...``."""
    label = f"p.{chunk.get('pdf_page')}"
    ref = section_ref(chunk)
    return f"{label} · {ref}" if ref else label


def build_references(evidence: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """Assign reference markers to evidence, de-duplicated by (page, section).

    Returns ``(references, marker_map)`` where ``references`` is an ordered list
    of citation dicts and ``marker_map`` maps every chunk_id to its marker int.
    """
    references: list[dict] = []
    key_to_marker: dict[tuple, int] = {}
    marker_map: dict[str, int] = {}

    for chunk in evidence:
        key = (chunk.get("pdf_page"), chunk.get("section_number"))
        if key not in key_to_marker:
            marker = len(references) + 1
            key_to_marker[key] = marker
            references.append(
                {
                    "marker": marker,
                    "pdf_page": chunk.get("pdf_page"),
                    "section_number": chunk.get("section_number"),
                    "section_title": chunk.get("section_title"),
                    "chapter_number": chunk.get("chapter_number"),
                    "chapter_title": chunk.get("chapter_title"),
                    "label": format_citation(chunk),
                    "chunk_ids": [chunk["chunk_id"]],
                }
            )
        else:
            marker = key_to_marker[key]
            references[marker - 1]["chunk_ids"].append(chunk["chunk_id"])
        marker_map[chunk["chunk_id"]] = marker

    return references, marker_map


def filter_cited(references: list[dict], used_markers: set[int]) -> list[dict]:
    """Keep only the references whose markers were actually cited in an answer."""
    return [r for r in references if r["marker"] in used_markers]
