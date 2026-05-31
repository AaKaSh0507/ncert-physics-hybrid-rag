"""Structure and metadata extraction for the NCERT Physics PDF.

Responsibilities:
  * Detect section headings of the form ``N.M  TITLE`` (and ``N.M.K`` subsections).
  * Derive chapter boundaries from section numbering.
  * Reconstruct chapter titles from the most frequent running-header lines.
  * Heuristically detect formulas / equations in a block of text.
  * Slice pages into section-tagged segments for downstream chunking.

These heuristics are tuned to the layout of the source document: section
headings are printed in upper case with a dotted number prefix, and each page
repeats the chapter title in its running header.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from app.config import configure_logging
from app.ingestion.pdf_loader import Page

logger = configure_logging()

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

# "1.15  APPLICATIONS OF GAUSS'S LAW"  /  "2.10.1  POLARISATION"
SECTION_RE = re.compile(
    r"^(?P<chap>\d{1,2})\.(?P<sec>\d{1,2})(?:\.(?P<sub>\d{1,2}))?\s+(?P<title>[A-Z][^\n]{2,80})$"
)

# Equation labels printed alongside formulas, e.g. "(1.27)", "(8.12a)".
EQ_LABEL_RE = re.compile(r"\(\d{1,2}\.\d{1,3}[a-z]?\)")

# Greek letters, operators and symbols that strongly indicate mathematics.
_MATH_SYMBOLS = "∝∫∑√×÷±·→∇°ΩμπθλφρσεΔ∂≈≤≥≠²³½"
MATH_SYMBOL_RE = re.compile("[" + re.escape(_MATH_SYMBOLS) + "]")

# An assignment-style expression: token = token (with letters/numbers around).
EQUATION_RE = re.compile(r"[A-Za-z0-9_)\]]\s*=\s*[A-Za-z0-9(\-]")

# Header lines that are pure chapter-title fragments (letters, spaces, ampersand).
_HEADER_LINE_RE = re.compile(r"^[A-Za-z][A-Za-z &]+$")


@dataclass
class SectionHeading:
    pdf_page: int
    line_index: int          # index within Page.lines where the heading occurs
    chapter_number: int
    section_number: str      # e.g. "1.15" or "2.10.1"
    section_title: str


@dataclass
class Chapter:
    number: int
    title: str
    start_pdf_page: int
    sections: list[str] = field(default_factory=list)  # ordered section numbers


@dataclass
class DocumentStructure:
    headings: list[SectionHeading]
    chapters: dict[int, Chapter]

    def as_dict(self) -> dict:
        return {
            "chapters": {
                str(n): {
                    "number": c.number,
                    "title": c.title,
                    "start_pdf_page": c.start_pdf_page,
                    "sections": c.sections,
                }
                for n, c in sorted(self.chapters.items())
            },
            "sections": [
                {
                    "section_number": h.section_number,
                    "section_title": h.section_title,
                    "chapter_number": h.chapter_number,
                    "pdf_page": h.pdf_page,
                }
                for h in self.headings
            ],
        }


# ---------------------------------------------------------------------------
# Heading detection
# ---------------------------------------------------------------------------

def _looks_like_heading(title: str) -> bool:
    """Heading titles are predominantly upper case; body lines are not."""
    letters = [c for c in title if c.isalpha()]
    if len(letters) < 2:
        return False
    upper_ratio = sum(c.isupper() for c in letters) / len(letters)
    return upper_ratio >= 0.7


def detect_headings(pages: list[Page]) -> list[SectionHeading]:
    headings: list[SectionHeading] = []
    for page in pages:
        for i, line in enumerate(page.lines):
            m = SECTION_RE.match(line)
            if not m:
                continue
            title = m.group("title").strip()
            if not _looks_like_heading(title):
                continue
            chap = int(m.group("chap"))
            sec = m.group("sec")
            sub = m.group("sub")
            number = f"{chap}.{sec}" + (f".{sub}" if sub else "")
            headings.append(
                SectionHeading(
                    pdf_page=page.pdf_page,
                    line_index=i,
                    chapter_number=chap,
                    section_number=number,
                    section_title=title,
                )
            )
    logger.info("Detected %d section headings", len(headings))
    return headings


# ---------------------------------------------------------------------------
# Chapter boundaries + titles
# ---------------------------------------------------------------------------

def _chapter_bounds(headings: list[SectionHeading], pages: list[Page]) -> dict[int, tuple[int, int]]:
    """Map chapter number -> (start_pdf_page, end_pdf_page_exclusive)."""
    starts: dict[int, int] = {}
    for h in headings:
        starts.setdefault(h.chapter_number, h.pdf_page)
    ordered = sorted(starts.items())
    last_page = pages[-1].pdf_page + 1 if pages else 0
    bounds: dict[int, tuple[int, int]] = {}
    for idx, (chap, start) in enumerate(ordered):
        end = ordered[idx + 1][1] if idx + 1 < len(ordered) else last_page
        bounds[chap] = (start, end)
    return bounds


def _reconstruct_title(pages: list[Page], start: int, end: int) -> str:
    """Pick the chapter title from the most frequent running-header lines.

    The running header repeats the chapter title (often split across two
    physical lines) at the top of nearly every page in the chapter, so the two
    most common short title-case lines reconstruct it reliably.
    """
    counter: Counter[str] = Counter()
    for page in pages:
        if not (start <= page.pdf_page < end):
            continue
        for line in page.lines[:2]:  # running header sits at the very top
            if _HEADER_LINE_RE.match(line) and 4 < len(line) <= 40 and line.lower() != "physics":
                counter[line] += 1
    if not counter:
        return ""
    top = [line for line, _ in counter.most_common(2)]
    # Preserve reading order (header fragment 1 then 2) rather than count order.
    top.sort(key=lambda ln: min(i for p in pages if start <= p.pdf_page < end
                                 for i, l in enumerate(p.lines[:2]) if l == ln))
    return " ".join(top).strip()


def build_chapters(headings: list[SectionHeading], pages: list[Page]) -> dict[int, Chapter]:
    bounds = _chapter_bounds(headings, pages)
    chapters: dict[int, Chapter] = {}
    for chap, (start, end) in bounds.items():
        title = _reconstruct_title(pages, start, end) or f"Chapter {chap}"
        sections = [h.section_number for h in headings if h.chapter_number == chap]
        chapters[chap] = Chapter(number=chap, title=title, start_pdf_page=start, sections=sections)
        logger.info("Chapter %d: %r (pp %d-%d, %d sections)",
                    chap, title, start, end - 1, len(sections))
    return chapters


def extract_structure(pages: list[Page]) -> DocumentStructure:
    headings = detect_headings(pages)
    chapters = build_chapters(headings, pages)
    return DocumentStructure(headings=headings, chapters=chapters)


# ---------------------------------------------------------------------------
# Formula detection
# ---------------------------------------------------------------------------

def _snippet(text: str, start: int, end: int, before: int = 40, after: int = 18) -> str:
    """Extract a compact, word-aligned window around a [start, end) match."""
    s = max(0, start - before)
    e = min(len(text), end + after)
    snip = text[s:e]
    if s > 0 and " " in snip:           # drop the partial leading word
        snip = snip.split(" ", 1)[1]
    if e < len(text) and " " in snip:   # drop the partial trailing word
        snip = snip.rsplit(" ", 1)[0]
    return snip.strip()


def detect_formulas(text: str, limit: int = 8) -> list[str]:
    """Return short formula/equation snippets found in ``text``.

    Combines three heuristics that survive PDF text extraction reliably:
    printed equation labels like ``(1.27)``, assignment-style expressions
    (``F = qE``), and mathematical symbols (Greek letters, operators). For each
    match a compact word-aligned window is captured rather than the whole line,
    so the snippets stay readable as metadata. Results are de-duplicated,
    length-capped and ordered by position.
    """
    # Collect candidate match spans from all three heuristics.
    spans: list[tuple[int, int]] = []
    for rx in (EQ_LABEL_RE, EQUATION_RE, MATH_SYMBOL_RE):
        spans.extend((m.start(), m.end()) for m in rx.finditer(text))
    spans.sort()

    found: list[str] = []
    seen: set[str] = set()
    last_end = -1
    for start, end in spans:
        if start < last_end:   # skip spans overlapping one we already captured
            continue
        snip = _snippet(text, start, end)
        last_end = start + 60
        if 3 <= len(snip) <= 100 and snip not in seen:
            seen.add(snip)
            found.append(snip)
        if len(found) >= limit:
            break
    return found


def has_table(text: str) -> bool:
    """Cheap table heuristic: an explicit 'TABLE n.n' caption."""
    return bool(re.search(r"\bTABLE\s+\d{1,2}\.\d{1,2}\b", text, re.IGNORECASE))


# ---------------------------------------------------------------------------
# Section-tagged page segmentation (consumed by the chunker)
# ---------------------------------------------------------------------------

@dataclass
class Segment:
    pdf_page: int
    chapter_number: int
    chapter_title: str
    section_number: str
    section_title: str
    text: str


def iter_segments(pages: list[Page], structure: DocumentStructure):
    """Yield section-tagged text segments in document order.

    Walks pages top to bottom, carrying the "current section" across page
    boundaries and splitting a page wherever a new heading appears, so no
    segment ever straddles two sections. Page numbers are preserved exactly.
    """
    # Index headings by page for quick lookup.
    by_page: dict[int, list[SectionHeading]] = {}
    for h in structure.headings:
        by_page.setdefault(h.pdf_page, []).append(h)

    cur_chapter_num = 0
    cur_chapter_title = ""
    cur_section_num = ""
    cur_section_title = "Front matter"

    def chapter_title_for(num: int) -> str:
        ch = structure.chapters.get(num)
        return ch.title if ch else f"Chapter {num}"

    for page in pages:
        page_headings = sorted(by_page.get(page.pdf_page, []), key=lambda h: h.line_index)
        if not page_headings:
            if page.text.strip():
                yield Segment(page.pdf_page, cur_chapter_num, cur_chapter_title,
                              cur_section_num, cur_section_title, page.text)
            continue

        # Split page.lines into blocks delimited by heading line indices.
        boundaries = [h.line_index for h in page_headings]
        # Leading block (before first heading) belongs to the carried section.
        first = boundaries[0]
        if first > 0:
            lead = "\n".join(page.lines[:first]).strip()
            if lead:
                yield Segment(page.pdf_page, cur_chapter_num, cur_chapter_title,
                              cur_section_num, cur_section_title, lead)

        for j, h in enumerate(page_headings):
            cur_chapter_num = h.chapter_number
            cur_chapter_title = chapter_title_for(h.chapter_number)
            cur_section_num = h.section_number
            cur_section_title = h.section_title
            end = boundaries[j + 1] if j + 1 < len(boundaries) else len(page.lines)
            block = "\n".join(page.lines[h.line_index:end]).strip()
            if block:
                yield Segment(page.pdf_page, cur_chapter_num, cur_chapter_title,
                              cur_section_num, cur_section_title, block)
