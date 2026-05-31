"""Knowledge-graph retrieval with NetworkX (persisted as GraphML).

The graph encodes the document's structure and concept relationships, then
supports retrieval by traversing from query concepts to the chunks that
discuss them. It is built from the Phase-1 artifacts (``chunks.jsonl`` and
``chapters.json``) and saved to ``data/processed/graph.graphml``.

Node types:    Chapter, Section, Concept, Formula, Definition, Chunk
Edge types:    CHAPTER_HAS_SECTION, SECTION_HAS_CONCEPT, CONCEPT_RELATED_TO,
               CONCEPT_HAS_FORMULA, CHUNK_MENTIONS_CONCEPT, CHUNK_FROM_SECTION
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict

from app.config import Config, configure_logging, get_config
from app.retrieval.corpus import load_chunks

logger = configure_logging()

_EQ_LABEL_RE = re.compile(r"\((\d{1,2}\.\d{1,3}[a-z]?)\)")
_DEF_RE = re.compile(
    r"[^.]*?\b(?:is defined as|are defined as|is called|defined as the|we define)\b[^.]*\.",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Section titles that are structural, not concepts.
_GENERIC_TITLES = {
    "introduction", "summary", "exercises", "points to ponder",
    "additional exercises", "appendix",
}


_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _xml_safe(value):
    """Strip control characters that GraphML/XML cannot represent."""
    if isinstance(value, str):
        return _CTRL_RE.sub(" ", value).strip()
    return value


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _clean_title(title: str) -> str:
    return re.sub(r"\s+", " ", title).strip().lower()


class GraphStore:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or get_config()
        self._g = None
        self._concepts: dict[str, str] = {}      # concept_node_id -> name
        self.last_matched_concepts: list[str] = []

    @property
    def graph_path(self):
        return self.cfg.processed_dir / "graph.graphml"

    # -- lifecycle ----------------------------------------------------------
    def load(self, build_if_missing: bool = True):
        import networkx as nx

        if self.graph_path.exists():
            self._g = nx.read_graphml(self.graph_path)
            self._index_concepts()
            logger.info(
                "Loaded graph: %d nodes, %d edges", self._g.number_of_nodes(),
                self._g.number_of_edges(),
            )
        elif build_if_missing:
            self.build()
        return self

    def _index_concepts(self):
        self._concepts = {
            n: d.get("name", "")
            for n, d in self._g.nodes(data=True)
            if d.get("type") == "Concept"
        }

    def build(self):
        import networkx as nx

        t0 = time.perf_counter()
        g = nx.DiGraph()
        chunks = load_chunks()
        chapters = json.loads(self.cfg.chapters_path.read_text(encoding="utf-8"))["chapters"]

        # --- structural nodes: Chapter, Section, Concept --------------------
        section_concept: dict[str, str] = {}   # section_number -> concept_node_id
        for cnum, cdata in chapters.items():
            chap_node = f"chapter:{cnum}"
            g.add_node(chap_node, type="Chapter", number=int(cnum), title=cdata["title"])

        # Map section number -> (title, chapter) from chunks (authoritative pages).
        sec_titles: dict[str, tuple[str, int]] = {}
        for c in chunks:
            if c["section_number"]:
                sec_titles[c["section_number"]] = (c["section_title"], c["chapter_number"])

        for sec_num, (sec_title, cnum) in sec_titles.items():
            sec_node = f"section:{sec_num}"
            g.add_node(sec_node, type="Section", number=sec_num, title=sec_title, chapter=cnum)
            g.add_edge(f"chapter:{cnum}", sec_node, rel="CHAPTER_HAS_SECTION")

            clean = _clean_title(sec_title)
            if clean and clean not in _GENERIC_TITLES and len(clean) > 2:
                con_node = f"concept:{_slug(clean)}"
                if not g.has_node(con_node):
                    g.add_node(con_node, type="Concept", name=clean)
                g.add_edge(sec_node, con_node, rel="SECTION_HAS_CONCEPT")
                section_concept[sec_num] = con_node

        self._g = g
        self._index_concepts()

        # --- chunk nodes + concept mentions + formulas + definitions --------
        concept_items = [(nid, name, set(_TOKEN_RE.findall(name)))
                         for nid, name in self._concepts.items()]
        cooccur: dict[tuple[str, str], int] = defaultdict(int)

        for c in chunks:
            ch_node = f"chunk:{c['chunk_id']}"
            g.add_node(ch_node, type="Chunk", pdf_page=c["pdf_page"],
                       section_number=c["section_number"], chapter_number=c["chapter_number"])
            if c["section_number"]:
                g.add_edge(ch_node, f"section:{c['section_number']}", rel="CHUNK_FROM_SECTION")

            text_low = c["text"].lower()
            mentioned: list[str] = []
            for nid, name, _toks in concept_items:
                if name in text_low:                       # precise phrase match
                    g.add_edge(ch_node, nid, rel="CHUNK_MENTIONS_CONCEPT")
                    mentioned.append(nid)
            # concepts co-occurring in a chunk are related
            for i in range(len(mentioned)):
                for j in range(i + 1, len(mentioned)):
                    a, b = sorted((mentioned[i], mentioned[j]))
                    cooccur[(a, b)] += 1

            # formulas: equation labels -> Formula nodes linked to section concept
            sec_concept = section_concept.get(c["section_number"])
            for label in set(_EQ_LABEL_RE.findall(c["text"])):
                f_node = f"formula:{label}"
                if not g.has_node(f_node):
                    g.add_node(f_node, type="Formula", label=label)
                if sec_concept:
                    g.add_edge(sec_concept, f_node, rel="CONCEPT_HAS_FORMULA")

            # definitions -> Definition nodes related to the section concept
            if sec_concept:
                for m in _DEF_RE.finditer(c["text"]):
                    snippet = re.sub(r"\s+", " ", m.group(0)).strip()[:200]
                    d_node = f"definition:{c['chunk_id']}:{m.start()}"
                    g.add_node(d_node, type="Definition", text=snippet, page=c["pdf_page"])
                    g.add_edge(sec_concept, d_node, rel="CONCEPT_RELATED_TO")

        # concept-concept relations from co-occurrence (keep meaningful ones)
        for (a, b), w in cooccur.items():
            if w >= 2:
                g.add_edge(a, b, rel="CONCEPT_RELATED_TO", weight=w)
                g.add_edge(b, a, rel="CONCEPT_RELATED_TO", weight=w)

        # sanitise all string attributes so GraphML/XML serialisation is safe
        for _, data in g.nodes(data=True):
            for key, val in list(data.items()):
                data[key] = _xml_safe(val)
        for *_e, data in g.edges(data=True):
            for key, val in list(data.items()):
                data[key] = _xml_safe(val)

        nx.write_graphml(g, self.graph_path)
        types = defaultdict(int)
        for _, d in g.nodes(data=True):
            types[d.get("type", "?")] += 1
        logger.info(
            "Built graph in %.2fs: %d nodes %s, %d edges -> %s",
            time.perf_counter() - t0, g.number_of_nodes(), dict(types),
            g.number_of_edges(), self.graph_path.name,
        )
        return self

    # -- query --------------------------------------------------------------
    def _match_concepts(self, query: str) -> list[tuple[str, float]]:
        q = query.lower()
        q_tokens = set(_TOKEN_RE.findall(q))
        matched: list[tuple[str, float]] = []
        for nid, name in self._concepts.items():
            name_tokens = set(_TOKEN_RE.findall(name))
            if name and (name in q or (name_tokens and name_tokens <= q_tokens)):
                matched.append((nid, float(len(name_tokens))))  # specificity weight
        matched.sort(key=lambda x: x[1], reverse=True)
        return matched

    def query(self, query: str, k: int | None = None) -> list[tuple[str, float]]:
        if self._g is None:
            self.load()
        k = k or self.cfg.graph_top_k
        g = self._g
        matched = self._match_concepts(query)
        self.last_matched_concepts = [self._concepts[nid] for nid, _ in matched[:5]]

        scores: dict[str, float] = defaultdict(float)
        for con_node, weight in matched:
            # 1) chunks that directly mention the concept
            for chunk_node in g.predecessors(con_node):
                if g.edges[chunk_node, con_node].get("rel") == "CHUNK_MENTIONS_CONCEPT":
                    scores[chunk_node] += 1.0 * weight
            # 2) chunks in the same section as the concept
            for sec_node in g.predecessors(con_node):
                if g.edges[sec_node, con_node].get("rel") != "SECTION_HAS_CONCEPT":
                    continue
                for chunk_node in g.predecessors(sec_node):
                    if g.edges[chunk_node, sec_node].get("rel") == "CHUNK_FROM_SECTION":
                        scores[chunk_node] += 0.6 * weight
            # 3) one hop to related concepts, then their mentioning chunks
            for rel_node in g.successors(con_node):
                if g.edges[con_node, rel_node].get("rel") != "CONCEPT_RELATED_TO":
                    continue
                if g.nodes[rel_node].get("type") != "Concept":
                    continue
                for chunk_node in g.predecessors(rel_node):
                    if g.edges[chunk_node, rel_node].get("rel") == "CHUNK_MENTIONS_CONCEPT":
                        scores[chunk_node] += 0.4 * weight

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        # strip the "chunk:" prefix back to plain chunk_id
        return [(node.split("chunk:", 1)[1], round(s, 4)) for node, s in ranked]
