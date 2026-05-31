"""Evaluation harness for the Hybrid RAG app.

Runs every question in ``eval_questions.json`` through the full pipeline and
scores three things:

  * decision accuracy   - supported questions are answered, unsupported ones
                          return the exact refusal string;
  * retrieval grounding - for supported questions, the expected section/page
                          appears in the retrieved evidence;
  * citation + latency  - answered questions carry >=1 citation; mean latency.

Usage:
    python -m app.evaluation.evaluate
    python -m app.evaluation.evaluate --questions app/evaluation/eval_questions.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from app.config import configure_logging
from app.generation.prompt_builder import REFUSAL
from app.main import RAGPipeline

logger = configure_logging()

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = EVAL_DIR / "eval_questions.json"
DEFAULT_OUT = EVAL_DIR / "eval_results.json"

PAGE_TOLERANCE = 1  # accept retrieved page within +/- this many pages


def _score_question(q: dict, result: dict) -> dict:
    supported = result["supported"]
    ev_sections = {e.get("section_number") for e in result.get("evidence", [])}
    ev_pages = {e.get("pdf_page") for e in result.get("evidence", [])}

    row = {
        "id": q["id"],
        "category": q["category"],
        "question": q["question"],
        "supported": supported,
        "generator": result["generator"],
        "latency_ms": result.get("diagnostics", {}).get("latency_ms", {}).get("total_ms"),
    }

    if q["expect_supported"]:
        section_hit = any(s in ev_sections for s in q.get("expected_sections", []))
        page_hit = any(
            any(abs(p - ep) <= PAGE_TOLERANCE for ep in q.get("expected_pages", []))
            for p in ev_pages if p is not None
        )
        row.update(
            {
                "decision_correct": supported,                 # should answer
                "section_hit": section_hit,
                "page_hit": page_hit,
                "grounding_hit": section_hit or page_hit,
                "has_citation": len(result.get("citations", [])) > 0,
            }
        )
    else:
        correct = (not supported) and result["answer"].strip() == REFUSAL
        row.update(
            {
                "decision_correct": correct,                   # should refuse, exactly
                "section_hit": None,
                "page_hit": None,
                "grounding_hit": None,
                "has_citation": None,
            }
        )
    return row


def _aggregate(rows: list[dict]) -> dict:
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    def _rate(items, key):
        vals = [x[key] for x in items if x.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    summary = {}
    for cat, items in by_cat.items():
        summary[cat] = {
            "n": len(items),
            "decision_accuracy": _rate(items, "decision_correct"),
            "grounding_hit_rate": _rate(items, "grounding_hit"),
            "citation_rate": _rate(items, "has_citation"),
        }
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    summary["_overall"] = {
        "n": len(rows),
        "decision_accuracy": _rate(rows, "decision_correct"),
        "grounding_hit_rate": _rate(rows, "grounding_hit"),
        "mean_latency_ms": round(sum(lat) / len(lat), 1) if lat else None,
    }
    return summary


def run(questions_path: Path, out_path: Path) -> dict:
    data = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    questions = data["questions"]
    pipeline = RAGPipeline().load()

    rows = []
    logger.info("Evaluating %d questions", len(questions))
    for q in questions:
        result = pipeline.answer(q["question"])
        row = _score_question(q, result)
        rows.append(row)
        flag = "OK " if row["decision_correct"] else "XX "
        logger.info("%s [%s] %s -> supported=%s grounding=%s",
                    flag, row["category"], q["id"], row["supported"], row.get("grounding_hit"))

    summary = _aggregate(rows)
    report = {"summary": summary, "results": rows}
    Path(out_path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote %s", out_path)
    return report


def _print_summary(summary: dict) -> None:
    print("\n=== Evaluation summary ===")
    print(f"{'category':<14}{'n':>4}{'decision':>11}{'grounding':>11}{'citation':>11}")
    for cat, m in summary.items():
        if cat == "_overall":
            continue
        print(f"{cat:<14}{m['n']:>4}{str(m['decision_accuracy']):>11}"
              f"{str(m['grounding_hit_rate']):>11}{str(m['citation_rate']):>11}")
    o = summary["_overall"]
    print("-" * 51)
    print(f"{'OVERALL':<14}{o['n']:>4}{str(o['decision_accuracy']):>11}"
          f"{str(o['grounding_hit_rate']):>11}{'':>11}")
    print(f"mean latency: {o['mean_latency_ms']} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the Hybrid RAG pipeline.")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    report = run(Path(args.questions), Path(args.out))
    _print_summary(report["summary"])


if __name__ == "__main__":
    main()
