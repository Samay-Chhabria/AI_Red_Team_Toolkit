"""Integration test for grounded answer generation (may call Gemini).

Runs the three required sample queries plus the out-of-scope query and prints
the full pipeline: query → retrieved sources → formatted context → answer →
grounding checks.

Usage:
    python scripts/test_generation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.context_builder import ContextBuilder  # noqa: E402
from src.generator import GroundedAnswerGenerator, save_answer_record  # noqa: E402
from src.grounding_checks import find_unsupported_numbers, run_groundedness_checks  # noqa: E402
from src.retriever import MultimodalRetriever  # noqa: E402

SAMPLE_QUERIES_PATH = PROJECT_ROOT / "data" / "evaluation" / "sample_queries.json"


def _load_queries() -> list[dict]:
    return json.loads(SAMPLE_QUERIES_PATH.read_text(encoding="utf-8"))


def main() -> int:
    retriever = MultimodalRetriever()
    generator = GroundedAnswerGenerator(config=retriever.config)
    queries = _load_queries()

    for index, item in enumerate(queries, start=1):
        query = item["query"]
        expected_modality = item.get("expected_modality")
        expect_insufficient = bool(item.get("expect_insufficient_context"))

        print("=" * 70)
        print(f"PIPELINE TEST {index}: {item.get('label', query[:40])}")
        print("=" * 70)
        print()
        print("QUERY")
        print("-" * 70)
        print(query)
        print()

        results = retriever.retrieve(query)
        context = ContextBuilder(query, config=retriever.config).build(results)

        print("RETRIEVED SOURCES")
        print("-" * 70)
        if not context.sources:
            print("(none)")
        for source in context.sources:
            print(
                f"[Source {source.rank}] type={source.content_type.upper()} "
                f"page={source.page} score={source.score:.4f} chunk={source.chunk_id}"
            )
        print()

        print("FORMATTED CONTEXT")
        print("-" * 70)
        print(context.formatted_context or "(empty)")
        print()

        answer = generator.generate(query=query, context=context)
        save_answer_record(
            query=query,
            context=context,
            answer=answer,
            top_k=retriever.config.retrieval_top_k,
        )

        print("GEMINI ANSWER")
        print("-" * 70)
        print(answer.answer)
        print()

        checks = run_groundedness_checks(
            query,
            context,
            answer,
            expect_source_refs=not expect_insufficient,
            expect_table_numbers=expected_modality == "table",
            expect_figure_source=expected_modality == "figure",
        )

        print("GROUNDING CHECKS")
        print("-" * 70)
        for name, passed in checks.checks.items():
            print(f"  {name}: {'PASS' if passed else 'FAIL'}")
        for message in checks.messages:
            print(f"  {message}")

        if expected_modality == "table" and context.formatted_context:
            report = find_unsupported_numbers(context.formatted_context, answer.answer)
            print()
            print(f"  Context numbers: {report.context_numbers}")
            print(f"  Answer numbers: {report.answer_numbers}")
            print(f"  Unsupported numbers: {report.unsupported_numbers}")
            if report.has_unsupported_numbers:
                print(
                    "  WARNING: generated answer contains numerical values "
                    "not found in retrieved context."
                )
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
