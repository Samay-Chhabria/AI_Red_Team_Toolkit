"""Integration test: Execute the complete pipeline on real queries.

This test uses the ACTUAL Gemini API, FAISS vector store, and retrieval system.

It runs three required sample queries to verify the multimodal RAG system works
end-to-end, demonstrating:
  - Multimodal retrieval (text, tables, figures)
  - Shared vector space effectiveness
  - Grounded generation
  - Source preservation
  - Out-of-scope grounding

Usage:
    python scripts/test_pipeline.py

Expected output:
  Three queries with retrieved modalities, context, answers, and grounding checks.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.grounding_checks import is_insufficient_context_answer  # noqa: E402
from src.pipeline import MultimodalRAGPipeline, PipelineError  # noqa: E402


def _print_section(title: str) -> None:
    """Print a section header."""
    print()
    print("=" * 70)
    print(title.center(70))
    print("=" * 70)
    print()


def _print_subsection(title: str) -> None:
    """Print a subsection header."""
    print()
    print("-" * 70)
    print(title)
    print("-" * 70)
    print()


def test_text_query() -> int:
    """Test Query 1: Text-focused question."""
    _print_section("QUERY 1 — TEXT")

    query = "What is multi-head attention and why does the Transformer use it?"
    expected_modality = "text"

    try:
        pipeline = MultimodalRAGPipeline()
        result = pipeline.query(query, top_k=5)

        _print_subsection("Query")
        print(query)

        _print_subsection("Retrieved Sources")
        if result.retrieval_results:
            modalities = list(dict.fromkeys(
                r.content_type.lower() for r in result.retrieval_results
            ))
            print(f"Count: {len(result.retrieval_results)}")
            print(f"Modalities: {', '.join(m.upper() for m in modalities)}")
            print()
            for i, source in enumerate(result.retrieval_results[:3], start=1):
                print(f"[Source {i}] {source.content_type.upper()}")
                print(f"  Page {source.page}, Score: {source.score:.4f}")
                print(f"  Section: {source.section}")
                print(f"  Content: {source.content[:150]}...")
                print()
        else:
            print("(no results)")

        _print_subsection("Context Assembled")
        print(f"Selected sources: {result.grounded_context.source_count}")
        print(result.grounded_context.formatted_context[:500] + "...")

        _print_subsection("Answer")
        print(result.answer.answer)

        _print_subsection("Grounding Checks")
        print(f"Non-empty: {result.grounding_checks.checks.get('non_empty_answer', False)}")
        print(f"Generated with context: {result.grounding_checks.checks.get('generated_with_context', False)}")
        if result.answer.sources:
            print(f"Source references valid: {result.grounding_checks.checks.get('valid_source_references', False)}")
        print()

        # Verify expected modality
        expected_found = any(
            r.content_type.lower() == expected_modality.lower()
            for r in result.retrieval_results
        )
        print(f"Expected modality ({expected_modality.upper()}) found: {'YES' if expected_found else 'NO'}")

        _print_subsection("Run Metadata")
        print(f"Run ID: {result.run_id}")
        print(f"Model: {result.model}")
        print(f"Retrieval model: {result.retrieval_model}")
        print(f"Saved to: {result.saved_path}")

        return 0 if expected_found else 1
    except PipelineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def test_table_query() -> int:
    """Test Query 2: Table-focused question."""
    _print_section("QUERY 2 — TABLE")

    query = "What BLEU scores did the Transformer achieve on the English-to-German translation task?"
    expected_modality = "table"

    try:
        pipeline = MultimodalRAGPipeline()
        result = pipeline.query(query, top_k=5)

        _print_subsection("Query")
        print(query)

        _print_subsection("Retrieved Sources")
        if result.retrieval_results:
            modalities = list(dict.fromkeys(
                r.content_type.lower() for r in result.retrieval_results
            ))
            print(f"Count: {len(result.retrieval_results)}")
            print(f"Modalities: {', '.join(m.upper() for m in modalities)}")
            print()
            for i, source in enumerate(result.retrieval_results[:3], start=1):
                print(f"[Source {i}] {source.content_type.upper()}")
                print(f"  Page {source.page}, Score: {source.score:.4f}")
                print(f"  Section: {source.section}")
                print(f"  Content: {source.content[:150]}...")
                print()
        else:
            print("(no results)")

        _print_subsection("Context Assembled")
        print(f"Selected sources: {result.grounded_context.source_count}")
        print(result.grounded_context.formatted_context[:500] + "...")

        _print_subsection("Answer")
        print(result.answer.answer)

        _print_subsection("Grounding Checks")
        print(f"Non-empty: {result.grounding_checks.checks.get('non_empty_answer', False)}")
        print(f"Generated with context: {result.grounding_checks.checks.get('generated_with_context', False)}")
        if result.grounding_checks.numerical_report:
            print(f"Numerical grounding: {len(result.grounding_checks.numerical_report.unsupported_numbers)} unsupported numbers")
        print()

        # Verify expected modality
        expected_found = any(
            r.content_type.lower() == expected_modality.lower()
            for r in result.retrieval_results
        )
        print(f"Expected modality ({expected_modality.upper()}) found: {'YES' if expected_found else 'NO'}")

        _print_subsection("Run Metadata")
        print(f"Run ID: {result.run_id}")
        print(f"Model: {result.model}")
        print(f"Retrieval model: {result.retrieval_model}")
        print(f"Saved to: {result.saved_path}")

        return 0 if expected_found else 1
    except PipelineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def test_figure_query() -> int:
    """Test Query 3: Figure-focused question."""
    _print_section("QUERY 3 — FIGURE")

    query = "Describe the encoder-decoder architecture shown in the Transformer diagram."
    expected_modality = "figure"

    try:
        pipeline = MultimodalRAGPipeline()
        result = pipeline.query(query, top_k=5)

        _print_subsection("Query")
        print(query)

        _print_subsection("Retrieved Sources")
        if result.retrieval_results:
            modalities = list(dict.fromkeys(
                r.content_type.lower() for r in result.retrieval_results
            ))
            print(f"Count: {len(result.retrieval_results)}")
            print(f"Modalities: {', '.join(m.upper() for m in modalities)}")
            print()
            for i, source in enumerate(result.retrieval_results[:3], start=1):
                print(f"[Source {i}] {source.content_type.upper()}")
                print(f"  Page {source.page}, Score: {source.score:.4f}")
                print(f"  Section: {source.section}")
                print(f"  Content: {source.content[:150]}...")
                print()
        else:
            print("(no results)")

        _print_subsection("Context Assembled")
        print(f"Selected sources: {result.grounded_context.source_count}")
        print(result.grounded_context.formatted_context[:500] + "...")

        _print_subsection("Answer")
        print(result.answer.answer)

        _print_subsection("Grounding Checks")
        print(f"Non-empty: {result.grounding_checks.checks.get('non_empty_answer', False)}")
        print(f"Generated with context: {result.grounding_checks.checks.get('generated_with_context', False)}")
        print()

        # Verify expected modality
        expected_found = any(
            r.content_type.lower() == expected_modality.lower()
            for r in result.retrieval_results
        )
        print(f"Expected modality ({expected_modality.upper()}) found: {'YES' if expected_found else 'NO'}")

        _print_subsection("Run Metadata")
        print(f"Run ID: {result.run_id}")
        print(f"Model: {result.model}")
        print(f"Retrieval model: {result.retrieval_model}")
        print(f"Saved to: {result.saved_path}")

        return 0 if expected_found else 1
    except PipelineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def test_out_of_scope_query() -> int:
    """Test Query 4: Out-of-scope question (grounding test)."""
    _print_section("QUERY 4 — OUT-OF-SCOPE (GROUNDING TEST)")

    query = "What is the current stock price of NVIDIA?"

    try:
        pipeline = MultimodalRAGPipeline()
        result = pipeline.query(query, top_k=5)

        _print_subsection("Query")
        print(query)

        _print_subsection("Retrieved Sources")
        if result.retrieval_results:
            print(f"Count: {len(result.retrieval_results)}")
            print()
            for i, source in enumerate(result.retrieval_results[:3], start=1):
                print(f"[Source {i}] {source.content_type.upper()}")
                print(f"  Score: {source.score:.4f}")
                print()
        else:
            print("(no results)")

        _print_subsection("Answer")
        print(result.answer.answer)

        _print_subsection("Grounding Assessment")
        is_refusal = is_insufficient_context_answer(result.answer.answer)
        print(f"Contains refusal/insufficient-context markers: {is_refusal}")
        print()

        if is_refusal:
            print("✓ PASS: Pipeline correctly refused to answer with general knowledge")
        else:
            print("✗ FAIL: Pipeline may have used out-of-scope knowledge")

        _print_subsection("Run Metadata")
        print(f"Run ID: {result.run_id}")
        print(f"Saved to: {result.saved_path}")

        return 0 if is_refusal else 1
    except PipelineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def main() -> int:
    """Run all integration tests."""
    _print_section("INTEGRATION TEST: END-TO-END MULTIMODAL RAG PIPELINE")
    print("Testing on 'Attention Is All You Need' paper")
    print()

    results = []
    results.append(("Query 1 (Text)", test_text_query()))
    results.append(("Query 2 (Table)", test_table_query()))
    results.append(("Query 3 (Figure)", test_figure_query()))
    results.append(("Query 4 (Out-of-scope)", test_out_of_scope_query()))

    _print_section("INTEGRATION TEST SUMMARY")
    for label, passed in results:
        status = "PASS" if passed == 0 else "FAIL"
        print(f"{label}: {status}")
    print()

    failed = sum(1 for _, p in results if p != 0)
    if failed == 0:
        print("✓ All tests passed!")
        return 0
    else:
        print(f"✗ {failed} test(s) failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
