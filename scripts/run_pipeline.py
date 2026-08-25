"""Command-line interface for the multimodal RAG pipeline.

Usage:
    python scripts/run_pipeline.py "What is multi-head attention?"
    python scripts/run_pipeline.py "What BLEU scores..." --top-k 5
    python scripts/run_pipeline.py --interactive

The default mode runs a single query and displays the result.
Interactive mode allows multiple queries without reloading components.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import MultimodalRAGPipeline, PipelineError  # noqa: E402


def _format_sources(result) -> str:
    """Format retrieved sources for display."""
    lines = []
    for index, source in enumerate(result.retrieval_results, start=1):
        lines.append("")
        lines.append(f"[Source {index}]")
        lines.append(f"Type: {source.content_type.upper()}")
        lines.append(f"Score: {source.score:.6f}")
        lines.append(f"Page: {source.page}")
        lines.append(f"Section: {source.section or '(none)'}")
        if source.caption:
            lines.append(f"Caption: {source.caption}")
        lines.append("")
        lines.append("Content:")
        lines.append(source.content[:500] + ("..." if len(source.content) > 500 else ""))
    return "\n".join(lines)


def _format_grounding_checks(checks) -> str:
    """Format grounding checks for display."""
    lines = []
    lines.append("Checks:")
    for check_name, passed in checks.checks.items():
        status = "PASS" if passed else "FAIL"
        lines.append(f"  {check_name}: {status}")
    if checks.messages:
        lines.append("Messages:")
        for msg in checks.messages:
            lines.append(f"  - {msg}")
    if checks.numerical_report:
        report = checks.numerical_report
        lines.append("Numerical grounding:")
        lines.append(f"  Context numbers: {report.context_numbers}")
        lines.append(f"  Answer numbers: {report.answer_numbers}")
        if report.unsupported_numbers:
            lines.append(f"  Unsupported numbers: {report.unsupported_numbers}")
    return "\n".join(lines)


def _print_result(result) -> None:
    """Display a pipeline result in human-readable format."""
    print()
    print("=" * 60)
    print("MULTIMODAL RAG PIPELINE")
    print("=" * 60)
    print()
    print(f"Run ID: {result.run_id}")
    print(f"Timestamp: {result.timestamp.isoformat()}")
    print()
    print("-" * 60)
    print("QUERY")
    print("-" * 60)
    print(result.query)
    print()
    print("-" * 60)
    print("RETRIEVED SOURCES")
    print("-" * 60)
    if result.retrieval_results:
        print(f"Found {len(result.retrieval_results)} result(s)")
        _modalities = list(dict.fromkeys(
            r.content_type.lower() for r in result.retrieval_results
        ))
        print(f"Modalities: {', '.join(m.upper() for m in _modalities)}")
        print()
        for index, source in enumerate(result.retrieval_results, start=1):
            print(f"[Source {index}]")
            print(f"  Type: {source.content_type.upper()}")
            print(f"  Score: {source.score:.6f}")
            print(f"  Page: {source.page}")
            print(f"  Section: {source.section or '(none)'}")
            if source.caption:
                print(f"  Caption: {source.caption}")
            print(f"  Content: {source.content[:300]}...")
            print()
    else:
        print("(no relevant results found)")
    print()
    print("-" * 60)
    print("GROUNDED CONTEXT")
    print("-" * 60)
    print(f"Selected sources: {result.grounded_context.source_count}")
    print()
    print(result.grounded_context.formatted_context[:1000] + "...")
    print()
    print("-" * 60)
    print("FINAL ANSWER")
    print("-" * 60)
    print(result.answer.answer)
    print()
    print("-" * 60)
    print("SOURCES")
    print("-" * 60)
    if result.answer.sources:
        for source in result.answer.sources:
            print(f"[Source {source.rank}] {source.content_type.upper()}")
            print(f"  Page: {source.page}, Score: {source.score:.6f}")
    else:
        print("(no sources cited)")
    print()
    print("-" * 60)
    print("GROUNDING CHECKS")
    print("-" * 60)
    print(_format_grounding_checks(result.grounding_checks))
    print()
    print("-" * 60)
    print("RUN SAVED TO")
    print("-" * 60)
    print(result.saved_path)
    print()
    print("=" * 60)
    print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the multimodal RAG pipeline on a query.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single query
  python scripts/run_pipeline.py "What is multi-head attention?"

  # With custom top-k
  python scripts/run_pipeline.py "What is multi-head attention?" --top-k 10

  # Interactive mode
  python scripts/run_pipeline.py --interactive
        """,
    )
    parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="Natural-language question about the paper.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override default retrieval_top_k.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive mode: ask multiple questions without reloading.",
    )
    args = parser.parse_args()

    try:
        pipeline = MultimodalRAGPipeline()

        if args.interactive:
            return _interactive_mode(pipeline)
        else:
            if args.query is None:
                parser.print_help()
                return 1
            result = pipeline.query(args.query, top_k=args.top_k)
            _print_result(result)
            return 0
    except PipelineError as exc:
        print(f"Pipeline error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1


def _interactive_mode(pipeline: MultimodalRAGPipeline) -> int:
    """Run the pipeline in interactive query mode."""
    print()
    print("=" * 60)
    print("MULTIMODAL RAG")
    print("=" * 60)
    print()
    print("Ask a question about Attention Is All You Need.")
    print("Type 'exit' to quit.")
    print()

    while True:
        try:
            query = input("Query: ").strip()
            if query.lower() == "exit":
                print("Goodbye!")
                return 0
            if not query:
                continue
            result = pipeline.query(query)
            _print_result(result)
        except PipelineError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            print()
        except KeyboardInterrupt:
            print()
            print("Interrupted. Goodbye!")
            return 0
        except Exception as exc:
            print(f"Unexpected error: {exc}", file=sys.stderr)
            print()


if __name__ == "__main__":
    raise SystemExit(main())
