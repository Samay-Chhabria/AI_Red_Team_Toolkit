"""Display a saved pipeline run.

Usage:
    python scripts/show_run.py RUN_ID

Example:
    python scripts/show_run.py 20260810_085406_a81f
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.run_logger import RunLogger, RunLoggerError  # noqa: E402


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


def _print_run(result) -> None:
    """Display a saved run."""
    print()
    print("=" * 60)
    print("RAG RUN")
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
    print("RETRIEVED CONTEXT")
    print("-" * 60)
    if result.retrieval_results:
        print(f"Retrieved {len(result.retrieval_results)} result(s):")
        for index, source in enumerate(result.retrieval_results, start=1):
            print()
            print(f"[Source {index}]")
            print(f"  Type: {source.content_type.upper()}")
            print(f"  Score: {source.score:.6f}")
            print(f"  Rank: {source.rank}")
            print(f"  Page: {source.page}")
            print(f"  Section: {source.section or '(none)'}")
            if source.caption:
                print(f"  Caption: {source.caption}")
            print(f"  Content:")
            for line in source.content.split("\n")[:5]:
                print(f"    {line}")
            if len(source.content.split("\n")) > 5:
                print("    ...")
    else:
        print("(no results retrieved)")
    print()
    print("-" * 60)
    print("GROUNDED CONTEXT ASSEMBLED")
    print("-" * 60)
    print(f"Selected sources: {result.grounded_context.source_count}")
    print()
    lines = result.grounded_context.formatted_context.split("\n")
    for line in lines[:20]:
        print(line)
    if len(lines) > 20:
        print("...")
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
    print("METADATA")
    print("-" * 60)
    print(f"Generation model: {result.model}")
    print(f"Retrieval model: {result.retrieval_model}")
    print(f"Retrieved top-k: {result.retrieval_top_k}")
    print()
    print("=" * 60)
    print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Display a saved RAG pipeline run.",
    )
    parser.add_argument(
        "run_id",
        help="Run ID (e.g., 20260810_085406_a81f)",
    )
    args = parser.parse_args()

    try:
        logger = RunLogger()
        result = logger.load_run(args.run_id)
        _print_run(result)
        return 0
    except RunLoggerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
