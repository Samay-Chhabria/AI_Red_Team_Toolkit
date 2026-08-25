"""Inspect grounded context assembly for a natural-language query.

Usage:
    python scripts/inspect_context.py "What is multi-head attention?"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.context_builder import ContextBuilder  # noqa: E402
from src.retriever import MultimodalRetriever, RetrieverError  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query", help="Natural-language query to inspect")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of retrieved candidates to inspect (defaults to RETRIEVAL_TOP_K)",
    )
    parser.add_argument(
        "--content-type",
        default=None,
        help="Optional content type filter (text, heading, table, figure, chart)",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Optional minimum similarity score filter",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        retriever = MultimodalRetriever()
        results = retriever.retrieve(
            args.query,
            top_k=args.top_k,
            content_type=args.content_type,
            min_score=args.min_score,
        )
        builder = ContextBuilder(args.query, config=retriever.config)
        context = builder.build(results, min_score=args.min_score)
    except RetrieverError as exc:
        print(f"ERROR: {exc}")
        return 1

    print("=" * 50)
    print("CONTEXT ASSEMBLY")
    print("=" * 50)
    print()
    print("Query:")
    print(context.query)
    print()
    print("Sources selected:")
    print(context.source_count)

    for index, source in enumerate(context.sources, start=1):
        print()
        print("-" * 50)
        print(f"SOURCE {index}")
        print("-" * 50)
        print()
        print("Type:")
        print(source.content_type.upper())
        print()
        print("Score:")
        print(f"{source.score:.6f}")
        print()
        print("Page:")
        print(source.page)
        print()
        print("Section:")
        print(source.section or "(none)")
        if source.subsection:
            print()
            print("Subsection:")
            print(source.subsection)
        if source.caption:
            print()
            print("Caption:")
            print(source.caption)
        print()
        print("Chunk:")
        print(source.chunk_id)
        print()
        print("Content:")
        print(source.content)

    print()
    print("=" * 50)
    print("FINAL LLM CONTEXT")
    print("=" * 50)
    print()
    print(context.formatted_context)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
