"""Command-line retrieval over the shared multimodal FAISS store.

Usage:
    python scripts/retrieve.py "What is multi-head attention?"
    python scripts/retrieve.py "What is multi-head attention?" --top-k 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever import MultimodalRetriever, RetrieverError  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query", help="Natural-language query to retrieve against")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of results to return (defaults to RETRIEVAL_TOP_K)",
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
    except (RetrieverError, Exception) as exc:  # noqa: BLE001 - CLI should surface errors clearly
        print(f"ERROR: {exc}")
        return 1

    print("=" * 50)
    print("MULTIMODAL RETRIEVAL")
    print("=" * 50)
    print()
    print("Query:")
    print(args.query.strip())
    print()
    print("Top K:")
    print(args.top_k if args.top_k is not None else retriever.config.retrieval_top_k)

    if args.content_type:
        print()
        print("Content type filter:")
        print(args.content_type)
    if args.min_score is not None:
        print()
        print("Minimum score:")
        print(args.min_score)

    if not results:
        print()
        print("No results matched the requested filters.")
        return 0

    for result in results:
        print()
        print("-" * 50)
        print(f"RESULT {result.rank}")
        print("-" * 50)
        print()
        print("Score:")
        print(f"{result.score:.6f}")
        print()
        print("Type:")
        print(result.content_type)
        print()
        print("Page:")
        print(result.page)
        print()
        print("Section:")
        print(result.section or "(none)")
        if result.subsection:
            print()
            print("Subsection:")
            print(result.subsection)
        if result.caption:
            print()
            print("Caption:")
            print(result.caption)
        print()
        print("Chunk:")
        print(result.chunk_id)
        print()
        print("Content:")
        print(result.content)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
