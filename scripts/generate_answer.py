"""End-to-end grounded answer generation for a natural-language query.

Usage:
    python scripts/generate_answer.py "What is multi-head attention and why does the Transformer use it?"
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
from src.generator import (  # noqa: E402
    GeneratorError,
    GroundedAnswerGenerator,
    format_sources_section,
    save_answer_record,
)
from src.retriever import MultimodalRetriever, RetrieverError  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query", help="Natural-language question about the paper")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of retrieved candidates (defaults to RETRIEVAL_TOP_K)",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Optional minimum similarity score filter",
    )
    return parser


def _print_context(context) -> None:
    if not context.sources:
        print("(no retrieved sources)")
        return
    for source in context.sources:
        print(f"[Source {source.rank}]")
        print(f"Content Type: {source.content_type.upper()}")
        print(f"Page: {source.page}")
        if source.section:
            print(f"Section: {source.section}")
        if source.caption:
            print(f"Caption: {source.caption}")
        print()
        if source.content_type in {"figure", "chart"}:
            print("Visual Description:")
        else:
            print("Content:")
        print(source.content)
        print()


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        retriever = MultimodalRetriever()
        top_k = args.top_k if args.top_k is not None else retriever.config.retrieval_top_k
        results = retriever.retrieve(
            args.query,
            top_k=top_k,
            min_score=args.min_score,
        )
        builder = ContextBuilder(args.query, config=retriever.config)
        context = builder.build(results, min_score=args.min_score)
        generator = GroundedAnswerGenerator(config=retriever.config)
        answer = generator.generate(query=args.query, context=context)
        log_path = save_answer_record(
            query=args.query,
            context=context,
            answer=answer,
            top_k=top_k,
        )
    except (RetrieverError, GeneratorError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print("=" * 50)
    print("GROUNDED RAG ANSWER")
    print("=" * 50)
    print()
    print("Question:")
    print(answer.query)
    print()
    print("-" * 50)
    print("RETRIEVED CONTEXT")
    print("-" * 50)
    print()
    _print_context(context)
    print("-" * 50)
    print("ANSWER")
    print("-" * 50)
    print()
    print(answer.answer)
    print()
    print("-" * 50)
    print("SOURCES")
    print("-" * 50)
    print()
    print(format_sources_section(answer.sources, context))
    print()
    print(f"Saved run log: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
