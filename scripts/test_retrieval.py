"""Integration retrieval check over the real Gemini-backed embeddings.

This script MAY call Gemini for the query embedding. It uses the shared FAISS
vector store and checks whether the expected modality appears in the top-k
retrieval results for a few representative queries.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever import MultimodalRetriever, RetrieverError  # noqa: E402

TOP_K = 5
QUERIES = [
    (
        "What is multi-head attention and why does the Transformer use it?",
        "text",
    ),
    (
        "What BLEU scores did the Transformer achieve on the English-to-German translation task?",
        "table",
    ),
    (
        "Describe the encoder-decoder architecture shown in the Transformer diagram.",
        "figure",
    ),
]


def _preview(text: str, limit: int = 120) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) > limit:
        return collapsed[: limit - 3] + "..."
    return collapsed


def main() -> int:
    print("=" * 50)
    print("RETRIEVAL EVALUATION")
    print("=" * 50)

    try:
        retriever = MultimodalRetriever()
    except RetrieverError as exc:
        print(f"\nERROR: {exc}")
        return 1

    overall_ok = True
    for index, (query, expected_content_type) in enumerate(QUERIES, start=1):
        print()
        print(f"Query {index}:")
        print(query)
        try:
            results = retriever.retrieve(query, top_k=TOP_K)
        except RetrieverError as exc:
            print(f"ERROR: {exc}")
            overall_ok = False
            continue

        top_result = results[0] if results else None
        found = next(
            (result for result in results if result.content_type == expected_content_type),
            None,
        )

        print()
        print("Top result:")
        if top_result is None:
            print("(no results)")
        else:
            print(f"Type: {top_result.content_type}")
            print(f"Page: {top_result.page}")
            print(f"Section: {top_result.section or '(none)'}")
            print(f"Score: {top_result.score:.6f}")
            print(f"Chunk: {top_result.chunk_id}")
            print(f"Content: {_preview(top_result.content)}")

        print()
        print(f"Expected modality: {expected_content_type}")
        if found is None:
            print("Found in top 5: NO")
            overall_ok = False
        else:
            print("Found in top 5: YES")
            print(f"Rank: {found.rank}")

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
