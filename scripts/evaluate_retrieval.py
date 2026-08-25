"""Evaluate multimodal retrieval quality over a small curated query set.

This script measures whether the shared FAISS retrieval layer returns the
expected modality and whether simple keyword evidence appears in the retrieved
content. It also assembles grounded context for each query and saves detailed
results for later inspection.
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
from src.retrieval_evaluation import (  # noqa: E402
    QueryEvaluation,
    load_queries,
    keyword_hit_at_k,
    modality_hit_at_k,
    save_results,
    summarize,
)
from src.retriever import MultimodalRetriever, RetrieverError  # noqa: E402

DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "retrieval_queries.json"
RESULTS_PATH = PROJECT_ROOT / "data" / "evaluation" / "retrieval_results.json"
TOP_K = 5


def _format_bool(value: bool) -> str:
    return "YES" if value else "NO"


def main() -> int:
    print("=" * 50)
    print("MULTIMODAL RETRIEVAL EVALUATION")
    print("=" * 50)

    if not DATASET_PATH.exists():
        print(f"\nERROR: evaluation dataset not found: {DATASET_PATH}")
        return 1

    queries = load_queries(DATASET_PATH)
    try:
        retriever = MultimodalRetriever()
    except RetrieverError as exc:
        print(f"\nERROR: {exc}")
        return 1

    evaluations: list[QueryEvaluation] = []
    for item in queries:
        try:
            results = retriever.retrieve(item.query, top_k=TOP_K)
            context = ContextBuilder(item.query, config=retriever.config).build(results)
        except RetrieverError as exc:
            print(f"\nERROR evaluating {item.id}: {exc}")
            results = []
            context = ContextBuilder(item.query, config=retriever.config).build([])

        evaluation = QueryEvaluation(
            query_id=item.id,
            query=item.query,
            expected_modalities=list(item.expected_modalities),
            expected_keywords=list(item.expected_keywords),
            retrieved_results=results,
            selected_context=context.model_dump(mode="json"),
            hit_at_1=modality_hit_at_k(results, item.expected_modalities, 1),
            hit_at_3=modality_hit_at_k(results, item.expected_modalities, 3),
            hit_at_5=modality_hit_at_k(results, item.expected_modalities, 5),
            keyword_hit_at_1=keyword_hit_at_k(results, item.expected_keywords, 1),
            keyword_hit_at_3=keyword_hit_at_k(results, item.expected_keywords, 3),
            keyword_hit_at_5=keyword_hit_at_k(results, item.expected_keywords, 5),
        )
        evaluations.append(evaluation)

    metrics = summarize(evaluations)
    save_results(RESULTS_PATH, evaluations, metrics)

    print()
    print(f"Queries evaluated: {metrics.queries_evaluated}")
    print()
    print(f"Modality Hit@1: {metrics.modality_hit_at_1:.3f}")
    print(f"Modality Hit@3: {metrics.modality_hit_at_3:.3f}")
    print(f"Modality Hit@5: {metrics.modality_hit_at_5:.3f}")
    print()
    print(f"Keyword Hit@1: {metrics.keyword_hit_at_1:.3f}")
    print(f"Keyword Hit@3: {metrics.keyword_hit_at_3:.3f}")
    print(f"Keyword Hit@5: {metrics.keyword_hit_at_5:.3f}")

    print()
    print("-" * 50)
    print("PER-QUERY RESULTS")
    print("-" * 50)
    for item, evaluation in zip(queries, evaluations):
        top_result = evaluation.retrieved_results[0] if evaluation.retrieved_results else None
        print()
        print(f"[{item.id.upper()}]")
        print("Query:")
        print(item.query)
        print()
        print("Expected modality:")
        print(", ".join(item.expected_modalities) or "(none)")
        print()
        print("Top result:")
        if top_result is None:
            print("(no results)")
        else:
            print("Type:")
            print(top_result.content_type)
            print("Score:")
            print(f"{top_result.score:.6f}")
            print("Page:")
            print(top_result.page)
        print()
        print("Modality Hit@5:")
        print(_format_bool(evaluation.hit_at_5))
        print()
        print("Keyword Hit@5:")
        print(_format_bool(evaluation.keyword_hit_at_5))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
