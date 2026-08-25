"""Run required sample queries through the complete multimodal RAG pipeline.

Usage:
    python scripts/run_sample_queries.py

This script uses the MultimodalRAGPipeline to demonstrate:
  1. Text query: What is multi-head attention?
  2. Table query: What BLEU scores did the Transformer achieve?
  3. Figure query: Describe the encoder-decoder architecture

For each query it shows:
  - Retrieved sources and modalities
  - Assembled context
  - Generated answer
  - Grounding checks
  - Source references
  - Run ID for inspection
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.grounding_checks import is_insufficient_context_answer  # noqa: E402
from src.pipeline import MultimodalRAGPipeline, PipelineError  # noqa: E402

SAMPLE_QUERIES_PATH = PROJECT_ROOT / "data" / "evaluation" / "sample_queries.json"


def _load_sample_queries() -> list[dict]:
    payload = json.loads(SAMPLE_QUERIES_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("sample_queries.json must contain a JSON array.")
    return payload


def _retrieved_modalities(result) -> list[str]:
    """Extract unique modalities from retrieved results."""
    seen: list[str] = []
    for source in result.retrieval_results:
        modality = source.content_type.lower()
        if modality not in seen:
            seen.append(modality)
    return seen


def _modality_found(result, expected_modality: str | None) -> bool:
    """Check if expected modality was retrieved."""
    if expected_modality is None:
        return True
    return any(
        source.content_type.lower() == expected_modality.lower()
        for source in result.retrieval_results
    )


def _format_sources_section(sources, context) -> str:
    """Format answer sources for display."""
    if not sources:
        return "(no sources cited)"
    lines = []
    for answer_source in sources:
        # Find corresponding context source
        context_source = next(
            (s for s in context.sources if s.rank == answer_source.rank),
            None,
        )
        if context_source:
            lines.append(
                f"[Source {answer_source.rank}] {answer_source.content_type.upper()} "
                f"(page {answer_source.page}, score {answer_source.score:.4f})"
            )
        else:
            lines.append(
                f"[Source {answer_source.rank}] {answer_source.content_type.upper()}"
            )
    return "\n".join(lines)


def main() -> int:
    """Run sample queries through the pipeline."""
    try:
        queries = _load_sample_queries()
        pipeline = MultimodalRAGPipeline()
        summaries: list[dict] = []

        for index, item in enumerate(queries, start=1):
            query_text = item["query"]
            label = item.get("label", item.get("id", f"Query {index}"))
            expected_modality = item.get("expected_modality")
            expect_insufficient = bool(item.get("expect_insufficient_context"))

            # Execute the complete pipeline
            result = pipeline.query(query_text)

            modalities = _retrieved_modalities(result)
            top_source = (
                result.retrieval_results[0]
                if result.retrieval_results
                else None
            )
            modality_found = _modality_found(result, expected_modality)

            # Determine pass/fail
            retrieval_pass = (
                bool(result.retrieval_results)
                if not expect_insufficient
                else True
            )
            answer_pass = bool(result.answer.answer.strip())
            if expect_insufficient:
                answer_pass = is_insufficient_context_answer(result.answer.answer)

            summaries.append(
                {
                    "label": label,
                    "retrieval_pass": retrieval_pass,
                    "answer_pass": answer_pass,
                    "modality_found": modality_found,
                    "run_id": result.run_id,
                    "expected_modality": expected_modality,
                    "retrieved_modalities": modalities,
                }
            )

            # Display result
            print()
            print("=" * 60)
            print(f"QUERY {index} — {label.upper()}")
            print("=" * 60)
            print()
            print("Question:")
            print(query_text)
            print()
            print("Retrieved modalities:")
            print(", ".join(m.upper() for m in modalities) if modalities else "(none)")
            print()
            if expected_modality:
                print(f"Expected modality: {expected_modality.upper()}")
                if modality_found:
                    # Find rank of expected modality
                    expected_rank = next(
                        (i for i, s in enumerate(result.retrieval_results, start=1)
                         if s.content_type.lower() == expected_modality.lower()),
                        None,
                    )
                    if expected_rank:
                        print(f"Expected modality found at rank: {expected_rank}")
                        print("Status: PASS")
                    else:
                        print("Status: FAIL (not found)")
                else:
                    print("Status: FAIL (modality not retrieved)")
                print()

            print("Top source:")
            if top_source is None:
                print("(none)")
            else:
                print(
                    f"[Source {top_source.rank}] {top_source.content_type.upper()} "
                    f"(page {top_source.page}, score {top_source.score:.4f})"
                )
            print()
            print("Answer:")
            print(result.answer.answer)
            print()
            print("Sources:")
            print(_format_sources_section(result.answer.sources, result.grounded_context))
            print()
            print(f"Run ID: {result.run_id}")
            print()

        # Summary
        print()
        print("=" * 60)
        print("SAMPLE QUERY SUMMARY")
        print("=" * 60)
        for index, summary in enumerate(summaries[:3], start=1):
            print()
            print(f"{index}. {summary['label']}")
            print(f"   Retrieval: {'PASS' if summary['retrieval_pass'] else 'FAIL'}")
            print(f"   Answer generated: {'PASS' if summary['answer_pass'] else 'FAIL'}")
            if summary['expected_modality']:
                status = "YES" if summary['modality_found'] else "NO"
                print(f"   Expected modality ({summary['expected_modality'].upper()}) found: {status}")
                print(f"   Retrieved modalities: {', '.join(m.upper() for m in summary['retrieved_modalities'])}")
            print(f"   Run ID: {summary['run_id']}")
        print()
        print("=" * 60)
        print()

        return 0
    except PipelineError as exc:
        print(f"Pipeline error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
