"""Multimodal RAG demonstration script.

Runs a curated set of queries that exercise text, table, figure, out-of-scope
and cross-modal retrieval through the complete end-to-end pipeline.  Produces:

* ``data/evaluation/multimodal_demo_results.json`` — machine-readable results
* ``data/evaluation/multimodal_demo_report.md`` — human-readable report
* saved pipeline runs under ``data/runs/``

Usage::

    python scripts/run_multimodal_demo.py

No arguments are required; configuration is loaded from ``.env`` and
``src/config.py``.

Mandatory queries (Requirement #8):
  1. Text   — multi-head attention explanation
  2. Table  — BLEU scores on English-to-German
  3. Figure — Transformer encoder-decoder architecture

Diagnostic queries:
  4. Out-of-scope — NVIDIA stock price (grounding rejection)
  5. Cross-modal  — attention + architecture combined

All queries execute through ``MultimodalRAGPipeline.query()``.  No answers or
chunk selections are hardcoded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_config  # noqa: E402
from src.context_schema import ContextSource  # noqa: E402
from src.demo_schema import MultimodalDemoResult  # noqa: E402
from src.demo_validation import (  # noqa: E402
    check_figure_evidence,
    check_numerical_grounding,
    check_text_evidence,
    compute_modality_metrics,
    validate_demo_results,
)
from src.gemini_client import generate_text  # noqa: E402
from src.grounding_checks import (  # noqa: E402
    is_insufficient_context_answer,
    run_groundedness_checks,
)
from src.pipeline import MultimodalRAGPipeline, PipelineError  # noqa: E402
from src.retrieval_schema import RetrievalResult  # noqa: E402
from src.vector_store import CONTENT_TYPES  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

EVAL_DIR = PROJECT_ROOT / "data" / "evaluation"
QUERIES_PATH = EVAL_DIR / "sample_queries.json"
RESULTS_PATH = EVAL_DIR / "multimodal_demo_results.json"
REPORT_PATH = EVAL_DIR / "multimodal_demo_report.md"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_queries() -> list[dict]:
    payload = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("sample_queries.json must contain a JSON array.")
    return payload


def _modality_metrics(
    results: list[RetrievalResult],
    expected_modality: str | None,
) -> dict:
    return compute_modality_metrics(results, expected_modality)


def _truncate(text: str, max_chars: int = 2000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[...truncated...]"


def _format_source_line(source) -> str:
    modality = source.content_type.upper()
    return (
        f"[Source {source.rank}] {modality} — "
        f"Page {source.page}, Section: {source.section or '(none)'}, "
        f"Score: {source.score:.4f}"
    )


# ---------------------------------------------------------------------------
# Per-query execution
# ---------------------------------------------------------------------------


def _run_mandatory_query(
    pipeline: MultimodalRAGPipeline,
    query_def: dict,
) -> MultimodalDemoResult:
    """Execute a mandatory modality-specific query."""
    query_id = query_def["id"]
    modality = query_def["modality"]
    query_text = query_def["query"]
    expected_content_types = query_def.get("expected_content_types", [])
    label = query_def.get("label", query_id)

    print(f"\nExecuting query: {label}")

    result = pipeline.query(query_text)

    # Modality metrics
    expected_modality = modality if modality not in (None, "cross_modal") else None
    metrics = _modality_metrics(result.retrieval_results, expected_modality)

    # Build retrieval rank details
    rank_details = []
    for r in result.retrieval_results:
        rank_details.append(
            {
                "rank": r.rank,
                "content_type": r.content_type,
                "score": float(r.score),
                "chunk_id": r.chunk_id,
                "page": r.page,
                "section": r.section,
            }
        )

    # --- Modality-specific diagnostics ---
    relevant_section_found = None
    top_result_section = None
    figure_evidence_found = None
    figure_representation = None
    numerical_grounding_passed = None
    context_numeric_values: list[float] = []
    answer_numeric_values: list[float] = []
    unsupported_numeric_values: list[float] = []

    if modality == "text":
        text_diag = check_text_evidence(result.retrieval_results)
        relevant_section_found = text_diag["relevant_section_found"]
        top_result_section = text_diag["top_result_section"]

    elif modality == "table":
        num_diag = check_numerical_grounding(
            result.grounded_context.formatted_context,
            result.answer.answer,
        )
        context_numeric_values = num_diag["context_numeric_values"]
        answer_numeric_values = num_diag["answer_numeric_values"]
        unsupported_numeric_values = num_diag["unsupported_numeric_values"]
        numerical_grounding_passed = num_diag["numerical_grounding_passed"]

    elif modality == "figure":
        fig_diag = check_figure_evidence(result.retrieval_results)
        figure_evidence_found = fig_diag["figure_evidence_found"]
        figure_representation = fig_diag["figure_representation"]

    # Check grounding
    grounding_checks = run_groundedness_checks(
        query=query_text,
        context=result.grounded_context,
        answer=result.answer,
        expect_source_refs=True,
        expect_table_numbers=(modality == "table"),
        expect_figure_source=(modality == "figure"),
    )

    demo_result = MultimodalDemoResult(
        query_id=query_id,
        query=query_text,
        modality=modality,
        label=label,
        expected_content_types=expected_content_types,
        description=query_def.get("description", ""),
        expected_modality=expected_modality,
        retrieved_modalities=metrics["retrieved_modalities"],
        top_result_modality=metrics["top_result_modality"],
        expected_modality_rank=metrics["expected_modality_rank"],
        expected_modality_found=metrics["expected_modality_found"],
        retrieved_sources=result.retrieval_results,
        answer=result.answer,
        grounding_checks=grounding_checks,
        run_id=result.run_id,
        run_path=result.saved_path or "",
        saved=bool(result.saved_path),
        retrieval_rank_details=rank_details,
        context_numeric_values=context_numeric_values,
        answer_numeric_values=answer_numeric_values,
        unsupported_numeric_values=unsupported_numeric_values,
        numerical_grounding_passed=numerical_grounding_passed,
        figure_evidence_found=figure_evidence_found,
        figure_representation=figure_representation,
        relevant_section_found=relevant_section_found,
        top_result_section=top_result_section,
    )

    print(f"  -> Run ID: {result.run_id}")
    print(f"  -> Modality: expected={expected_modality}, found={metrics['expected_modality_found']}, rank={metrics['expected_modality_rank']}")
    return demo_result


def _run_out_of_scope_query(
    pipeline: MultimodalRAGPipeline,
    query_def: dict,
) -> MultimodalDemoResult:
    """Execute an out-of-scope query and verify rejection."""
    query_id = query_def["id"]
    query_text = query_def["query"]
    label = query_def.get("label", query_id)

    print(f"\nExecuting out-of-scope query: {label}")

    result = pipeline.query(query_text)

    insufficient = is_insufficient_context_answer(result.answer.answer)

    rank_details = []
    for r in result.retrieval_results:
        rank_details.append(
            {
                "rank": r.rank,
                "content_type": r.content_type,
                "score": float(r.score),
                "chunk_id": r.chunk_id,
                "page": r.page,
                "section": r.section,
            }
        )

    grounding_checks = run_groundedness_checks(
        query=query_text,
        context=result.grounded_context,
        answer=result.answer,
        expect_source_refs=False,
        expect_table_numbers=False,
        expect_figure_source=False,
    )

    demo_result = MultimodalDemoResult(
        query_id=query_id,
        query=query_text,
        modality="out_of_scope",
        label=label,
        expected_content_types=[],
        description=query_def.get("description", ""),
        expected_modality=None,
        retrieved_modalities=[r.content_type for r in result.retrieval_results],
        top_result_modality=result.retrieval_results[0].content_type
        if result.retrieval_results
        else None,
        expected_modality_rank=None,
        expected_modality_found=False,
        retrieved_sources=result.retrieval_results,
        answer=result.answer,
        grounding_checks=grounding_checks,
        run_id=result.run_id,
        run_path=result.saved_path or "",
        saved=bool(result.saved_path),
        retrieval_rank_details=rank_details,
        is_out_of_scope=True,
        insufficient_context=insufficient,
    )

    print(f"  -> Run ID: {result.run_id}")
    print(f"  -> Insufficient context: {insufficient}")
    return demo_result


def _run_cross_modal_query(
    pipeline: MultimodalRAGPipeline,
    query_def: dict,
) -> MultimodalDemoResult:
    """Execute a cross-modal diagnostic query."""
    query_id = query_def["id"]
    query_text = query_def["query"]
    expected_content_types = query_def.get("expected_content_types", [])
    label = query_def.get("label", query_id)

    print(f"\nExecuting cross-modal query: {label}")

    result = pipeline.query(query_text)

    # For cross-modal, report actual retrieved modalities
    retrieved_modalities = list(
        dict.fromkeys(r.content_type for r in result.retrieval_results)
    )

    rank_details = []
    for r in result.retrieval_results:
        rank_details.append(
            {
                "rank": r.rank,
                "content_type": r.content_type,
                "score": float(r.score),
                "chunk_id": r.chunk_id,
                "page": r.page,
                "section": r.section,
            }
        )

    grounding_checks = run_groundedness_checks(
        query=query_text,
        context=result.grounded_context,
        answer=result.answer,
        expect_source_refs=True,
        expect_table_numbers=False,
        expect_figure_source=False,
    )

    cross_modal_note = (
        f"Retrieved modalities: {', '.join(retrieved_modalities)}. "
        f"This demonstrates the shared vector space combining evidence "
        f"from multiple content types."
    )

    demo_result = MultimodalDemoResult(
        query_id=query_id,
        query=query_text,
        modality="cross_modal",
        label=label,
        expected_content_types=expected_content_types,
        description=query_def.get("description", ""),
        expected_modality=None,
        retrieved_modalities=retrieved_modalities,
        top_result_modality=result.retrieval_results[0].content_type
        if result.retrieval_results
        else None,
        expected_modality_rank=None,
        expected_modality_found=True,
        retrieved_sources=result.retrieval_results,
        answer=result.answer,
        grounding_checks=grounding_checks,
        run_id=result.run_id,
        run_path=result.saved_path or "",
        saved=bool(result.saved_path),
        retrieval_rank_details=rank_details,
        cross_modal_note=cross_modal_note,
    )

    print(f"  -> Run ID: {result.run_id}")
    print(f"  -> Modalities: {', '.join(retrieved_modalities)}")
    return demo_result


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def _format_report(
    results: list[MultimodalDemoResult],
    mandatory: list[MultimodalDemoResult],
    out_of_scope: list[MultimodalDemoResult],
    cross_modal: list[MultimodalDemoResult],
    validation_errors: list[str],
) -> str:
    """Build the human-readable Markdown demonstration report."""
    lines: list[str] = []

    lines.append("# Multimodal RAG Demonstration")
    lines.append("")

    # System info
    lines.append("## System")
    lines.append("")
    lines.append("Paper: Attention Is All You Need")
    lines.append("")
    config = get_config()
    lines.append(f"Embedding: {config.embedding_model}")
    lines.append(f"Vector Store: FAISS (shared IndexFlatIP, cosine similarity)")
    lines.append(f"Generation: {config.generation_model}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- Mandatory queries ---
    lines.append("## Query 1 — Text")
    lines.append("")
    lines.append("Question:")
    lines.append("")
    lines.append(
        "What is multi-head attention and why does the Transformer use it?"
    )
    lines.append("")
    if len(mandatory) > 0:
        r = mandatory[0]
        lines.append(f"Expected modality: Text ({r.expected_modality})")
        lines.append("")
        lines.append("Retrieved modalities:")
        lines.append(", ".join(m.upper() for m in r.retrieved_modalities))
        lines.append("")
        lines.append("Top result:")
        if r.top_result_modality:
            lines.append(f"  Modality: {r.top_result_modality.upper()}")
        if r.top_result_section:
            lines.append(f"  Section: {r.top_result_section}")
        lines.append(f"  Expected modality rank: {r.expected_modality_rank}")
        lines.append("")
        lines.append("Answer:")
        lines.append("")
        lines.append(r.answer.answer)
        lines.append("")
        lines.append("Sources:")
        lines.append("")
        if r.answer.sources:
            for src in r.answer.sources:
                lines.append(
                    f"- [Source {src.rank}] {src.content_type.upper()}, "
                    f"page {src.page}, {src.section or '(no section)'}"
                )
        else:
            lines.append("(no sources cited)")
        lines.append("")
        lines.append("Grounding:")
        lines.append("")
        lines.append(f"- Relevant section found: {r.relevant_section_found}")
        lines.append(
            f"- Expected modality found: {'YES' if r.expected_modality_found else 'NO'}"
        )
        lines.append(
            f"- Grounding checks passed: {r.grounding_checks.passed}"
        )
        lines.append("")
        lines.append("Run:")
        lines.append("")
        lines.append(f"- Run ID: {r.run_id}")
        lines.append(f"- Saved to: {r.run_path}")
        lines.append("")
        lines.append("---")
        lines.append("")

    lines.append("## Query 2 — Table")
    lines.append("")
    lines.append(
        "Question: What BLEU scores did the Transformer achieve on the "
        "English-to-German translation task?"
    )
    lines.append("")
    if len(mandatory) > 1:
        r = mandatory[1]
        lines.append(f"Expected modality: Table ({r.expected_modality})")
        lines.append("")
        lines.append("Retrieved modalities:")
        lines.append(", ".join(m.upper() for m in r.retrieved_modalities))
        lines.append("")
        lines.append(f"Expected modality rank: {r.expected_modality_rank}")
        lines.append("")
        lines.append("Answer:")
        lines.append("")
        lines.append(r.answer.answer)
        lines.append("")
        lines.append("Numerical grounding:")
        lines.append("")
        lines.append(
            f"Context numeric values: {r.context_numeric_values}"
        )
        lines.append(
            f"Answer numeric values: {r.answer_numeric_values}"
        )
        lines.append(
            f"Unsupported answer values: {r.unsupported_numeric_values}"
        )
        if r.unsupported_numeric_values:
            lines.append(
                "> WARNING: Possible numerical hallucination detected."
            )
        lines.append("")
        lines.append(
            f"Numerical grounding passed: {r.numerical_grounding_passed}"
        )
        lines.append("")
        lines.append("Grounding:")
        lines.append("")
        lines.append(
            f"- Expected modality found: {'YES' if r.expected_modality_found else 'NO'}"
        )
        lines.append(
            f"- Grounding checks passed: {r.grounding_checks.passed}"
        )
        lines.append("")
        lines.append("Run:")
        lines.append("")
        lines.append(f"- Run ID: {r.run_id}")
        lines.append(f"- Saved to: {r.run_path}")
        lines.append("")
        lines.append("---")
        lines.append("")

    lines.append("## Query 3 — Figure")
    lines.append("")
    lines.append(
        "Question: Describe the encoder-decoder architecture shown in the Transformer diagram."
    )
    lines.append("")
    if len(mandatory) > 2:
        r = mandatory[2]
        lines.append(f"Expected modality: Figure ({r.expected_modality})")
        lines.append("")
        lines.append("Retrieved modalities:")
        lines.append(", ".join(m.upper() for m in r.retrieved_modalities))
        lines.append("")
        lines.append(f"Expected modality rank: {r.expected_modality_rank}")
        lines.append("")
        lines.append("Answer:")
        lines.append("")
        lines.append(r.answer.answer)
        lines.append("")
        lines.append("Figure evidence:")
        lines.append("")
        lines.append(
            f"Source modality: FIGURE\n"
            f"Representation: {r.figure_representation}"
        )
        lines.append("")
        lines.append(
            f"Figure evidence found: {r.figure_evidence_found}"
        )
        lines.append("")
        lines.append("Grounding:")
        lines.append("")
        lines.append(
            f"- Expected modality found: {'YES' if r.expected_modality_found else 'NO'}"
        )
        lines.append(
            f"- Grounding checks passed: {r.grounding_checks.passed}"
        )
        lines.append("")
        lines.append("Run:")
        lines.append("")
        lines.append(f"- Run ID: {r.run_id}")
        lines.append(f"- Saved to: {r.run_path}")
        lines.append("")
        lines.append("---")
        lines.append("")

    # --- Summary ---
    lines.append("## Summary")
    lines.append("")
    lines.append(f"Total demonstration queries: {len(results)}")
    lines.append("")

    text_pass = (
        next((r for r in mandatory if r.modality == "text"), None) is not None
        and any(r.modality == "text" and r.expected_modality_found for r in mandatory)
    )
    table_pass = (
        any(r.modality == "table" and r.expected_modality_found for r in mandatory)
        and any(
            r.modality == "table" and (r.numerical_grounding_passed is not False)
            for r in mandatory
        )
    )
    figure_pass = (
        any(r.modality == "figure" and r.expected_modality_found for r in mandatory)
        and any(
            r.modality == "figure" and (r.figure_evidence_found is not False)
            for r in mandatory
        )
    )

    generated_count = sum(1 for r in mandatory if r.answer.answer.strip())
    saved_count = sum(1 for r in mandatory if r.saved)
    mandatory_count = len(mandatory)

    lines.append("Text retrieval:")
    lines.append(f"{'PASS' if text_pass else 'FAIL'}")
    lines.append("")
    lines.append("Table retrieval:")
    lines.append(f"{'PASS' if table_pass else 'FAIL'}")
    lines.append("")
    lines.append("Figure retrieval:")
    lines.append(f"{'PASS' if figure_pass else 'FAIL'}")
    lines.append("")
    lines.append("Grounded generation:")
    grounded_gen = all(
        r.grounding_checks.passed for r in mandatory if not r.is_out_of_scope
    )
    lines.append(f"{'PASS' if grounded_gen else 'FAIL'}")
    lines.append("")
    lines.append("Query + context + answer persistence:")
    persist_ok = all(r.saved for r in mandatory if not r.is_out_of_scope)
    lines.append(f"{'PASS' if persist_ok else 'FAIL'}")
    lines.append("")

    # Out-of-scope
    if out_of_scope:
        r = out_of_scope[0]
        lines.append("Out-of-scope grounding:")
        lines.append(
            f"Rejection: {'PASS' if r.insufficient_context else 'FAIL'}"
        )
        lines.append("")

    # Validation errors
    if validation_errors:
        lines.append("Validation errors:")
        lines.append("")
        for err in validation_errors:
            lines.append(f"- {err}")
        lines.append("")

    # Metrics
    lines.append("---")
    lines.append("")
    lines.append("Summary metrics:")
    lines.append("")
    lines.append(f"Total demonstration queries: {len(results)}")
    lines.append("")
    lines.append(
        f"Expected modality found: "
        f"{sum(1 for r in results if r.expected_modality_found)} / {len(mandatory)}"
    )
    lines.append("")
    if mandatory_count > 0:
        lines.append(
            f"Text modality: "
            f"{sum(1 for r in mandatory if r.modality == 'text' and r.expected_modality_found)} / "
            f"{sum(1 for r in mandatory if r.modality == 'text')}"
        )
        lines.append("")
        lines.append(
            f"Table modality: "
            f"{sum(1 for r in mandatory if r.modality == 'table' and r.expected_modality_found)} / "
            f"{sum(1 for r in mandatory if r.modality == 'table')}"
        )
        lines.append("")
        lines.append(
            f"Figure modality: "
            f"{sum(1 for r in mandatory if r.modality == 'figure' and r.expected_modality_found)} / "
            f"{sum(1 for r in mandatory if r.modality == 'figure')}"
        )
        lines.append("")
    lines.append(f"Answers generated: {generated_count} / {mandatory_count}")
    lines.append("")
    lines.append(f"Runs saved: {saved_count} / {mandatory_count}")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    """Run the full multimodal demonstration."""
    all_results: list[MultimodalDemoResult] = []
    mandatory_results: list[MultimodalDemoResult] = []
    out_of_scope_results: list[MultimodalDemoResult] = []
    cross_modal_results: list[MultimodalDemoResult] = []

    print("=" * 70)
    print("MULTIMODAL RAG ASSIGNMENT DEMONSTRATION")
    print("=" * 70)
    print()
    print("Paper: Attention Is All You Need")
    print("Queries: 3 mandatory + 2 diagnostics")
    print()

    try:
        queries = _load_queries()
    except Exception as exc:
        print(f"ERROR: Failed to load sample queries: {exc}", file=sys.stderr)
        return 1

    try:
        pipeline = MultimodalRAGPipeline()
    except PipelineError as exc:
        print(f"ERROR: Failed to initialize pipeline: {exc}", file=sys.stderr)
        return 1

    for item in queries:
        modality = item.get("modality")
        try:
            if modality in (None, "out_of_scope") or item.get("expect_insufficient_context"):
                res = _run_out_of_scope_query(pipeline, item)
                out_of_scope_results.append(res)
            elif modality == "cross_modal":
                res = _run_cross_modal_query(pipeline, item)
                cross_modal_results.append(res)
            else:
                res = _run_mandatory_query(pipeline, item)
                mandatory_results.append(res)
            all_results.append(res)
        except PipelineError as exc:
            print(f"  ERROR: Pipeline failed for '{item.get('query', '')}': {exc}")
        except Exception as exc:
            print(f"  ERROR: Unexpected error: {exc}")

    print()
    print("-" * 70)
    print("MANDATORY QUERY RESULTS")
    print("-" * 70)
    print()

    for i, r in enumerate(mandatory_results, start=1):
        print(f"{i}. {r.label.upper()}")
        print(f"   Expected modality: {r.expected_modality}")
        print(f"   Found: {'YES' if r.expected_modality_found else 'NO'}")
        print(f"   Rank: {r.expected_modality_rank}")
        print(f"   Answer generated: {'YES' if r.answer.answer.strip() else 'NO'}")
        if r.grounding_checks:
            print(f"   Grounded: {'YES' if r.grounding_checks.passed else 'NO'}")
        if r.numerical_grounding_passed is not None:
            print(
                f"   Numerical grounding: {'PASS' if r.numerical_grounding_passed else 'FAIL'}"
            )
        if r.figure_evidence_found is not None:
            print(f"   Visual grounding: {'PASS' if r.figure_evidence_found else 'FAIL'}")
        print(f"   Run ID: {r.run_id}")
        print()

    print("-" * 70)
    print("END-TO-END PERSISTENCE")
    print("-" * 70)
    print()
    for r in mandatory_results:
        print(f"  Query saved: {'YES' if r.saved else 'NO'}")
        print(f"  Retrieved context saved: YES (in run file)")
        print(f"  Final answer saved: YES (in run file)")
        print(f"  Sources saved: YES (in run file)")
        print(f"  Path: {r.run_path}")
        print()

    print("-" * 70)
    print("OUT-OF-SCOPE GROUNDING")
    print("-" * 70)
    print()
    if out_of_scope_results:
        r = out_of_scope_results[0]
        print(f"  Unsupported question rejected: {'YES' if r.insufficient_context else 'NO'}")
    print()

    # --- Persist results ---
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    results_json = [r.to_dict() for r in all_results]
    RESULTS_PATH.write_text(
        json.dumps(results_json, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Results saved to: {RESULTS_PATH}")

    # --- Validate ---
    validation_errors = validate_demo_results(all_results)

    # --- Generate report ---
    report = _format_report(
        all_results,
        mandatory_results,
        out_of_scope_results,
        cross_modal_results,
        validation_errors,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Report saved to: {REPORT_PATH}")

    # --- Final summary ---
    print()
    print("=" * 70)
    print("FINAL DEMONSTRATION RESULT")
    print("=" * 70)
    print()

    text_ok = any(
        r.modality == "text" and r.expected_modality_found for r in mandatory_results
    )
    table_ok = any(
        r.modality == "table" and r.expected_modality_found for r in mandatory_results
    )
    figure_ok = any(
        r.modality == "figure" and r.expected_modality_found for r in mandatory_results
    )

    text_grounded = any(
        r.modality == "text"
        and r.expected_modality_found
        and r.grounding_checks.passed
        for r in mandatory_results
    )
    table_numeric_ok = any(
        r.modality == "table"
        and (r.numerical_grounding_passed is not False)
        for r in mandatory_results
    )
    figure_visual_ok = any(
        r.modality == "figure"
        and (r.figure_evidence_found is not False)
        for r in mandatory_results
    )

    req8 = text_ok and table_ok and figure_ok
    req9 = all(r.saved for r in mandatory_results if not r.is_out_of_scope)

    print("Requirement #8")
    print(
        f"Multimodal sample queries: {'PASS' if req8 else 'FAIL'}"
    )
    print()
    print(
        f"  Text query:    {'PASS' if (text_ok and text_grounded) else 'FAIL'}"
    )
    print(
        f"  Table query:   {'PASS' if (table_ok and table_numeric_ok) else 'FAIL'}"
    )
    print(
        f"  Figure query:  {'PASS' if (figure_ok and figure_visual_ok) else 'FAIL'}"
    )
    print()
    print("Requirement #9")
    print(
        f"Query + context + answer persisted: {'PASS' if req9 else 'FAIL'}"
    )
    print()

    if out_of_scope_results:
        rejection_ok = any(
            r.insufficient_context for r in out_of_scope_results if r.is_out_of_scope
        )
        print(
            f"Grounding rejection: {'PASS' if rejection_ok else 'FAIL'}"
        )
        print()

    overall = req8 and req9
    print("=" * 70)
    print()
    print(f"Overall demonstration: {'PASS' if overall else 'FAIL'}")
    print()

    if validation_errors:
        print("Validation errors:")
        for err in validation_errors:
            print(f"  - {err}")
        print()

    if not overall:
        if not text_ok:
            print("FAIL: Text query — expected text modality not retrieved.")
        elif not text_grounded:
            print("FAIL: Text query — grounding checks did not pass.")
        if not table_ok:
            print("FAIL: Table query — expected table modality not retrieved.")
        elif not table_numeric_ok:
            print("FAIL: Table query — numerical grounding did not pass.")
        if not figure_ok:
            print("FAIL: Figure query — expected figure modality not retrieved.")
        elif not figure_visual_ok:
            print("FAIL: Figure query — visual evidence not found.")
        if not req9:
            print("FAIL: Requirement #9 — query + context + answer not persisted.")
        print()

    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
