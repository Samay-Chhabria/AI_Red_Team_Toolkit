"""Validation utilities for multimodal demonstration results.

These pure-Python checks verify that a :class:`MultimodalDemoResult` satisfies
the completeness and evidence requirements of the assignment. They do NOT call
any external APIs (Gemini, FAISS) and are safe to use in unit tests.

Key checks
----------
- Required fields are present (query, answer, context, run_id, run_path).
- Retrieval results exist when expected.
- Expected modality detection is recorded.
- Table queries have numerical grounding diagnostics.
- Figure queries have visual evidence metadata.
- Modality retrieval failures are correctly reported as found=False.
- No hardcoded answer is required (validation is structural only).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from src.demo_schema import MultimodalDemoResult


class DemoValidationError(RuntimeError):
    """Raised when a demonstration result fails structural validation."""


# ---------------------------------------------------------------------------
# Core structural validation
# ---------------------------------------------------------------------------


def validate_demo_result(result: MultimodalDemoResult) -> None:
    """Validate a single demonstration result.

    Checks that all required fields are populated, the run file exists on
    disk, and modality-specific diagnostics are present when expected.

    Args:
        result: The demonstration result to validate.

    Raises:
        DemoValidationError: When any required check fails.
    """
    _check_required_fields(result)
    _check_run_file_exists(result)
    _check_modality_information(result)
    _check_modality_specific(result)
    _check_grounding(result)


def _check_required_fields(result: MultimodalDemoResult) -> None:
    """Verify core fields are present and non-empty."""
    if not result.query_id or not result.query_id.strip():
        raise DemoValidationError("query_id is missing or empty.")
    if not result.query or not result.query.strip():
        raise DemoValidationError("query is missing or empty.")
    if not result.run_id or not result.run_id.strip():
        raise DemoValidationError("run_id is missing or empty.")
    if result.saved and (not result.run_path or not result.run_path.strip()):
        raise DemoValidationError("run_path is missing but saved=True.")


def _check_run_file_exists(result: MultimodalDemoResult) -> None:
    """Verify the saved run file exists on disk."""
    if not result.saved:
        return
    path = Path(result.run_path)
    if not path.exists():
        raise DemoValidationError(
            f"Saved run file does not exist: {result.run_path}"
        )
    if not path.is_file():
        raise DemoValidationError(
            f"Run path is not a file: {result.run_path}"
        )


def _check_modality_information(result: MultimodalDemoResult) -> None:
    """Verify expected modality metadata is populated."""
    if result.expected_modality is not None and not result.expected_modality.strip():
        raise DemoValidationError("expected_modality is blank when it should be set.")

    if not result.retrieved_modalities and not result.is_out_of_scope:
        # For non-out-of-scope queries we should have modality info
        if result.expected_modality and result.expected_modality != "cross_modal":
            raise DemoValidationError(
                "retrieved_modalities is empty for a non-out-of-scope query."
            )

    if not result.retrieval_rank_details and not result.is_out_of_scope:
        if result.expected_modality and result.expected_modality != "cross_modal":
            raise DemoValidationError(
                "retrieval_rank_details is empty for a non-out-of-scope query."
            )


def _check_modality_specific(result: MultimodalDemoResult) -> None:
    """Verify modality-specific diagnostics."""
    # Table queries must have numerical grounding
    if result.modality == "table" or (result.expected_modality == "table"):
        if result.numerical_grounding_passed is None:
            raise DemoValidationError(
                "Table query must have numerical_grounding_passed set."
            )

    # Figure queries must have visual evidence metadata
    if result.modality == "figure" or (result.expected_modality == "figure"):
        if result.figure_evidence_found is None:
            raise DemoValidationError(
                "Figure query must have figure_evidence_found set."
            )
        if result.figure_representation is None:
            raise DemoValidationError(
                "Figure query must have figure_representation set "
                "(e.g., 'Gemini visual description')."
            )


def _check_grounding(result: MultimodalDemoResult) -> None:
    """Verify grounding checks are present."""
    if result.grounding_checks is None:
        raise DemoValidationError("grounding_checks is None.")


# ---------------------------------------------------------------------------
# Batch validation
# ---------------------------------------------------------------------------


def validate_demo_results(results: list[MultimodalDemoResult]) -> list[str]:
    """Validate a list of demonstration results.

    Returns a list of error strings (empty means all passed).
    Does not raise; collects all failures.

    Args:
        results: List of demonstration results to validate.

    Returns:
        List of error message strings. Empty when all valid.
    """
    errors: list[str] = []
    for result in results:
        try:
            validate_demo_result(result)
        except DemoValidationError as exc:
            errors.append(f"[{result.query_id}] {exc}")
    return errors


# ---------------------------------------------------------------------------
# Modality detection helpers (pure computation from retrieval results)
# ---------------------------------------------------------------------------


def compute_modality_metrics(
    results: list[RetrievalResult],
    expected_modality: str | None,
) -> dict[str, Any]:
    """Compute modality retrieval metrics from ranked results.

    Pure computation; no external calls.

    Args:
        results: Ranked retrieval results.
        expected_modality: The content type expected for this query.

    Returns:
        Dictionary with retrieved_modalities, top_result_modality,
        expected_modality_rank, expected_modality_found.
    """
    from src.retrieval_schema import RetrievalResult  # local import for type safety

    retrieved_modalities: list[str] = []
    top_result_modality: str | None = None
    expected_modality_rank: int | None = None

    for result in results:
        ct = result.content_type
        retrieved_modalities.append(ct)
        if top_result_modality is None:
            top_result_modality = ct
        if expected_modality and ct == expected_modality and expected_modality_rank is None:
            expected_modality_rank = result.rank

    expected_modality_found = (
        expected_modality in retrieved_modalities if expected_modality else False
    )

    return {
        "retrieved_modalities": retrieved_modalities,
        "top_result_modality": top_result_modality,
        "expected_modality_rank": expected_modality_rank,
        "expected_modality_found": expected_modality_found,
    }


def check_numerical_grounding(
    context_text: str,
    answer_text: str,
) -> dict[str, Any]:
    """Check numerical traceability between context and answer.

    Pure computation; uses the project's existing numerical grounding logic.

    Args:
        context_text: The rendered context string.
        answer_text: The generated answer string.

    Returns:
        Dictionary with context_numeric_values, answer_numeric_values,
        unsupported_numeric_values, numerical_grounding_passed.
    """
    from src.grounding_checks import find_unsupported_numbers  # noqa: PLC0415

    report = find_unsupported_numbers(context_text, answer_text)

    return {
        "context_numeric_values": report.context_numbers,
        "answer_numeric_values": report.answer_numbers,
        "unsupported_numeric_values": report.unsupported_numbers,
        "numerical_grounding_passed": not report.has_unsupported_numbers,
    }


def check_figure_evidence(
    results: list[RetrievalResult],
) -> dict[str, Any]:
    """Check whether figure/visual evidence was retrieved.

    Args:
        results: Ranked retrieval results.

    Returns:
        Dictionary with figure_evidence_found and figure_representation.
    """
    figure_types = {"figure", "chart"}
    figure_found = any(r.content_type in figure_types for r in results)

    if figure_found:
        for r in results:
            if r.content_type in figure_types:
                if r.content and "Visual Description:" in r.content:
                    representation = "Gemini visual description"
                    break
                elif r.content:
                    representation = f"figure content ({r.content_type})"
                    break
                else:
                    representation = f"figure chunk ({r.content_type})"
                    break
        else:
            representation = "figure content"
    else:
        representation = None

    return {
        "figure_evidence_found": figure_found,
        "figure_representation": representation,
    }


def check_text_evidence(
    results: list[RetrievalResult],
    expected_section_keywords: list[str] | None = None,
) -> dict[str, Any]:
    """Check whether relevant text/section evidence was retrieved.

    Args:
        results: Ranked retrieval results.
        expected_section_keywords: Keywords to look for in section names.
            Defaults to ["Multi-Head Attention"].

    Returns:
        Dictionary with relevant_section_found and top_result_section.
    """
    if expected_section_keywords is None:
        expected_section_keywords = ["Multi-Head Attention"]

    top_result_section = results[0].section if results else None

    relevant_section_found = False
    for result in results:
        section_lower = result.section.lower()
        for keyword in expected_section_keywords:
            if keyword.lower() in section_lower:
                relevant_section_found = True
                break

    return {
        "relevant_section_found": relevant_section_found,
        "top_result_section": top_result_section,
    }
