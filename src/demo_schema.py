"""Structured schema for multimodal demonstration results.

Each :class:`MultimodalDemoResult` captures the full evidence chain for one
demonstration query so the final report is reproducible and auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.answer_schema import GroundedAnswer
from src.context_schema import GroundedContext
from src.grounding_checks import GroundednessCheckResult
from src.retrieval_schema import RetrievalResult


@dataclass
class MultimodalDemoResult:
    """Complete, structured result from one demonstration query execution."""

    query_id: str
    query: str
    modality: str | None
    label: str
    expected_content_types: list[str]
    description: str

    expected_modality: str | None
    retrieved_modalities: list[str]
    top_result_modality: str | None
    expected_modality_rank: int | None
    expected_modality_found: bool

    retrieved_sources: list[RetrievalResult]
    answer: GroundedAnswer
    grounding_checks: GroundednessCheckResult

    run_id: str
    run_path: str
    saved: bool = True

    # Modality verification diagnostics
    retrieval_rank_details: list[dict[str, Any]] = field(default_factory=list)

    # Optional cross-modal diagnostics
    cross_modal_note: str | None = None

    # Optional out-of-scope flag
    is_out_of_scope: bool = False
    insufficient_context: bool = False

    # Table numerical grounding
    context_numeric_values: list[float] = field(default_factory=list)
    answer_numeric_values: list[float] = field(default_factory=list)
    unsupported_numeric_values: list[float] = field(default_factory=list)
    numerical_grounding_passed: bool | None = None

    # Figure evidence
    figure_evidence_found: bool | None = None
    figure_representation: str | None = None

    # Text section verification
    relevant_section_found: bool | None = None
    top_result_section: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "query_id": self.query_id,
            "query": self.query,
            "modality": self.modality,
            "label": self.label,
            "expected_content_types": self.expected_content_types,
            "description": self.description,
            "expected_modality": self.expected_modality,
            "retrieved_modalities": self.retrieved_modalities,
            "top_result_modality": self.top_result_modality,
            "expected_modality_rank": self.expected_modality_rank,
            "expected_modality_found": self.expected_modality_found,
            "retrieved_sources_count": len(self.retrieved_sources),
            "answer": self.answer.model_dump(mode="json"),
            "grounding_checks": {
                "checks": self.grounding_checks.checks,
                "messages": self.grounding_checks.messages,
                "passed": self.grounding_checks.passed,
                "numerical_report": (
                    {
                        "context_numbers": self.grounding_checks.numerical_report.context_numbers,
                        "answer_numbers": self.grounding_checks.numerical_report.answer_numbers,
                        "unsupported_numbers": self.grounding_checks.numerical_report.unsupported_numbers,
                    }
                    if self.grounding_checks.numerical_report
                    else None
                ),
            },
            "run_id": self.run_id,
            "run_path": self.run_path,
            "saved": self.saved,
            "retrieval_rank_details": self.retrieval_rank_details,
            "cross_modal_note": self.cross_modal_note,
            "is_out_of_scope": self.is_out_of_scope,
            "insufficient_context": self.insufficient_context,
            "context_numeric_values": self.context_numeric_values,
            "answer_numeric_values": self.answer_numeric_values,
            "unsupported_numeric_values": self.unsupported_numeric_values,
            "numerical_grounding_passed": self.numerical_grounding_passed,
            "figure_evidence_found": self.figure_evidence_found,
            "figure_representation": self.figure_representation,
            "relevant_section_found": self.relevant_section_found,
            "top_result_section": self.top_result_section,
        }
