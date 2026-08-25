"""Schemas for end-to-end RAG pipeline results.

The pipeline result preserves the full inspectable path from query through
retrieval, context assembly, generation, and grounding diagnostics.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.answer_schema import GroundedAnswer
from src.context_schema import GroundedContext
from src.grounding_checks import GroundednessCheckResult
from src.retrieval_schema import RetrievalResult


class RAGResult(BaseModel):
    """Complete, inspectable output from one pipeline execution."""

    run_id: str
    timestamp: datetime
    query: str
    retrieval_results: list[RetrievalResult]
    retrieval_top_k: int = Field(
        description="Number of results requested from retriever"
    )
    grounded_context: GroundedContext
    answer: GroundedAnswer
    grounding_checks: GroundednessCheckResult
    model: str
    retrieval_model: str
    saved_path: str | None = Field(
        default=None, description="Filesystem path of the persisted run artifact."
    )

    model_config = ConfigDict(frozen=True)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp.isoformat(),
            "query": self.query,
            "retrieval_results": [r.model_dump(mode="json") for r in self.retrieval_results],
            "retrieval_top_k": self.retrieval_top_k,
            "grounded_context": self.grounded_context.model_dump(mode="json"),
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
            "model": self.model,
            "retrieval_model": self.retrieval_model,
            "saved_path": self.saved_path,
        }
