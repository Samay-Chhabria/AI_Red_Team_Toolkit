"""Pure helpers for multimodal retrieval evaluation.

This module contains no Gemini or FAISS calls. It is shared by the evaluation
script and the unit tests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from pydantic import BaseModel, Field, field_validator

from src.retrieval_schema import RetrievalResult


class EvaluationQuery(BaseModel):
    """A single evaluation query and its expected evidence signals."""

    id: str
    query: str
    expected_modalities: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)

    @field_validator("id", "query")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value


@dataclass(frozen=True)
class RetrievalEvaluationMetrics:
    """Aggregate evaluation metrics across queries."""

    queries_evaluated: int
    modality_hit_at_1: float
    modality_hit_at_3: float
    modality_hit_at_5: float
    keyword_hit_at_1: float
    keyword_hit_at_3: float
    keyword_hit_at_5: float


def load_queries(path: str | Path) -> list[EvaluationQuery]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return [EvaluationQuery.model_validate(item) for item in raw]


def modality_hit_at_k(results: Sequence[RetrievalResult], expected_modalities: Sequence[str], k: int) -> bool:
    if k < 1:
        return False
    window = results[:k]
    expected = {item.strip().lower() for item in expected_modalities if item.strip()}
    if not expected:
        return False
    return any(result.content_type.lower() in expected for result in window)


def keyword_hit_at_k(results: Sequence[RetrievalResult], expected_keywords: Sequence[str], k: int) -> bool:
    if k < 1:
        return False
    window = results[:k]
    keywords = [item.strip().lower() for item in expected_keywords if item.strip()]
    if not keywords:
        return False
    haystack = " \n".join(result.content.lower() for result in window)
    return any(keyword in haystack for keyword in keywords)


@dataclass(frozen=True)
class QueryEvaluation:
    """Per-query evaluation outcome with ranked retrieval evidence."""

    query_id: str
    query: str
    expected_modalities: list[str]
    expected_keywords: list[str]
    retrieved_results: list[RetrievalResult]
    selected_context: dict[str, Any]
    hit_at_1: bool
    hit_at_3: bool
    hit_at_5: bool
    keyword_hit_at_1: bool
    keyword_hit_at_3: bool
    keyword_hit_at_5: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query": self.query,
            "expected_modalities": self.expected_modalities,
            "expected_keywords": self.expected_keywords,
            "retrieved_results": [result.model_dump(mode="json") for result in self.retrieved_results],
            "selected_context": self.selected_context,
            "metrics": {
                "hit_at_1": self.hit_at_1,
                "hit_at_3": self.hit_at_3,
                "hit_at_5": self.hit_at_5,
                "keyword_hit_at_1": self.keyword_hit_at_1,
                "keyword_hit_at_3": self.keyword_hit_at_3,
                "keyword_hit_at_5": self.keyword_hit_at_5,
            },
        }


def summarize(evaluations: Sequence[QueryEvaluation]) -> RetrievalEvaluationMetrics:
    total = len(evaluations)
    if total == 0:
        return RetrievalEvaluationMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def rate(values: Iterable[bool]) -> float:
        values = list(values)
        return sum(1 for value in values if value) / total

    return RetrievalEvaluationMetrics(
        queries_evaluated=total,
        modality_hit_at_1=rate(item.hit_at_1 for item in evaluations),
        modality_hit_at_3=rate(item.hit_at_3 for item in evaluations),
        modality_hit_at_5=rate(item.hit_at_5 for item in evaluations),
        keyword_hit_at_1=rate(item.keyword_hit_at_1 for item in evaluations),
        keyword_hit_at_3=rate(item.keyword_hit_at_3 for item in evaluations),
        keyword_hit_at_5=rate(item.keyword_hit_at_5 for item in evaluations),
    )


def save_results(path: str | Path, evaluations: Sequence[QueryEvaluation], metrics: RetrievalEvaluationMetrics) -> None:
    payload = {
        "queries_evaluated": metrics.queries_evaluated,
        "metrics": {
            "modality_hit_at_1": metrics.modality_hit_at_1,
            "modality_hit_at_3": metrics.modality_hit_at_3,
            "modality_hit_at_5": metrics.modality_hit_at_5,
            "keyword_hit_at_1": metrics.keyword_hit_at_1,
            "keyword_hit_at_3": metrics.keyword_hit_at_3,
            "keyword_hit_at_5": metrics.keyword_hit_at_5,
        },
        "queries": [evaluation.to_json() for evaluation in evaluations],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
