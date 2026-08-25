"""Schemas for grounded answer generation.

The answer package preserves provenance from retrieved context and the
generation model used to produce the final response.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AnswerSource(BaseModel):
    """Provenance for one source cited in a grounded answer."""

    rank: int
    chunk_id: str
    content_type: str
    page: int
    section: str = Field(default="", description="Active section heading.")
    score: float

    model_config = ConfigDict(frozen=True)

    @field_validator("rank")
    @classmethod
    def _positive_rank(cls, value: int) -> int:
        if value < 1:
            raise ValueError("rank must be >= 1")
        return value


class GroundedAnswer(BaseModel):
    """A grounded answer produced strictly from retrieved evidence."""

    query: str
    answer: str
    sources: list[AnswerSource]
    model: str

    model_config = ConfigDict(frozen=True)

    @field_validator("query", "answer", "model")
    @classmethod
    def _strip_strings(cls, value: str) -> str:
        return value.strip() if value is not None else ""
