"""Schemas for grounded context assembly.

This module turns ranked retrieval results into a structured package that can
be handed directly to the next Gemini generation stage.

No Gemini API calls and no FAISS operations happen here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ContextSource(BaseModel):
    """One selected retrieval source inside a grounded context package."""

    rank: int
    score: float
    chunk_id: str
    source_document_id: str = Field(default="", description="Original source document id.")
    content_type: str
    page: int
    source: str
    section: str = Field(default="", description="Active section heading.")
    subsection: str = Field(default="", description="Active subsection, if any.")
    caption: str = Field(default="", description="Caption, for tables/figures.")
    content: str
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Modality-specific structured data."
    )

    model_config = ConfigDict(frozen=True)

    @field_validator("rank")
    @classmethod
    def _positive_rank(cls, value: int) -> int:
        if value < 1:
            raise ValueError("rank must be >= 1")
        return value

    @field_validator("chunk_id", "source", "source_document_id")
    @classmethod
    def _non_empty_string(cls, value: str) -> str:
        if value is None:
            return ""
        return value


class GroundedContext(BaseModel):
    """A budgeted, LLM-ready context package derived only from retrieved data."""

    query: str
    sources: list[ContextSource]
    formatted_context: str
    source_count: int

    model_config = ConfigDict(frozen=True)

    @field_validator("source_count")
    @classmethod
    def _non_negative_count(cls, value: int) -> int:
        if value < 0:
            raise ValueError("source_count must be >= 0")
        return value
