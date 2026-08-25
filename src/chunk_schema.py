"""Retrieval chunk schema.

A :class:`RetrievalChunk` is a self-contained, provenance-carrying retrieval
unit. Every chunk is plain text (its ``content``) so that a single embedding
function can later map text, table, figure and chart chunks into one shared
vector space:

    Original modality  ->  semantic textual representation  ->  one embedding

The chunk stores the origin of its content (source document id, page, source,
section, subsection, caption) plus modality-specific structured data in
``metadata`` (e.g. the raw table rows or the figure image path), so nothing is
lost during chunking.
"""

from __future__ import annotations

import enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class ChunkType(enum.Enum):
    """Supported retrieval chunk content types.

    Visual content is normalised to ``figure`` or ``chart`` regardless of its
    original document type (e.g. an ``architecture_diagram`` document becomes
    a ``figure`` chunk).
    """

    TEXT = "text"
    HEADING = "heading"
    TABLE = "table"
    FIGURE = "figure"
    CHART = "chart"


#: All supported chunk content-type values.
SUPPORTED_CHUNK_TYPES: frozenset[str] = frozenset(
    member.value for member in ChunkType
)


class RetrievalChunk(BaseModel):
    """A single retrieval-ready unit derived from a unified document."""

    id: str
    content: str
    content_type: ChunkType
    source_document_id: str
    page: int
    source: str
    section: str = Field(default="", description="Active section heading.")
    subsection: str = Field(default="", description="Active subsection, if any.")
    title: str = Field(default="", description="Short title, when known.")
    caption: str = Field(default="", description="Caption, for tables/figures.")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Modality-specific structured data."
    )
    chunk_index: int = Field(
        default=0, description="Zero-based index within the source document."
    )
    parent_id: str = Field(
        default="", description="Source document id this chunk was cut from."
    )
    token_count: int = Field(
        default=0, description="Approximate token count (chars / 4)."
    )
    char_count: int = Field(default=0, description="Exact character count.")

    model_config = {"json_encoders": {ChunkType: lambda member: member.value}}

    @field_validator("id", "source", "source_document_id")
    @classmethod
    def _non_empty_string(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value

    @field_validator("content")
    @classmethod
    def _meaningful_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value

    @field_validator("page")
    @classmethod
    def _positive_page(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be a positive integer (>= 1)")
        return value

    @field_validator("chunk_index", "token_count", "char_count")
    @classmethod
    def _non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("must be a non-negative integer")
        return value

    def issues(self) -> list[str]:
        """Return validation problems (empty when the chunk is well-formed)."""
        problems: list[str] = []
        if not self.id.strip():
            problems.append("chunk has no id")
        if not self.content.strip():
            problems.append("chunk has no content")
        if not self.source_document_id.strip():
            problems.append("chunk has no source_document_id")
        if not self.source.strip():
            problems.append("chunk has no source")
        if self.page < 1:
            problems.append("chunk has no valid page")
        if self.content_type is ChunkType.TABLE:
            structured = self.metadata.get("headers") or self.metadata.get("rows")
            if not structured:
                problems.append("table chunk lost its structured data")
        elif self.content_type in (ChunkType.FIGURE, ChunkType.CHART):
            if not self.metadata.get("image_path"):
                problems.append("figure/chart chunk lost its image path")
            if not self.metadata.get("description"):
                problems.append("figure/chart chunk lost its visual description")
        return problems


class ChunksCorpus(BaseModel):
    """The complete chunked corpus, as persisted to ``chunks.json``."""

    source: str
    chunk_count: int
    configuration: dict[str, int] = Field(
        default_factory=dict, description="Chunking settings used."
    )
    chunks: list[RetrievalChunk]

    @model_validator(mode="after")
    def _count_matches(self) -> "ChunksCorpus":
        if self.chunk_count != len(self.chunks):
            raise ValueError("chunk_count does not match the number of chunks")
        return self
