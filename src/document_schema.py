"""Unified multimodal document schema.

Every extracted element — body text, heading, table, figure or chart — is
normalized into a single :class:`MultimodalDocument` object. This common shape
is what lets the next stage embed every modality through one shared pipeline:

    Text    ->  MultimodalDocument(content=..., metadata={...})
    Table   ->  MultimodalDocument(content=..., metadata={...})
    Figure  ->  MultimodalDocument(content=..., metadata={...})

The only differences between modalities are the ``content_type`` and the
modality-specific keys inside ``metadata``.
"""

from __future__ import annotations

import enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ContentType(enum.Enum):
    """Supported unified content types."""

    TEXT = "text"
    HEADING = "heading"
    TABLE = "table"
    FIGURE = "figure"
    CHART = "chart"
    DIAGRAM = "diagram"


#: All supported content-type values, for fast membership checks.
SUPPORTED_CONTENT_TYPES: frozenset[str] = frozenset(
    member.value for member in ContentType
)


class MultimodalDocument(BaseModel):
    """A single, modality-agnostic unit of extracted content.

    Validation invariants (enforced on construction):
      - ``id`` is non-empty
      - ``content`` is non-empty
      - ``content_type`` is one of :data:`SUPPORTED_CONTENT_TYPES`
      - ``page`` is a positive integer
      - ``source`` is non-empty

    Modality-specific rules (e.g. a table must keep structured data, a figure
    must reference its image) are enforced by the document builder, which
    reports rather than silently discards any violation.
    """

    id: str
    content: str
    content_type: ContentType
    page: int
    source: str
    section: str = Field(default="", description="Active top-level section.")
    subsection: str = Field(default="", description="Active subsection, if any.")
    title: str = Field(default="", description="Short human title, when known.")
    caption: str = Field(default="", description="Caption text, for tables/figures.")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Modality-specific structured data."
    )

    model_config = ConfigDict(
        json_encoders={ContentType: lambda member: member.value}
    )

    @field_validator("id", "source")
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

    def issues(self) -> list[str]:
        """Return modality-specific validation problems (empty when valid)."""
        problems: list[str] = []
        if self.content_type is ContentType.TABLE:
            structured = self.metadata.get("headers") or self.metadata.get("rows")
            if not structured and not self.content.strip():
                problems.append("table document has no structured data or text")
        elif self.content_type in (ContentType.FIGURE, ContentType.CHART):
            if not self.metadata.get("image_path"):
                problems.append("figure/chart document has no image_path")
            if not self.metadata.get("description"):
                problems.append("figure/chart document has no visual description")
        elif self.content_type is ContentType.HEADING:
            if not self.metadata.get("heading_text") and not self.title:
                problems.append("heading document carries no heading text")
        return problems


class UnifiedCorpus(BaseModel):
    """The complete normalized corpus, as persisted to JSON."""

    source: str
    document_count: int
    documents: list[MultimodalDocument]

    @model_validator(mode="after")
    def _count_matches(self) -> "UnifiedCorpus":
        if self.document_count != len(self.documents):
            raise ValueError("document_count does not match the number of documents")
        return self


class BuildResult(BaseModel):
    """Outcome of :func:`src.document_builder.build_documents`."""

    documents: list[MultimodalDocument]
    issues: list[str] = Field(
        default_factory=list,
        description="Reports for documents that failed modality-specific rules.",
    )
