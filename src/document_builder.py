"""Normalize extracted content into unified multimodal documents.

This module converts the three source artifacts into one shared schema:

    data/extracted/metadata/extraction.json           -> text/heading/table/figure
    data/extracted/metadata/visual_descriptions.json  -> Gemini descriptions

The entry point is :func:`build_documents`. It never calls the Gemini API and
never computes embeddings; it only shapes data.

IDs are deterministic: table and figure ids are reused from the extraction
manifest (``table-1`` ... ``figure-5``), heading ids derive from the section
number or a slug of the title, and page text ids are ``text-page-XX-01``.
"""

from __future__ import annotations

import re
from typing import Any

from src.document_schema import (
    BuildResult,
    ContentType,
    MultimodalDocument,
)


class DocumentBuildError(RuntimeError):
    """Raised when a source manifest is structurally unusable."""


_HEADING_ID_PATTERN = re.compile(r"^[\d.]+$")


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "heading"


def _heading_text(heading: dict[str, Any]) -> str:
    return str(heading.get("text") or "").strip()


def _heading_id(heading: dict[str, Any]) -> str:
    number = str(heading.get("number") or "").strip()
    title = str(heading.get("title") or "").strip()
    if number and _HEADING_ID_PATTERN.match(number):
        return f"heading-{number}"
    return f"heading-{_slugify(title or number)}"


def _active_sections(
    headings: list[dict[str, Any]], page: int
) -> tuple[str, str]:
    """Return ``(section, subsection)`` active at the given page."""
    section = ""
    subsection = ""
    for heading in headings:
        if int(heading["page"]) > page:
            break
        label = _heading_text(heading) or str(heading.get("title") or "")
        if int(heading.get("level", 1)) <= 1:
            section = label
        else:
            subsection = label
    return section, subsection


def _figure_content_type(visual_type: str) -> ContentType:
    """Map a coarse visual type to a unified content type."""
    normalized = (visual_type or "").strip().lower().replace(" ", "_")
    if normalized in {"chart", "graph", "plot"}:
        return ContentType.CHART
    if normalized in {"architecture_diagram", "diagram"}:
        return ContentType.DIAGRAM
    return ContentType.FIGURE


def _text_documents(
    manifest: dict[str, Any], source: str, headings: list[dict[str, Any]]
) -> tuple[list[MultimodalDocument], list[str]]:
    documents: list[MultimodalDocument] = []
    issues: list[str] = []
    for page in manifest.get("pages", []):
        page_no = int(page["page"])
        text = str(page.get("text") or "").strip()
        if not text:
            issues.append(f"text-page-{page_no:02d}: page {page_no} has no text")
            continue
        section, subsection = _active_sections(headings, page_no)
        documents.append(
            MultimodalDocument(
                id=f"text-page-{page_no:02d}-01",
                content=text,
                content_type=ContentType.TEXT,
                page=page_no,
                source=source,
                section=section,
                subsection=subsection,
                metadata={"unit": "page"},
            )
        )
    return documents, issues


def _heading_documents(
    manifest: dict[str, Any], source: str
) -> list[MultimodalDocument]:
    documents: list[MultimodalDocument] = []
    headings = manifest.get("headings", [])
    for index, heading in enumerate(headings):
        text = _heading_text(heading)
        title = str(heading.get("title") or "")
        number = str(heading.get("number") or "")
        level = int(heading.get("level", 1))
        parent = ""
        if level > 1:
            for prior in headings[:index]:
                if int(prior.get("level", 1)) <= 1:
                    parent = _heading_text(prior) or str(prior.get("title") or "")
        section = parent if level > 1 else text
        subsection = "" if level <= 1 else text
        documents.append(
            MultimodalDocument(
                id=_heading_id(heading),
                content=text,
                content_type=ContentType.HEADING,
                page=int(heading["page"]),
                source=source,
                section=section,
                subsection=subsection,
                title=title,
                metadata={
                    "number": number,
                    "title": title,
                    "level": level,
                    "heading_text": text,
                },
            )
        )
    return documents


def _table_documents(
    manifest: dict[str, Any], source: str, headings: list[dict[str, Any]]
) -> tuple[list[MultimodalDocument], list[str]]:
    documents: list[MultimodalDocument] = []
    issues: list[str] = []
    for table in manifest.get("tables", []):
        table_id = str(table["id"])
        caption = str(table.get("caption") or "")
        number = str(table.get("number") or "")
        section, subsection = _active_sections(headings, int(table["page"]))
        content = str(table.get("text") or "").strip()
        if not content:
            content = _fallback_table_text(table)
        if not content:
            issues.append(f"{table_id}: table has no textual representation")
            continue
        documents.append(
            MultimodalDocument(
                id=table_id,
                content=content,
                content_type=ContentType.TABLE,
                page=int(table["page"]),
                source=source,
                section=section,
                subsection=subsection,
                title=number,
                caption=caption,
                metadata={
                    "headers": table.get("headers", []),
                    "rows": table.get("rows", []),
                    "number": number,
                    "bbox": table.get("bbox", []),
                },
            )
        )
    return documents, issues


def _fallback_table_text(table: dict[str, Any]) -> str:
    lines: list[str] = []
    caption = str(table.get("caption") or "").strip()
    if caption:
        lines.append(caption)
    for header_row in table.get("headers", []):
        lines.append(" | ".join(str(cell) for cell in header_row))
    for row in table.get("rows", []):
        cells = row.get("cells", []) if isinstance(row, dict) else row
        lines.append(" | ".join(str(cell) for cell in cells))
    return "\n".join(lines)


def _figure_documents(
    manifest: dict[str, Any],
    source: str,
    headings: list[dict[str, Any]],
    visual_descriptions: dict[str, Any] | None,
) -> tuple[list[MultimodalDocument], list[str]]:
    documents: list[MultimodalDocument] = []
    issues: list[str] = []

    descriptions: dict[str, dict[str, Any]] = {}
    if visual_descriptions:
        descriptions = {
            str(desc["figure_id"]): desc
            for desc in visual_descriptions.get("descriptions", [])
        }

    for figure in manifest.get("figures", []):
        figure_id = str(figure["id"])
        caption = str(figure.get("caption") or "")
        number = str(figure.get("number") or "")
        section, subsection = _active_sections(headings, int(figure["page"]))

        desc = descriptions.get(figure_id)
        if desc is None:
            issues.append(
                f"{figure_id}: no Gemini visual description found; "
                "document built from caption only"
            )
            description = ""
        else:
            description = str(desc.get("description") or "").strip()
            if not description:
                issues.append(
                    f"{figure_id}: visual description is empty; "
                    "document built from caption only"
                )

        visual_type = (desc or {}).get("visual_type") or figure.get("visual_type", "")
        content_type = _figure_content_type(str(visual_type))

        if caption and description:
            content = f"{caption}\n\nVisual description:\n{description}"
        elif caption:
            content = caption
        else:
            content = description

        if not content.strip():
            issues.append(f"{figure_id}: figure has no usable content")
            continue

        documents.append(
            MultimodalDocument(
                id=figure_id,
                content=content,
                content_type=content_type,
                page=int(figure["page"]),
                source=source,
                section=section,
                subsection=subsection,
                title=number,
                caption=caption,
                metadata={
                    "image_path": str(figure.get("image_path") or ""),
                    "visual_type": str(visual_type),
                    "figure_number": number,
                    "bbox": figure.get("bbox", []),
                    "description": description,
                    "key_concepts": (desc or {}).get("key_concepts", []),
                    "relationships": (desc or {}).get("relationships", []),
                },
            )
        )
    return documents, issues


def build_documents(
    extraction_manifest: dict[str, Any],
    visual_descriptions: dict[str, Any] | None = None,
    *,
    source_name: str | None = None,
) -> BuildResult:
    """Convert the extraction manifest (+ visual descriptions) into documents.

    Args:
        extraction_manifest: The parsed ``extraction.json`` content.
        visual_descriptions: The parsed ``visual_descriptions.json`` content,
            or ``None`` if the stage has not run yet.
        source_name: Optional source file name override. Defaults to the value
            stored in the manifest.

    Returns:
        A :class:`BuildResult` with the ordered documents and any validation
        issues reported (never silently discarded).

    Raises:
        DocumentBuildError: if the manifest is missing required structure.
    """
    if not isinstance(extraction_manifest, dict):
        raise DocumentBuildError("extraction manifest must be a dict")
    source = source_name or str(extraction_manifest.get("source_name") or "")
    if not source:
        raise DocumentBuildError("extraction manifest has no source_name")

    headings = extraction_manifest.get("headings", [])
    documents: list[MultimodalDocument] = []
    issues: list[str] = []

    text_docs, text_issues = _text_documents(extraction_manifest, source, headings)
    documents.extend(text_docs)
    issues.extend(text_issues)

    documents.extend(_heading_documents(extraction_manifest, source))

    table_docs, table_issues = _table_documents(extraction_manifest, source, headings)
    documents.extend(table_docs)
    issues.extend(table_issues)

    figure_docs, figure_issues = _figure_documents(
        extraction_manifest, source, headings, visual_descriptions
    )
    documents.extend(figure_docs)
    issues.extend(figure_issues)

    for index, document in enumerate(documents):
        for problem in document.issues():
            issues.append(f"{document.id} (doc #{index + 1}): {problem}")

    return BuildResult(documents=documents, issues=issues)
