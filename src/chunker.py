"""Structure-aware multimodal chunking.

Turns the unified document corpus (``data/extracted/metadata/unified_documents.json``)
into retrieval-ready chunks. Entry point:

    chunks = create_chunks(documents, config)

No Gemini API calls are made here and no embeddings are computed; this stage
only shapes already-extracted text into retrieval units.

Chunking strategy by modality
-----------------------------
- **Text** is split along section boundaries first (headings detected inline in
  the page text, plus the section carried over from the previous page), then
  each section segment is split at sentence boundaries into chunks of at most
  ``chunk_size`` tokens with ``chunk_overlap`` tokens of overlap. The current
  section is prefixed to each chunk's content (``Section: <heading>``).
- **Tables** remain intact: one chunk per table, with the caption, header row
  and all rows in searchable text form, and the raw structured rows preserved
  in ``metadata``.
- **Figures / charts / diagrams** remain intact: one chunk per visual, built
  from the caption and the Gemini visual description, with the image path and
  key visual metadata preserved in ``metadata``.
- **Headings** become standalone chunks only at the top level (level 1). Deeper
  headings are valuable *context* for their text rather than useful standalone
  vectors, so they are folded into text-chunk metadata instead of polluting the
  future vector store with many tiny low-information entries.

Token approximation
-------------------
No tokenizer is installed, so lengths are computed in characters using the
documented approximation of ``CHARS_PER_TOKEN = 4`` (English prose averages
roughly 4 characters per token, including whitespace). The configuration values
``chunk_size`` / ``chunk_overlap`` remain in token units and are converted to
characters internally.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from src.chunk_schema import ChunkType, RetrievalChunk
from src.document_schema import ContentType, MultimodalDocument

#: Approximate characters per token used until a real tokenizer is available.
CHARS_PER_TOKEN = 4.0

#: Matches a bare section number such as "3" or "3.2.1" on its own line.
_SECTION_NUMBER_RE = re.compile(r"^\d+(\.\d+)*$")


@dataclass
class ChunkConfig:
    """Chunking knobs.

    Both values are in approximate *tokens*. Defaults target 500-800-token
    chunks with 50-100-token overlap, matching the semantic-retrieval sweet
    spot. The scripts read ``CHUNK_SIZE`` / ``CHUNK_OVERLAP`` from
    ``src.config``; tests construct this directly.
    """

    chunk_size: int = 700
    chunk_overlap: int = 80

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def create_chunks(
    documents: Iterable[MultimodalDocument],
    config: ChunkConfig | None = None,
) -> list[RetrievalChunk]:
    """Convert unified documents into retrieval chunks.

    Args:
        documents: The unified ``MultimodalDocument`` objects produced by the
            document builder.
        config: Chunking settings; defaults to :class:`ChunkConfig`.

    Returns:
        The ordered list of retrieval chunks. Documents that cannot produce a
        chunk (empty or malformed content) are skipped safely; nothing is
        raised for them.
    """
    cfg = config or ChunkConfig()
    heading_info = _heading_info(documents)
    carry_over = _heading_before_page(documents)

    chunks: list[RetrievalChunk] = []
    for doc in documents:
        try:
            chunks.extend(_chunk_document(doc, cfg, heading_info, carry_over))
        except (KeyError, TypeError, AttributeError, ValueError):
            # Malformed documents are skipped; they cannot produce a chunk.
            continue
    return chunks


# ---------------------------------------------------------------------------
# Per-modality chunking
# ---------------------------------------------------------------------------


def _chunk_document(
    doc: MultimodalDocument,
    cfg: ChunkConfig,
    heading_info: dict[str, tuple[str, int]],
    carry_over: dict[int, str],
) -> list[RetrievalChunk]:
    content = _content(doc)
    if not content.strip():
        return []

    content_type = _content_type(doc)
    if content_type is None:
        return []
    if content_type == ContentType.TEXT:
        return _chunk_text(doc, content, cfg, heading_info, carry_over)
    if content_type == ContentType.HEADING:
        return _chunk_heading(doc, content)
    if content_type == ContentType.TABLE:
        return [
            _single_chunk(
                doc, content, ChunkType.TABLE, metadata=_metadata(doc)
            )
        ]
    if content_type in (ContentType.FIGURE, ContentType.DIAGRAM):
        return [
            _single_chunk(
                doc, content, ChunkType.FIGURE, metadata=_metadata(doc)
            )
        ]
    if content_type == ContentType.CHART:
        return [
            _single_chunk(
                doc, content, ChunkType.CHART, metadata=_metadata(doc)
            )
        ]
    return []


def _chunk_heading(doc: MultimodalDocument, content: str) -> list[RetrievalChunk]:
    """Top-level headings become navigational chunks; deeper ones do not."""
    if int(_metadata(doc).get("level", 1) or 1) > 1:
        return []
    return [
        _single_chunk(doc, content, ChunkType.HEADING, metadata=_metadata(doc))
    ]


def _chunk_text(
    doc: MultimodalDocument,
    content: str,
    cfg: ChunkConfig,
    heading_info: dict[str, tuple[str, int]],
    carry_over: dict[int, str],
) -> list[RetrievalChunk]:
    max_chars = int(cfg.chunk_size * CHARS_PER_TOKEN)
    overlap_chars = int(cfg.chunk_overlap * CHARS_PER_TOKEN)
    lead = _lead_context(doc, carry_over, heading_info)

    chunks: list[RetrievalChunk] = []
    index = 0
    for heading_text, segment_text in _split_by_headings(content, heading_info):
        if not heading_text:
            section, subsection, label = lead
        else:
            section, subsection = _segment_context(heading_text, heading_info)
            label = subsection or section
        for piece in _split_segment(segment_text, max_chars, overlap_chars):
            rendered = _with_section(label, piece)
            chunks.append(
                RetrievalChunk(
                    id=f"{doc.id}-{index}",
                    content=rendered,
                    content_type=ChunkType.TEXT,
                    source_document_id=doc.id,
                    page=_page(doc),
                    source=_source(doc),
                    section=section,
                    subsection=subsection,
                    title=_title(doc),
                    metadata={"unit": "page"},
                    chunk_index=index,
                    parent_id=doc.id,
                    token_count=_approximate_tokens(rendered),
                    char_count=len(rendered),
                )
            )
            index += 1
    return chunks


def _single_chunk(
    doc: MultimodalDocument,
    content: str,
    chunk_type: ChunkType,
    metadata: dict[str, Any],
) -> RetrievalChunk:
    return RetrievalChunk(
        id=f"{doc.id}-0",
        content=content,
        content_type=chunk_type,
        source_document_id=doc.id,
        page=_page(doc),
        source=_source(doc),
        section=_section(doc),
        subsection=_subsection(doc),
        title=_title(doc),
        caption=_caption(doc),
        metadata=metadata,
        chunk_index=0,
        parent_id=doc.id,
        token_count=_approximate_tokens(content),
        char_count=len(content),
    )


# ---------------------------------------------------------------------------
# Heading detection
# ---------------------------------------------------------------------------


def _heading_info(
    documents: Iterable[MultimodalDocument],
) -> dict[str, tuple[str, int]]:
    """Map a heading's full text to ``(parent_section, level)``."""
    info: dict[str, tuple[str, int]] = {}
    for doc in documents:
        if _content_type(doc) is not ContentType.HEADING:
            continue
        full = _content(doc).strip()
        if not full:
            continue
        level = int(_metadata(doc).get("level", 1) or 1)
        parent = _section(doc) or full
        info[full] = (parent, level)
    return info


def _heading_before_page(
    documents: Iterable[MultimodalDocument],
) -> dict[int, str]:
    """Map each text page to the last heading on a strictly earlier page.

    A page that continues a section started on the previous page (no in-page
    heading marker at the top) is attributed to that carried-over heading
    instead of the document's page-level section metadata, which only reflects
    the last heading *on* the page.
    """
    entries: list[tuple[int, str]] = []
    text_pages: set[int] = set()
    for doc in documents:
        ctype = _content_type(doc)
        full = _content(doc).strip()
        if ctype is ContentType.HEADING and full:
            entries.append((_page(doc), full))
        elif ctype is ContentType.TEXT:
            text_pages.add(_page(doc))

    entries.sort()
    carry: dict[int, str] = {}
    idx = 0
    previous: str | None = None
    for page in sorted(text_pages):
        while idx < len(entries) and entries[idx][0] < page:
            previous = entries[idx][1]
            idx += 1
        if previous:
            carry[page] = previous
    return carry


def _lead_context(
    doc: MultimodalDocument,
    carry_over: dict[int, str],
    heading_info: dict[str, tuple[str, int]],
) -> tuple[str, str, str]:
    """Context for text that precedes the first in-page heading."""
    previous = carry_over.get(_page(doc))
    if previous:
        parent, level = heading_info[previous]
        if level <= 1:
            return previous, "", previous
        return parent, previous, previous
    section = _section(doc)
    subsection = _subsection(doc)
    return section, subsection, subsection or section


def _segment_context(
    heading_text: str, heading_info: dict[str, tuple[str, int]]
) -> tuple[str, str]:
    parent, level = heading_info.get(heading_text, ("", 1))
    if level <= 1:
        return heading_text, ""
    return parent or heading_text, heading_text


def _split_by_headings(
    content: str, heading_info: dict[str, tuple[str, int]]
) -> list[tuple[str, str]]:
    """Split page text into ``(heading_text, segment_text)`` segments.

    Heading markers are detected as either a full heading line (e.g.
    ``3.2.2 Multi-Head Attention``) or a bare section number followed by its
    title on the next line (``3.2.1`` + ``Scaled Dot-Product Attention``). The
    marker lines themselves are consumed as context, not kept in the segment.
    """
    titles = {
        _strip_number(full)
        for full in heading_info
        if _strip_number(full)
    }
    lines = content.split("\n")
    markers: list[tuple[int, int, str]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line in heading_info:
            markers.append((i, i + 1, line))
            i += 1
            continue
        if _SECTION_NUMBER_RE.match(line):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines):
                candidate = f"{line} {lines[j].strip()}"
                if candidate in heading_info:
                    markers.append((i, j + 1, candidate))
                    i = j + 1
                    continue
        i += 1

    segments: list[tuple[str, str]] = []
    cursor = 0
    active_heading = ""
    for start, end, full in markers:
        segment_text = "\n".join(lines[cursor:start]).strip()
        if segment_text:
            segments.append((active_heading, segment_text))
        active_heading = full
        cursor = end
    tail = "\n".join(lines[cursor:]).strip()
    if tail:
        segments.append((active_heading, tail))
    return segments


def _strip_number(full: str) -> str:
    return re.sub(r"^\d+(\.\d+)*\s+", "", full)


# ---------------------------------------------------------------------------
# Text splitting
# ---------------------------------------------------------------------------


def _split_segment(
    text: str, max_chars: int, overlap_chars: int
) -> list[str]:
    """Split a section segment into sentence-bounded pieces with overlap."""
    units = [u for u in _sentence_units(text) if u.strip()]
    if not units:
        return []
    pieces: list[str] = []
    start = 0
    n = len(units)
    while start < n:
        end, total = start, 0
        while end < n:
            unit = units[end]
            if end > start and total + len(unit) > max_chars:
                break
            total += len(unit)
            end += 1
        if end == start:
            pieces.extend(_split_long_unit(units[start], max_chars, overlap_chars))
            start += 1
            continue
        pieces.append("".join(units[start:end]))
        if end >= n:
            break
        next_start = end
        overlap = 0
        while next_start > start and overlap < overlap_chars:
            next_start -= 1
            overlap += len(units[next_start])
        if next_start <= start:
            # Overlap would swallow the whole chunk; keep making progress.
            next_start = start + 1
        start = next_start
    return pieces


def _sentence_units(text: str) -> list[str]:
    """Return sentence units that concatenate back to ``text`` exactly.

    ``re.split`` with a capturing group keeps the matched whitespace, so each
    unit ends with the whitespace that followed its terminator. Text with no
    sentence terminator (equations, decimal numbers like ``3.2.1``) is kept as
    a single unit and handled by the hard-split path.
    """
    parts = re.split(r"((?<=[.!?])\s+)", text)
    units: list[str] = []
    index = 0
    while index < len(parts):
        part = parts[index]
        if index + 1 < len(parts):
            units.append(part + parts[index + 1])
            index += 2
        else:
            units.append(part)
            index += 1
    return [unit for unit in units if unit.strip()]


def _split_long_unit(unit: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Hard-split a single sentence that exceeds the chunk budget."""
    pieces: list[str] = []
    start = 0
    while start < len(unit):
        end = min(start + max_chars, len(unit))
        pieces.append(unit[start:end])
        if end >= len(unit):
            break
        start = max(start + 1, end - overlap_chars)
    return pieces


def _with_section(label: str, piece: str) -> str:
    if label:
        return f"Section: {label}\n\n{piece}"
    return piece


# ---------------------------------------------------------------------------
# Small helpers (accept either MultimodalDocument or a plain dict)
# ---------------------------------------------------------------------------


def _content(doc: MultimodalDocument) -> str:
    value = (
        doc.content if isinstance(doc, MultimodalDocument) else doc.get("content", "")
    )
    return str(value)


def _content_type(doc: MultimodalDocument) -> ContentType | None:
    value = (
        doc.content_type
        if isinstance(doc, MultimodalDocument)
        else doc.get("content_type")
    )
    if isinstance(value, str):
        try:
            return ContentType(value)
        except ValueError:
            return None
    if isinstance(value, ContentType):
        return value
    return None


def _metadata(doc: MultimodalDocument) -> dict[str, Any]:
    return dict(
        doc.metadata
        if isinstance(doc, MultimodalDocument)
        else doc.get("metadata", {})
    )


def _page(doc: MultimodalDocument) -> int:
    return int(doc.page if isinstance(doc, MultimodalDocument) else doc.get("page"))


def _source(doc: MultimodalDocument) -> str:
    return str(
        doc.source if isinstance(doc, MultimodalDocument) else doc.get("source", "")
    )


def _section(doc: MultimodalDocument) -> str:
    return str(
        doc.section if isinstance(doc, MultimodalDocument) else doc.get("section", "")
    )


def _subsection(doc: MultimodalDocument) -> str:
    return str(
        doc.subsection
        if isinstance(doc, MultimodalDocument)
        else doc.get("subsection", "")
    )


def _title(doc: MultimodalDocument) -> str:
    return str(
        doc.title if isinstance(doc, MultimodalDocument) else doc.get("title", "")
    )


def _caption(doc: MultimodalDocument) -> str:
    return str(
        doc.caption if isinstance(doc, MultimodalDocument) else doc.get("caption", "")
    )


def _approximate_tokens(text: str) -> int:
    return max(1, round(len(text) / CHARS_PER_TOKEN))
