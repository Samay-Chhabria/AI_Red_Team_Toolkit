"""Context assembly for retrieved multimodal evidence.

The builder selects a small, high-quality set of retrieved sources, preserves
provenance and modality labels, and renders a grounded context string for the
next Gemini generation step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.config import Config, get_config
from src.context_schema import ContextSource, GroundedContext
from src.retrieval_schema import RetrievalResult


@dataclass(frozen=True)
class _RenderedSource:
    source: ContextSource
    text: str


class ContextBuilder:
    """Build a budgeted grounded context package from retrieval results."""

    def __init__(self, query: str = "", *, config: Config | None = None) -> None:
        self._query = query.strip()
        self._config = config if config is not None else get_config()

    @property
    def query(self) -> str:
        return self._query

    def build(
        self,
        results: Sequence[RetrievalResult],
        *,
        min_score: float | None = None,
        query: str | None = None,
    ) -> GroundedContext:
        """Select and format retrieved sources within the configured budget."""
        effective_query = self._normalize_query(query if query is not None else self._query)
        selected = self._select_sources(results, min_score=min_score)
        formatted = self._format_sources(selected)
        return GroundedContext(
            query=effective_query,
            sources=[item.source for item in selected],
            formatted_context=formatted,
            source_count=len(selected),
        )

    def _select_sources(
        self,
        results: Sequence[RetrievalResult],
        *,
        min_score: float | None,
    ) -> list[_RenderedSource]:
        selected: list[_RenderedSource] = []
        seen_chunk_ids: set[str] = set()
        char_budget = self._config.max_context_characters
        chunk_budget = self._config.max_context_chunks
        score_floor = self._config.max_context_min_score if min_score is None else min_score
        current_length = 0

        for result in results:
            if score_floor is not None and result.score < score_floor:
                continue
            if result.chunk_id in seen_chunk_ids:
                continue
            if len(selected) >= chunk_budget:
                break

            rendered = self._render_source(result)
            if selected:
                projected_length = current_length + 2 + len(rendered.text)
                if projected_length > char_budget:
                    break
            else:
                projected_length = len(rendered.text)
                if projected_length > char_budget:
                    rendered = self._truncate_rendered_source(rendered, char_budget)
                    projected_length = len(rendered.text)
                    if projected_length > char_budget:
                        break

            seen_chunk_ids.add(result.chunk_id)
            selected.append(rendered)
            current_length = projected_length if not selected[:-1] else current_length + 2 + len(rendered.text)

        return selected

    def _render_source(self, result: RetrievalResult) -> _RenderedSource:
        source = ContextSource(
            rank=result.rank,
            score=result.score,
            chunk_id=result.chunk_id,
            source_document_id=getattr(result, "source_document_id", "") or "",
            content_type=result.content_type,
            page=result.page,
            source=result.source,
            section=result.section,
            subsection=result.subsection,
            caption=result.caption,
            content=result.content,
            metadata=dict(result.metadata),
        )
        return _RenderedSource(source=source, text=self._format_source(source))

    def _format_sources(self, sources: Sequence[_RenderedSource]) -> str:
        return "\n\n".join(item.text for item in sources)

    def _format_source(self, source: ContextSource) -> str:
        content_type = source.content_type.upper()
        lines = [
            f"[Source {source.rank}]",
            f"Content Type: {content_type}",
            f"Page: {source.page}",
            f"Source Document: {source.source_document_id or '(unknown)'}",
            f"Section: {source.section or '(none)'}",
        ]
        if source.subsection:
            lines.append(f"Subsection: {source.subsection}")
        if source.caption:
            lines.append(f"Caption: {source.caption}")
        lines.append("")
        if source.content_type in {"figure", "chart"}:
            lines.append("Visual Description:")
        else:
            lines.append("Content:")
        lines.append(source.content)
        return "\n".join(lines)

    def _truncate_rendered_source(self, rendered: _RenderedSource, max_chars: int) -> _RenderedSource:
        source = rendered.source
        base_lines = [
            f"[Source {source.rank}]",
            f"Content Type: {source.content_type.upper()}",
            f"Page: {source.page}",
            f"Source Document: {source.source_document_id or '(unknown)'}",
            f"Section: {source.section or '(none)'}",
        ]
        if source.subsection:
            base_lines.append(f"Subsection: {source.subsection}")
        if source.caption:
            base_lines.append(f"Caption: {source.caption}")
        base_lines.append("")
        header = "\n".join(base_lines)
        label = "Visual Description:" if source.content_type in {"figure", "chart"} else "Content:"
        suffix = "\n[Truncated]"
        available = max_chars - len(header) - len(label) - len(suffix) - 2
        if available < 0:
            available = 0
        content = source.content[:available]
        if len(content) < len(source.content):
            content = content.rstrip() + suffix
        text = "\n".join([header, label, content])
        return _RenderedSource(source=source, text=text)

    @staticmethod
    def _normalize_query(query: str) -> str:
        return query.strip()
