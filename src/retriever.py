"""Semantic retrieval over the shared multimodal vector store.

The retriever embeds a natural-language query with Gemini, searches the shared
FAISS index, resolves numeric vector ids back to chunk provenance, and returns
ranked multimodal results for the next generation stage.

Retrieval remains query-driven and modality-agnostic: the same shared embedding
space is used for text, headings, tables, figures and charts.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.config import Config, get_config
from src.embeddings import EmbeddingError, EmbeddingService, QUERY_TASK_TYPE
from src.retrieval_schema import RetrievalLog, RetrievalLogRecord, RetrievalResult
from src.vector_store import CONTENT_TYPES, MultimodalVectorStore, VectorStoreError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"
RETRIEVAL_LOG_DIR = PROJECT_ROOT / "data" / "runs" / "retrieval"


class RetrieverError(RuntimeError):
  """Raised when query embedding, validation, search, or logging fails."""


class MultimodalRetriever:
  """High-level natural-language retrieval over the shared FAISS store."""

  def __init__(
    self,
    vector_store: MultimodalVectorStore | None = None,
    *,
    vector_store_dir: str | Path | None = None,
    config: Config | None = None,
    embedding_service: EmbeddingService | None = None,
    log_dir: str | Path | None = None,
  ) -> None:
    self._config = config if config is not None else get_config()

    if vector_store is None:
      store_dir = Path(vector_store_dir) if vector_store_dir is not None else VECTOR_STORE_DIR
      self._vector_store = MultimodalVectorStore.load(store_dir)
      self._vector_store_dir = store_dir
    else:
      self._vector_store = vector_store
      self._vector_store_dir = Path(vector_store_dir) if vector_store_dir is not None else None

    if not self._vector_store.embedding_model:
      raise RetrieverError("Loaded vector store does not record an embedding model.")
    if self._vector_store.embedding_model != self._config.embedding_model:
      raise RetrieverError(
        "Embedding model mismatch between the configured query embedding "
        f"model ({self._config.embedding_model!r}) and the vector store "
        f"({self._vector_store.embedding_model!r})."
      )

    self._embedding_service = (
      embedding_service
      if embedding_service is not None
      else EmbeddingService(config=self._config, task_type=QUERY_TASK_TYPE)
    )
    self._log_dir = Path(log_dir) if log_dir is not None else RETRIEVAL_LOG_DIR

  @property
  def vector_store(self) -> MultimodalVectorStore:
    return self._vector_store

  @property
  def vector_store_dir(self) -> Path | None:
    return self._vector_store_dir

  @property
  def config(self) -> Config:
    return self._config

  def embed_query(self, query: str) -> list[float]:
    """Embed a natural-language query with Gemini using the query task type."""
    normalized = self._normalize_query(query)
    try:
      return self._embedding_service.embed_text(normalized)
    except EmbeddingError as exc:
      raise RetrieverError(f"Failed to embed query: {exc}") from exc

  def retrieve(
    self,
    query: str,
    top_k: int | None = None,
    *,
    content_type: str | None = None,
    min_score: float | None = None,
  ) -> list[RetrievalResult]:
    """Return ranked multimodal retrieval results for ``query``.

    The raw FAISS similarity is preserved as ``score``. Because the vector
    store uses normalized vectors plus ``IndexFlatIP``, the score is a
    cosine-similarity value rather than a probability.
    """
    normalized_query = self._normalize_query(query)
    resolved_top_k = self._resolve_top_k(top_k)
    resolved_min_score = self._config.retrieval_min_score if min_score is None else min_score
    resolved_content_type = self._resolve_content_type(content_type)

    query_vector = self.embed_query(normalized_query)
    try:
      search_results = self._vector_store.search(
        query_vector,
        top_k=self._vector_store.vector_count,
      )
    except VectorStoreError as exc:
      raise RetrieverError(f"Vector search failed: {exc}") from exc

    results = self._resolve_results(
      search_results,
      content_type=resolved_content_type,
      min_score=resolved_min_score,
    )[:resolved_top_k]

    self._log_query(
      query=normalized_query,
      top_k=resolved_top_k,
      content_type=resolved_content_type,
      min_score=resolved_min_score,
      results=results,
    )
    return results

  def format_context(self, results: Sequence[RetrievalResult]) -> str:
    """Render retrieval results as grounded context for the generator."""
    sections: list[str] = []
    for index, result in enumerate(results, start=1):
      lines = [
        f"[Source {index}]",
        f"CONTENT TYPE: {result.content_type.upper()}",
        f"Rank: {result.rank}",
        f"Score: {result.score:.6f}",
        f"Chunk ID: {result.chunk_id}",
        f"Page: {result.page}",
        f"Source: {result.source}",
        f"Section: {result.section or '(none)'}",
      ]
      if result.subsection:
        lines.append(f"Subsection: {result.subsection}")
      if result.caption:
        lines.append(f"Caption: {result.caption}")
      lines.extend([
        "Content:",
        result.content,
      ])
      sections.append("\n".join(lines))
    return "\n\n".join(sections)

  def _resolve_results(
    self,
    search_results: Sequence[Any],
    *,
    content_type: str | None,
    min_score: float | None,
  ) -> list[RetrievalResult]:
    deduped: list[RetrievalResult] = []
    seen_chunk_ids: set[str] = set()

    for candidate in search_results:
      vector_id = int(getattr(candidate, "vector_id", -1))
      if vector_id < 0:
        continue
      record = self._vector_store.metadata.get(vector_id)
      if record is None:
        continue
      resolved = self._build_result(candidate.rank, candidate.score, record)
      if content_type is not None and resolved.content_type != content_type:
        continue
      if min_score is not None and resolved.score < min_score:
        continue
      if resolved.chunk_id in seen_chunk_ids:
        continue
      seen_chunk_ids.add(resolved.chunk_id)
      deduped.append(resolved)

    return [result.model_copy(update={"rank": rank}) for rank, result in enumerate(deduped, start=1)]

  def _build_result(self, rank: int, score: float, record: dict[str, Any]) -> RetrievalResult:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
      metadata = {}
    return RetrievalResult(
      rank=rank,
      score=float(score),
      chunk_id=str(record.get("chunk_id") or record.get("id") or ""),
          source_document_id=str(record.get("source_document_id", "") or ""),
      content=str(record.get("content", "")),
      content_type=str(record.get("content_type", "")),
      page=int(record.get("page", 0) or 0),
      source=str(record.get("source", "")),
      section=str(record.get("section", "") or ""),
      subsection=str(record.get("subsection", "") or ""),
      caption=str(record.get("caption", "") or ""),
      metadata=dict(metadata),
    )

  def _log_query(
    self,
    *,
    query: str,
    top_k: int,
    content_type: str | None,
    min_score: float | None,
    results: Sequence[RetrievalResult],
  ) -> None:
    log_path = RetrievalLog.daily_path(self._log_dir)
    record = RetrievalLogRecord(
      timestamp=datetime.now(timezone.utc).isoformat(),
      query=query,
      top_k=top_k,
      content_type_filter=content_type,
      min_score=min_score,
      results=list(results),
    )
    try:
      with RetrievalLog(log_path) as log:
        log.append(record)
    except OSError as exc:
      raise RetrieverError(f"Failed to write retrieval log: {exc}") from exc

  def _resolve_top_k(self, top_k: int | None) -> int:
    resolved = self._config.retrieval_top_k if top_k is None else top_k
    if resolved < 1:
      raise RetrieverError(f"top_k must be >= 1, got {resolved}.")
    if resolved > self._config.retrieval_max_top_k:
      raise RetrieverError(
        f"top_k must be <= {self._config.retrieval_max_top_k}, got {resolved}."
      )
    return resolved

  @staticmethod
  def _normalize_query(query: str) -> str:
    normalized = str(query).strip()
    if not normalized:
      raise RetrieverError("Query must be a non-empty, non-whitespace string.")
    return normalized

  @staticmethod
  def _resolve_content_type(content_type: str | None) -> str | None:
    if content_type is None:
      return None
    normalized = content_type.strip().lower()
    if not normalized:
      return None
    if normalized not in CONTENT_TYPES:
      raise RetrieverError(
        f"content_type must be one of {', '.join(CONTENT_TYPES)}, got {content_type!r}."
      )
    return normalized

