"""Gemini embedding generation for the multimodal corpus.

This module turns every retrieval chunk — text, heading, table, figure or
chart — into a single shared vector space using ONE Gemini embedding model and
ONE embedding pipeline:

    Text chunk  ──┐
    Heading chunk ─┤
    Table chunk  ──┼──► EmbeddingService.embed_documents() ──► vectors
    Figure text  ──┤
    Chart text   ──┘

Modality-specific differences live only in how a chunk is rendered as text
(the chunker already produces a plain-text ``content`` for every modality), so
the embedding step itself is identical for all of them.

The module also defines the :class:`EmbeddedChunk` / :class:`EmbeddedCorpus`
schemas used to persist ``data/extracted/metadata/embedded_chunks.json`` and the
small helpers the resumable generation script relies on (reusing embeddings for
chunk ids that were already embedded with the same model).

No API key is read here; the client comes from :mod:`src.gemini_client`, which
reads the key from :class:`src.config.Config` only.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Sequence

from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field, field_validator, model_validator

from src.chunk_schema import ChunkType
from src.config import Config, get_config
from src.gemini_client import get_client

logger = logging.getLogger(__name__)

#: Task type used when embedding document chunks (semantic retrieval).
DOCUMENT_TASK_TYPE = "RETRIEVAL_DOCUMENT"

#: Task type to use for user queries in the (future) retrieval stage.
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"

#: HTTP statuses that indicate a transient failure worth retrying.
_TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})

#: Status names that indicate rate limiting / quota exhaustion.
_TRANSIENT_STATUS_NAMES = frozenset({"RESOURCE_EXHAUSTED", "RATE_LIMIT_EXCEEDED"})

_UNSET = object()


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails or returns invalid vectors."""


@dataclass
class EmbeddingResult:
    """Outcome of embedding a batch of texts.

    ``embeddings`` is aligned with the input texts: a vector for every text that
    was embedded successfully and ``None`` for every text that failed, so no
    successful embedding is ever lost to a partial failure.
    """

    embeddings: list[list[float] | None]
    failed: list[tuple[int, str]]


class EmbeddingService:
    """The single embedding pipeline used for every modality.

    One service instance wraps one Gemini client and one embedding model. All
    content types call :meth:`embed_documents`; there is no per-modality
    embedding path.

    Args:
        config: Configuration override (mainly for tests). When ``None`` the
            application config is used, unless every relevant setting is passed
            explicitly.
        client: Gemini client override (mainly for tests). When ``None`` the
            shared client from :func:`src.gemini_client.get_client` is reused —
            this module never creates a second client.
        model: Embedding model name override. Defaults to
            ``config.embedding_model``.
        task_type: Gemini embedding task type. Defaults to
            ``config.embedding_task_type``. Pass ``None`` to disable.
        batch_size: Maximum number of texts per API request.
        max_retries: How many times to retry a transient failure before giving up.
        retry_backoff: Base delay (seconds) for exponential backoff.
    """

    def __init__(
        self,
        *,
        config: Config | None = None,
        client: Any | None = None,
        model: str | None = None,
        task_type: str | None = _UNSET,
        batch_size: int | None = None,
        max_retries: int | None = None,
        retry_backoff: float | None = None,
    ) -> None:
        cfg = config if config is not None else get_config()
        self._config = cfg

        if client is not None:
            self._client = client
        else:
            self._client = get_client(cfg)

        self._model = model if model is not None else cfg.embedding_model
        if not self._model:
            raise EmbeddingError("No Gemini embedding model is configured.")

        if task_type is _UNSET:
            task_type = cfg.embedding_task_type
        self._task_type = str(task_type) if task_type else None

        self._batch_size = (
            batch_size if batch_size is not None else cfg.embedding_batch_size
        )
        if self._batch_size < 1:
            raise EmbeddingError(f"batch_size must be >= 1, got {self._batch_size}.")

        self._max_retries = (
            max_retries if max_retries is not None else cfg.embedding_max_retries
        )
        self._retry_backoff = (
            retry_backoff if retry_backoff is not None else cfg.embedding_retry_backoff
        )

        self._embed_config = (
            types.EmbedContentConfig(taskType=self._task_type)
            if self._task_type
            else None
        )

    @property
    def model(self) -> str:
        """The embedding model name (same model for every modality)."""
        return self._model

    @property
    def task_type(self) -> str | None:
        """The configured Gemini task type, if any."""
        return self._task_type

    @property
    def batch_size(self) -> int:
        """Maximum number of texts sent per API request."""
        return self._batch_size

    def embed_text(self, text: str) -> list[float]:
        """Embed a single string and return its vector.

        Raises:
            EmbeddingError: if ``text`` is empty or the request fails.
        """
        result = self.embed_documents([text])
        vector = result.embeddings[0]
        if vector is None:
            raise EmbeddingError(result.failed[0][1])
        return vector

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingResult:
        """Embed a batch of strings through the single shared pipeline.

        Texts are split into batches of :attr:`batch_size`; each batch goes to
        the same Gemini model and task type. If a whole batch fails
        permanently, it is retried one text at a time so a single bad input
        cannot discard the rest of the batch. Successful vectors are always
        returned; failures are reported in :attr:`EmbeddingResult.failed`.

        Raises:
            EmbeddingError: if any input text is empty/whitespace-only, or the
                API returns vectors with inconsistent dimensions.
        """
        cleaned = [str(text) for text in texts]
        for index, text in enumerate(cleaned):
            if not text.strip():
                raise EmbeddingError(
                    f"Cannot embed empty or whitespace-only text at index {index}."
                )

        vectors: list[list[float] | None] = [None] * len(cleaned)
        failed: list[tuple[int, str]] = []

        for start in range(0, len(cleaned), self._batch_size):
            batch = cleaned[start : start + self._batch_size]
            indices = list(range(start, start + len(batch)))
            try:
                embedded = self._embed_batch(batch)
            except EmbeddingError as exc:
                if len(batch) == 1:
                    failed.append((indices[0], str(exc)))
                    logger.warning(
                        "Failed to embed text at index %s: %s", indices[0], exc
                    )
                    continue
                for index in indices:
                    try:
                        (vector,) = self._embed_batch([cleaned[index]])
                        vectors[index] = vector
                    except EmbeddingError as item_exc:
                        failed.append((index, str(item_exc)))
                        logger.warning(
                            "Failed to embed text at index %s: %s", index, item_exc
                        )
            else:
                for index, vector in zip(indices, embedded):
                    vectors[index] = vector

        self._validate_dimensions(vectors)
        return EmbeddingResult(embeddings=vectors, failed=failed)

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        """Embed ``batch`` with retries and exponential backoff."""
        attempts = 0
        while True:
            try:
                return self._request(batch)
            except _TransientEmbeddingError as exc:
                attempts += 1
                if attempts > self._max_retries:
                    raise EmbeddingError(
                        f"Embedding request failed after {attempts} attempt(s): {exc}"
                    ) from exc
                delay = self._retry_backoff * (2 ** (attempts - 1))
                logger.warning(
                    "Transient embedding failure (attempt %d/%d), retrying in %.1fs: %s",
                    attempts,
                    self._max_retries,
                    delay,
                    exc,
                )
                time.sleep(delay)

    def _request(self, batch: list[str]) -> list[list[float]]:
        """Issue one API request for ``batch`` and validate the response."""
        try:
            response = self._client.models.embed_content(
                model=self._model,
                contents=list(batch),
                config=self._embed_config,
            )
        except APIError as exc:
            if self._is_transient(exc):
                raise _TransientEmbeddingError(_format_api_error(exc)) from exc
            raise EmbeddingError(_format_api_error(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - network / transport failures
            raise _TransientEmbeddingError(
                f"Gemini embedding request failed ({type(exc).__name__}): {exc}"
            ) from exc
        return self._parse_response(response, expected=len(batch))

    @staticmethod
    def _is_transient(exc: APIError) -> bool:
        code = getattr(exc, "code", None)
        status = getattr(exc, "status", None) or ""
        return code in _TRANSIENT_STATUSES or status in _TRANSIENT_STATUS_NAMES

    @staticmethod
    def _parse_response(response: Any, expected: int) -> list[list[float]]:
        embeddings = getattr(response, "embeddings", None)
        if not embeddings:
            raise EmbeddingError("Gemini returned no embeddings for the request.")
        if len(embeddings) != expected:
            raise EmbeddingError(
                f"Gemini returned {len(embeddings)} embeddings for {expected} input(s); "
                "refusing to misalign chunks."
            )
        vectors: list[list[float]] = []
        for item in embeddings:
            values = getattr(item, "values", None)
            if not isinstance(values, list) or not values:
                raise EmbeddingError(
                    "Gemini returned an empty or malformed embedding vector."
                )
            if not all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in values
            ):
                raise EmbeddingError("Gemini returned a non-numeric embedding vector.")
            vectors.append([float(value) for value in values])
        return vectors

    @staticmethod
    def _validate_dimensions(vectors: Sequence[list[float] | None]) -> None:
        seen = {len(vector) for vector in vectors if vector is not None}
        if len(seen) > 1:
            raise EmbeddingError(
                "Inconsistent embedding dimensions across a batch: "
                f"{sorted(seen)}. Vectors are never truncated or padded."
            )


class _TransientEmbeddingError(Exception):
    """Internal: an error that is safe to retry."""


def _format_api_error(exc: APIError) -> str:
    code = getattr(exc, "code", None)
    status = getattr(exc, "status", None)
    message = getattr(exc, "message", None) or str(exc)
    if code is not None:
        return (
            f"Gemini API error (HTTP {code}{f' {status}' if status else ''}): "
            f"{message}"
        )
    return f"Gemini API error: {message}"


# ---------------------------------------------------------------------------
# Persisted corpus schema
# ---------------------------------------------------------------------------


class EmbeddedChunk(BaseModel):
    """A retrieval chunk with its embedding vector, retaining all provenance.

    Mirrors :class:`src.chunk_schema.RetrievalChunk` and adds ``embedding``.
    """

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
    token_count: int = Field(default=0, description="Approximate token count.")
    char_count: int = Field(default=0, description="Exact character count.")
    embedding: list[float] = Field(description="The embedding vector.")

    model_config = {"json_encoders": {ChunkType: lambda member: member.value}}

    @field_validator("embedding")
    @classmethod
    def _meaningful_embedding(cls, value: list[float]) -> list[float]:
        if not isinstance(value, list) or not value:
            raise ValueError("embedding must be a non-empty vector")
        if not all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in value
        ):
            raise ValueError("embedding must contain only numeric values")
        return value

    @property
    def valid(self) -> bool:
        """True when the embedding is a non-empty numeric vector."""
        return bool(self.embedding)


class EmbeddedCorpus(BaseModel):
    """The complete embedded corpus, as persisted to ``embedded_chunks.json``."""

    source: str
    embedding_model: str
    embedding_dimension: int
    chunk_count: int
    chunks: list[EmbeddedChunk]

    @model_validator(mode="after")
    def _consistent(self) -> "EmbeddedCorpus":
        if self.chunk_count != len(self.chunks):
            raise ValueError(
                "chunk_count does not match the number of embedded chunks"
            )
        if self.embedding_dimension < 1:
            raise ValueError("embedding_dimension must be a positive integer")
        for chunk in self.chunks:
            if len(chunk.embedding) != self.embedding_dimension:
                raise ValueError(
                    f"chunk {chunk.id!r} has dimension {len(chunk.embedding)}, "
                    f"expected {self.embedding_dimension}"
                )
        return self


# ---------------------------------------------------------------------------
# Resumable generation helpers
# ---------------------------------------------------------------------------


def load_embedded_corpus(path: Any) -> EmbeddedCorpus | None:
    """Load an existing embedded corpus, returning ``None`` when absent/invalid.

    A previously saved corpus that cannot be parsed is ignored (with a warning)
    so generation can start fresh instead of crashing.
    """
    import json

    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return EmbeddedCorpus.model_validate(raw)
    except Exception as exc:  # noqa: BLE001 - surface invalid checkpoints clearly
        logger.warning("Ignoring unreadable existing corpus %s: %s", path, exc)
        return None


def reusable_embeddings(
    existing: EmbeddedCorpus | None, model: str
) -> dict[str, list[float]]:
    """Return embeddings from ``existing`` that can be safely reused.

    An embedding is only reusable when it was produced by the same model
    (``existing.embedding_model == model``). If the model changed, nothing is
    reused: reusing stale vectors from a different model would silently mix
    vector spaces.
    """
    if existing is None:
        return {}
    if existing.embedding_model != model:
        return {}
    return {chunk.id: list(chunk.embedding) for chunk in existing.chunks}
