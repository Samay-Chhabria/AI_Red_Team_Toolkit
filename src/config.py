"""Centralized configuration for the multimodal RAG project.

All environment-variable access happens here and nowhere else. Other modules
import :func:`get_config` and read typed attributes from the returned
:class:`Config`.

Configuration fails with a clear :class:`ConfigError` if a required variable
is missing. No API request is made from this module.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


class Config:
    """Typed, read-only accessor for project settings."""

    def __init__(self) -> None:
        # Required
        self.gemini_api_key: str = self._require("GEMINI_API_KEY")

        # Answer-generation model (grounded Gemini responses). Override with
        # GEMINI_GENERATION_MODEL; falls back to GEMINI_TEXT_MODEL for
        # backward compatibility with the connectivity test.
        generation_override = self._getenv("GEMINI_GENERATION_MODEL")
        text_override = self._getenv("GEMINI_TEXT_MODEL", default="gemini-3.6-flash")
        self.generation_model: str = (
            generation_override or text_override or "gemini-3.6-flash"
        )
        # Alias kept for existing callers (connectivity test, vision fallback).
        self.text_generation_model: str = self.generation_model

        # Reserved for future pipeline steps (not implemented yet).
        # Override via GEMINI_EMBEDDING_MODEL / GEMINI_VISION_MODEL.
        self.embedding_model: str = (
            self._getenv("GEMINI_EMBEDDING_MODEL", default="gemini-embedding-001")
            or "gemini-embedding-001"
        )
        self.vision_model: str | None = self._getenv("GEMINI_VISION_MODEL")

        # Embedding service settings. ``embedding_task_type`` is the Gemini
        # task type used for document-side embeddings; user queries will later
        # use the matching query task type (RETRIEVAL_QUERY). Override via
        # GEMINI_EMBEDDING_TASK_TYPE / EMBEDDING_BATCH_SIZE /
        # EMBEDDING_MAX_RETRIES / EMBEDDING_RETRY_BACKOFF.
        self.embedding_task_type: str = (
            self._getenv("GEMINI_EMBEDDING_TASK_TYPE", default="RETRIEVAL_DOCUMENT")
            or "RETRIEVAL_DOCUMENT"
        )
        self.embedding_batch_size: int = self._getint("EMBEDDING_BATCH_SIZE", default=32)
        self.embedding_max_retries: int = self._getint(
            "EMBEDDING_MAX_RETRIES", default=3
        )
        self.embedding_retry_backoff: float = self._getfloat(
            "EMBEDDING_RETRY_BACKOFF", default=1.0
        )

        # Retrieval settings (used by src.retriever). ``retrieval_top_k`` is the
        # default number of results returned when the caller does not pass an
        # explicit ``top_k``; ``retrieval_min_score`` is an optional floor on the
        # similarity score (None = no filtering). Both can be overridden per call.
        # ``retrieval_max_top_k`` bounds accidental over-fetching.
        # Override via RETRIEVAL_TOP_K / RETRIEVAL_MIN_SCORE /
        # RETRIEVAL_MAX_TOP_K.
        self.retrieval_top_k: int = self._getint("RETRIEVAL_TOP_K", default=5)
        self.retrieval_min_score: float | None = self._getfloat_optional(
            "RETRIEVAL_MIN_SCORE"
        )
        self.retrieval_max_top_k: int = self._getint("RETRIEVAL_MAX_TOP_K", default=100)

        # Context assembly settings (used by src.context_builder). The builder
        # keeps a small, budgeted set of the highest-ranking evidence chunks for
        # the later answer-generation step.
        # Override via MAX_CONTEXT_CHUNKS / MAX_CONTEXT_CHARACTERS /
        # MAX_CONTEXT_MIN_SCORE.
        self.max_context_chunks: int = self._getint("MAX_CONTEXT_CHUNKS", default=5)
        self.max_context_characters: int = self._getint(
            "MAX_CONTEXT_CHARACTERS", default=12000
        )
        self.max_context_min_score: float | None = self._getfloat_optional(
            "MAX_CONTEXT_MIN_SCORE"
        )

        # Grounded answer generation settings (used by src.generator).
        # Override via GEMINI_TEMPERATURE / GEMINI_MAX_OUTPUT_TOKENS.
        self.gemini_temperature: float = self._getfloat_allow_zero(
            "GEMINI_TEMPERATURE", default=0.2
        )
        self.gemini_max_output_tokens: int = self._getint(
            "GEMINI_MAX_OUTPUT_TOKENS", default=2048
        )

        # Chunking settings (used by src.chunker). Both are expressed in
        # approximate tokens; the chunker converts them to characters at
        # ~4 chars/token because no tokenizer is installed yet.
        # Override via CHUNK_SIZE / CHUNK_OVERLAP.
        self.chunk_size: int = self._getint("CHUNK_SIZE", default=700)
        self.chunk_overlap: int = self._getint("CHUNK_OVERLAP", default=80)
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigError(
                "CHUNK_OVERLAP must be smaller than CHUNK_SIZE "
                f"(got {self.chunk_overlap} >= {self.chunk_size})."
            )

    @staticmethod
    def _require(name: str) -> str:
        value = os.getenv(name)
        if not value or not value.strip():
            raise ConfigError(
                f"Required environment variable '{name}' is not set. "
                f"Copy {PROJECT_ROOT / '.env.example'} to {PROJECT_ROOT / '.env'} "
                "and provide a value."
            )
        return value

    @staticmethod
    def _getenv(name: str, default: str | None = None) -> str | None:
        value = os.getenv(name)
        if value is None or not value.strip():
            return default
        return value.strip()

    @staticmethod
    def _getint(name: str, default: int) -> int:
        value = os.getenv(name)
        if value is None or not value.strip():
            return default
        try:
            parsed = int(value.strip())
        except ValueError:
            raise ConfigError(
                f"Environment variable '{name}' must be an integer, got {value!r}."
            ) from None
        if parsed < 1:
            raise ConfigError(
                f"Environment variable '{name}' must be a positive integer, got {parsed}."
            )
        return parsed

    @staticmethod
    def _getfloat(name: str, default: float) -> float:
        value = os.getenv(name)
        if value is None or not value.strip():
            return default
        try:
            parsed = float(value.strip())
        except ValueError:
            raise ConfigError(
                f"Environment variable '{name}' must be a number, got {value!r}."
            ) from None
        if parsed <= 0:
            raise ConfigError(
                f"Environment variable '{name}' must be a positive number, got {parsed}."
            )
        return parsed

    @staticmethod
    def _getfloat_allow_zero(name: str, default: float) -> float:
        """Parse a float that may be zero (e.g. temperature)."""
        value = os.getenv(name)
        if value is None or not value.strip():
            return default
        try:
            parsed = float(value.strip())
        except ValueError:
            raise ConfigError(
                f"Environment variable '{name}' must be a number, got {value!r}."
            ) from None
        if parsed < 0:
            raise ConfigError(
                f"Environment variable '{name}' must be non-negative, got {parsed}."
            )
        return parsed

    @staticmethod
    def _getfloat_optional(name: str) -> float | None:
        """Parse an optional float; ``None`` when unset or empty.

        Unlike :meth:`_getfloat`, the value ``0`` is allowed (a similarity floor
        of exactly ``0.0`` is a legitimate explicit choice, distinct from no
        floor). Negative floors are rejected as they would silently keep every
        result.
        """
        value = os.getenv(name)
        if value is None or not value.strip():
            return None
        try:
            parsed = float(value.strip())
        except ValueError:
            raise ConfigError(
                f"Environment variable '{name}' must be a number, got {value!r}."
            ) from None
        if parsed < 0:
            raise ConfigError(
                f"Environment variable '{name}' must be non-negative, got {parsed}."
            )
        return parsed


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Return the single, lazily-created application config."""
    return Config()
