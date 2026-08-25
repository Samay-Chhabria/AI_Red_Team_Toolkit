"""Retrieval result and logging schemas.

This module defines structured models for:

* :class:`RetrievalResult` — a single ranked match returned by the retriever.
* :class:`RetrievalLogRecord` — one query + its results, for JSONL logging.
* :class:`RetrievalLog` — append-only log writer (context-manager friendly).

No Gemini API calls and no FAISS operations happen here; this is pure data
validation and serialization.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, ConfigDict


class RetrievalResult(BaseModel):
    """A single ranked retrieval result.

    The score is the raw FAISS similarity (inner product on L2-normalized
    vectors, i.e. cosine similarity in [0, 1]). It is NOT converted to a
    percentage or probability.
    """

    rank: int
    score: float
    chunk_id: str
    source_document_id: str = Field(default="", description="Original source document id.")
    content: str
    content_type: str
    page: int
    source: str
    section: str = Field(default="", description="Active section heading.")
    subsection: str = Field(default="", description="Active subsection, if any.")
    caption: str = Field(default="", description="Caption, for tables/figures.")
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

    @field_validator("score")
    @classmethod
    def _score_range(cls, value: float) -> float:
        # FAISS IndexFlatIP on normalized vectors gives cosine similarity.
        # Cosine can legitimately be negative, so we validate against the full
        # similarity range while allowing tiny floating-point overshoot.
        if value < -1.001 or value > 1.001:
            raise ValueError(
                f"score {value} out of expected cosine range [-1, 1]"
            )
        return value

    @field_validator("chunk_id", "source")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value


@dataclass
class RetrievalLogRecord:
    """One logged retrieval event (query + results).

    Serialized to JSONL for later analysis.
    """

    timestamp: str
    query: str
    top_k: int
    content_type_filter: str | None
    min_score: float | None
    results: list[RetrievalResult]

    def to_jsonl(self) -> str:
        payload = {
            "timestamp": self.timestamp,
            "query": self.query,
            "top_k": self.top_k,
            "content_type_filter": self.content_type_filter,
            "min_score": self.min_score,
            "results": [r.model_dump(mode="json") for r in self.results],
        }
        return json.dumps(payload, ensure_ascii=False)


class RetrievalLog:
    """Append-only JSONL log for retrieval events.

    Usage:
        with RetrievalLog(Path("data/runs/retrieval/20240101.jsonl")) as log:
            log.append(record)
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._fh: Any = None

    def __enter__(self) -> "RetrievalLog":
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self._path.open("a", encoding="utf-8")
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None

    def append(self, record: RetrievalLogRecord) -> None:
        if self._fh is None:
            raise RuntimeError("RetrievalLog used outside context manager")
        self._fh.write(record.to_jsonl() + "\n")

    @staticmethod
    def daily_path(base_dir: Path) -> Path:
        """Return a daily log path: ``base_dir/retrieval_YYYYMMDD.jsonl``."""
        return base_dir / f"retrieval_{datetime.now(timezone.utc).strftime('%Y%m%d')}.jsonl"