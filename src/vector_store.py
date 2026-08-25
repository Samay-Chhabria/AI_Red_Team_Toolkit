"""Persistent shared multimodal vector store (FAISS).

All embedded content — text, headings, tables, figure descriptions and chart
descriptions — lives in ONE FAISS index. There are no per-modality indexes:

    embedded_chunks.json
            │
            ▼
    ┌──────────────┐
    │    FAISS     │
    │ shared index │
    └──────┬───────┘
           │
     ┌─────┼─────┐
     ▼     ▼     ▼
   text tables figures

Similarity metric
-----------------
Gemini embeddings are consumed with cosine similarity. The store therefore
L2-normalizes every vector (on insert and on query) and uses
``faiss.IndexFlatIP``, for which inner product equals cosine similarity on
normalized vectors. This is documented in ``store_info.json``
(``similarity_metric: "cosine"``, ``index_type: "IndexFlatIP"``).

Metadata mapping
----------------
FAISS only knows numeric vector positions. The store keeps a parallel
``metadata.json`` mapping ``position -> complete chunk record`` (all original
chunk fields except the embedding itself), so a retrieved position can be
resolved back to the chunk id, content, section, caption and modality.

Persistence layout (``data/vector_store/``):

    index.faiss       binary FAISS index
    metadata.json     position -> chunk record
    store_info.json   source, model, dimension, metric, counts
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np

from src.embeddings import EmbeddedChunk

#: FAISS index used for cosine similarity on normalized vectors.
INDEX_TYPE = "IndexFlatIP"

#: Similarity metric (cosine == inner product for normalized vectors).
SIMILARITY_METRIC = "cosine"

#: Supported content types in display order.
CONTENT_TYPES = ("text", "heading", "table", "figure", "chart")


class VectorStoreError(RuntimeError):
    """Raised when the vector store is empty, corrupt or inconsistent."""


@dataclass
class SearchResult:
    """A ranked match returned by :meth:`MultimodalVectorStore.search`."""

    rank: int
    vector_id: int
    score: float
    chunk_id: str
    content_type: str
    page: int
    section: str
    content: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MultimodalVectorStore:
    """A single shared FAISS index plus its metadata mapping.

    The class owns the numeric index and the position->chunk metadata mapping.
    It does not call Gemini and does not embed queries; callers must provide
    already-created query vectors.
    """

    def __init__(self, dimension: int | None = None) -> None:
        self._index: Any | None = None
        self._dimension: int | None = dimension
        self._metadata: dict[int, dict[str, Any]] = {}
        self._source = ""
        self._embedding_model = ""

    # -- properties --------------------------------------------------------

    @property
    def dimension(self) -> int | None:
        return self._dimension

    @property
    def vector_count(self) -> int:
        return int(self._index.ntotal) if self._index is not None else 0

    @property
    def index_type(self) -> str:
        return INDEX_TYPE

    @property
    def similarity_metric(self) -> str:
        return SIMILARITY_METRIC

    @property
    def embedding_model(self) -> str:
        return self._embedding_model

    @property
    def source(self) -> str:
        return self._source

    @property
    def content_types(self) -> dict[str, int]:
        counts = Counter(record.get("content_type", "?") for record in self._metadata.values())
        # Keep a stable, explicit schema in store_info even when a modality is absent.
        return {content_type: int(counts.get(content_type, 0)) for content_type in CONTENT_TYPES}

    @property
    def metadata(self) -> dict[int, dict[str, Any]]:
        return self._metadata

    # -- building ----------------------------------------------------------

    @classmethod
    def build(
        cls,
        entries: Sequence[EmbeddedChunk],
        *,
        source: str = "",
        embedding_model: str = "",
    ) -> "MultimodalVectorStore":
        """Create a fresh shared index from a sequence of embedded chunks.

        The dimension is determined from the first valid embedding (never
        hardcoded) and every vector must share it. Vectors are L2-normalized so
        that inner product equals cosine similarity.

        Raises:
            VectorStoreError: if there are no entries, an entry has no valid
                embedding, or embeddings have inconsistent dimensions.
        """
        if not entries:
            raise VectorStoreError(
                "Cannot build an empty vector store: no embedded chunks to index."
            )

        dimension = cls._embedding_dimension(entries[0])
        store = cls(dimension=dimension)
        store._source = source
        store._embedding_model = embedding_model
        store._index = faiss.IndexFlatIP(dimension)

        for entry in entries:
            record = _chunk_record(entry)
            if len(entry.embedding) != dimension:
                raise VectorStoreError(
                    f"Chunk {entry.id!r} has embedding dimension "
                    f"{len(entry.embedding)}, expected {dimension}. "
                    "Vectors are never truncated or padded."
                )
            vector_id = store.add(list(entry.embedding), record)
            record["vector_id"] = vector_id

        return store

    def add(self, vector: Sequence[float], metadata: dict[str, Any]) -> int:
        """Insert one normalized vector; returns its FAISS position.

        Raises:
            VectorStoreError: if the store is not initialized or the vector's
                dimension does not match the index.
        """
        if self._index is None:
            raise VectorStoreError("Vector store is not initialized; build or load first.")
        values = np.asarray(list(vector), dtype=np.float32)
        if values.ndim != 1 or values.shape[0] != self._dimension:
            raise VectorStoreError(
                f"Vector has dimension {values.shape[0]}, expected {self._dimension}."
            )
        row = values.reshape(1, -1)
        faiss.normalize_L2(row)
        vector_id = int(self._index.ntotal)
        self._index.add(row)
        self._metadata[vector_id] = dict(metadata)
        return vector_id

    # -- persistence -------------------------------------------------------

    def save(self, directory: str | Path) -> None:
        """Persist the index, metadata mapping and store information.

        Raises:
            VectorStoreError: if the store is empty or uninitialized.
        """
        directory = Path(directory)
        if self._index is None or self._index.ntotal == 0:
            raise VectorStoreError("Cannot save an empty vector store.")
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(directory / "index.faiss"))

        metadata_mapping = {
            str(position): record
            for position, record in sorted(self._metadata.items())
        }
        with open(directory / "metadata.json", "w", encoding="utf-8") as fh:
            json.dump(metadata_mapping, fh, indent=2, ensure_ascii=False)
            fh.write("\n")

        store_info = {
            "source": self._source,
            "embedding_model": self._embedding_model,
            "embedding_dimension": self._dimension,
            "similarity_metric": self.similarity_metric,
            "index_type": self.index_type,
            "vector_count": self.vector_count,
            "content_types": self.content_types,
        }
        with open(directory / "store_info.json", "w", encoding="utf-8") as fh:
            json.dump(store_info, fh, indent=2, ensure_ascii=False)
            fh.write("\n")

    @classmethod
    def load(cls, directory: str | Path) -> "MultimodalVectorStore":
        """Load and validate a persisted vector store.

        Validates that all three files exist, the FAISS dimension matches the
        recorded dimension, and the metadata count matches the index vector
        count.

        Raises:
            VectorStoreError: if any file is missing/corrupt or the store is
                internally inconsistent. A corrupt store is never silently
                accepted.
        """
        directory = Path(directory)
        index_path = directory / "index.faiss"
        metadata_path = directory / "metadata.json"
        info_path = directory / "store_info.json"

        missing = [
            str(path.relative_to(directory))
            for path in (index_path, metadata_path, info_path)
            if not path.exists()
        ]
        if missing:
            raise VectorStoreError(
                f"Vector store in {directory} is missing file(s): {', '.join(missing)}."
            )

        try:
            with open(info_path, "r", encoding="utf-8") as fh:
                store_info = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            raise VectorStoreError(f"store_info.json is corrupt: {exc}") from exc

        try:
            index = faiss.read_index(str(index_path))
        except Exception as exc:  # noqa: BLE001 - surface FAISS load failures
            raise VectorStoreError(f"index.faiss could not be loaded: {exc}") from exc

        try:
            with open(metadata_path, "r", encoding="utf-8") as fh:
                raw_metadata = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            raise VectorStoreError(f"metadata.json is corrupt: {exc}") from exc

        store = cls(dimension=int(getattr(index, "d", 0) or store_info.get("embedding_dimension", 0)))
        store._index = index
        store._dimension = int(index.d)
        store._metadata = {int(key): value for key, value in raw_metadata.items()}
        store._source = store_info.get("source", "")
        store._embedding_model = store_info.get("embedding_model", "")

        store._validate_loaded(store_info)
        return store

    def _validate_loaded(self, store_info: dict[str, Any]) -> None:
        recorded_dimension = store_info.get("embedding_dimension")
        if recorded_dimension is not None and int(recorded_dimension) != self._dimension:
            raise VectorStoreError(
                f"Index dimension {self._dimension} does not match recorded "
                f"dimension {recorded_dimension} in store_info.json."
            )
        recorded_count = store_info.get("vector_count")
        if recorded_count is not None and int(recorded_count) != self.vector_count:
            raise VectorStoreError(
                f"Index vector count {self.vector_count} does not match recorded "
                f"count {recorded_count} in store_info.json."
            )
        if self.vector_count != len(self._metadata):
            raise VectorStoreError(
                f"Index has {self.vector_count} vectors but metadata has "
                f"{len(self._metadata)} entries; the store is inconsistent."
            )
        if not self._embedding_model:
            raise VectorStoreError(
                "store_info.json does not record the embedding model."
            )

    # -- search ------------------------------------------------------------

    def search(self, query_vector: Sequence[float], top_k: int = 5) -> list[SearchResult]:
        """Rank stored chunks against a caller-provided query vector.

        The query vector is L2-normalized before searching, so returned scores
        are cosine similarities in ``[0, 1]``. No embedding happens here.

        Raises:
            VectorStoreError: if the store is empty/uninitialized or the query
                dimension does not match the index.
        """
        if self._index is None:
            raise VectorStoreError("Vector store is not initialized; build or load first.")
        if self.vector_count == 0:
            raise VectorStoreError("Cannot search an empty vector store.")
        if top_k < 1:
            raise VectorStoreError(f"top_k must be >= 1, got {top_k}.")

        query = np.asarray(list(query_vector), dtype=np.float32)
        if query.ndim != 1 or query.shape[0] != self._dimension:
            raise VectorStoreError(
                f"Query vector has dimension {query.shape[0]}, expected {self._dimension}."
            )
        faiss.normalize_L2(query.reshape(1, -1))

        scores, indices = self._index.search(query.reshape(1, -1), top_k)
        results: list[SearchResult] = []
        for rank, (vector_id, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if int(vector_id) < 0:
                break
            vector_id = int(vector_id)
            record = self._metadata.get(vector_id, {})
            results.append(
                SearchResult(
                    rank=rank,
                    vector_id=vector_id,
                    score=float(score),
                    chunk_id=record.get("chunk_id", record.get("id", "")),
                    content_type=record.get("content_type", ""),
                    page=int(record.get("page", 0) or 0),
                    section=record.get("section", ""),
                    content=record.get("content", ""),
                    metadata=record.get("metadata", {}),
                )
            )
        return results

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _embedding_dimension(entry: EmbeddedChunk) -> int:
        values = entry.embedding
        if not isinstance(values, list) or not values:
            raise VectorStoreError(
                f"Chunk {entry.id!r} has no valid embedding to determine the dimension."
            )
        return len(values)


def _chunk_record(chunk: EmbeddedChunk) -> dict[str, Any]:
    """Full chunk record minus the embedding vector (kept in the FAISS index)."""
    record = chunk.model_dump(mode="json")
    record.pop("embedding", None)
    record["chunk_id"] = chunk.id
    return record
