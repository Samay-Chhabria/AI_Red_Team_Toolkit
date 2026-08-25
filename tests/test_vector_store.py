"""Unit tests for the shared multimodal FAISS vector store.

These tests use small synthetic vectors and never call Gemini.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.chunk_schema import ChunkType
from src.embeddings import EmbeddedChunk
from src.vector_store import MultimodalVectorStore, VectorStoreError


def _chunk(
    chunk_id: str,
    content_type: ChunkType,
    vector: list[float],
    *,
    page: int = 1,
    section: str = "1 Introduction",
    content: str = "content",
) -> EmbeddedChunk:
    return EmbeddedChunk(
        id=chunk_id,
        content=content,
        content_type=content_type,
        source_document_id=f"{chunk_id}-doc",
        page=page,
        source="1706.03762v7.pdf",
        section=section,
        metadata={"unit": "test"},
        embedding=vector,
    )


class VectorStoreTests(unittest.TestCase):
    def test_build_creates_index(self) -> None:
        chunks = [
            _chunk("text-1", ChunkType.TEXT, [1.0, 0.0, 0.0]),
            _chunk("text-2", ChunkType.TEXT, [0.0, 1.0, 0.0]),
        ]

        store = MultimodalVectorStore.build(
            chunks,
            source="1706.03762v7.pdf",
            embedding_model="gemini-embedding-001",
        )

        self.assertEqual(store.dimension, 3)
        self.assertEqual(store.vector_count, 2)
        self.assertEqual(store.index_type, "IndexFlatIP")
        self.assertEqual(store.similarity_metric, "cosine")

    def test_shared_index_accepts_multiple_modalities(self) -> None:
        chunks = [
            _chunk("text-1", ChunkType.TEXT, [1.0, 0.0, 0.0], content="text"),
            _chunk("heading-1", ChunkType.HEADING, [0.0, 1.0, 0.0], content="heading"),
            _chunk("table-1", ChunkType.TABLE, [0.0, 0.0, 1.0], content="table"),
            _chunk("figure-1", ChunkType.FIGURE, [1.0, 1.0, 0.0], content="figure"),
            _chunk("chart-1", ChunkType.CHART, [1.0, 0.0, 1.0], content="chart"),
        ]

        store = MultimodalVectorStore.build(
            chunks,
            source="1706.03762v7.pdf",
            embedding_model="gemini-embedding-001",
        )

        self.assertEqual(store.vector_count, 5)
        self.assertEqual(store.content_types["text"], 1)
        self.assertEqual(store.content_types["heading"], 1)
        self.assertEqual(store.content_types["table"], 1)
        self.assertEqual(store.content_types["figure"], 1)
        self.assertEqual(store.content_types["chart"], 1)

    def test_inconsistent_dimensions_are_rejected(self) -> None:
        chunks = [
            _chunk("text-1", ChunkType.TEXT, [1.0, 0.0, 0.0]),
            _chunk("text-2", ChunkType.TEXT, [1.0, 0.0]),
        ]

        with self.assertRaises(VectorStoreError) as ctx:
            MultimodalVectorStore.build(chunks)
        self.assertIn("dimension", str(ctx.exception))

    def test_save_and_load_round_trip(self) -> None:
        chunks = [
            _chunk("text-1", ChunkType.TEXT, [1.0, 0.0, 0.0]),
            _chunk("table-1", ChunkType.TABLE, [0.0, 1.0, 0.0]),
        ]
        store = MultimodalVectorStore.build(
            chunks,
            source="1706.03762v7.pdf",
            embedding_model="gemini-embedding-001",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "vector_store"
            store.save(target)
            loaded = MultimodalVectorStore.load(target)

        self.assertEqual(loaded.vector_count, 2)
        self.assertEqual(loaded.dimension, 3)
        self.assertEqual(loaded.embedding_model, "gemini-embedding-001")

    def test_metadata_mapping_resolves_vector_ids(self) -> None:
        chunks = [
            _chunk("text-1", ChunkType.TEXT, [1.0, 0.0, 0.0], page=2),
            _chunk("figure-1", ChunkType.FIGURE, [0.0, 1.0, 0.0], page=3),
        ]
        store = MultimodalVectorStore.build(
            chunks,
            source="1706.03762v7.pdf",
            embedding_model="gemini-embedding-001",
        )

        self.assertEqual(store.metadata[0]["chunk_id"], "text-1")
        self.assertEqual(store.metadata[1]["chunk_id"], "figure-1")
        self.assertEqual(store.metadata[1]["page"], 3)

    def test_search_returns_ranked_results(self) -> None:
        chunks = [
            _chunk("text-1", ChunkType.TEXT, [1.0, 0.0, 0.0]),
            _chunk("text-2", ChunkType.TEXT, [0.0, 1.0, 0.0]),
            _chunk("text-3", ChunkType.TEXT, [0.5, 0.5, 0.0]),
        ]
        store = MultimodalVectorStore.build(
            chunks,
            source="1706.03762v7.pdf",
            embedding_model="gemini-embedding-001",
        )

        results = store.search([1.0, 0.0, 0.0], top_k=3)

        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].rank, 1)
        self.assertEqual(results[0].chunk_id, "text-1")

    def test_search_returns_similarity_scores(self) -> None:
        chunks = [
            _chunk("text-1", ChunkType.TEXT, [1.0, 0.0, 0.0]),
            _chunk("text-2", ChunkType.TEXT, [0.0, 1.0, 0.0]),
        ]
        store = MultimodalVectorStore.build(
            chunks,
            source="1706.03762v7.pdf",
            embedding_model="gemini-embedding-001",
        )

        results = store.search([1.0, 0.0, 0.0], top_k=2)

        self.assertIsInstance(results[0].score, float)
        self.assertGreaterEqual(results[0].score, results[1].score)

    def test_empty_input_is_rejected_safely(self) -> None:
        with self.assertRaises(VectorStoreError) as ctx:
            MultimodalVectorStore.build([])
        self.assertIn("empty", str(ctx.exception).lower())

    def test_loader_rejects_missing_or_corrupt_metadata(self) -> None:
        chunks = [_chunk("text-1", ChunkType.TEXT, [1.0, 0.0, 0.0])]
        store = MultimodalVectorStore.build(
            chunks,
            source="1706.03762v7.pdf",
            embedding_model="gemini-embedding-001",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "vector_store"
            store.save(target)

            (target / "metadata.json").unlink()
            with self.assertRaises(VectorStoreError) as missing_ctx:
                MultimodalVectorStore.load(target)
            self.assertIn("missing", str(missing_ctx.exception).lower())

            store.save(target)
            (target / "metadata.json").write_text("{ this is not valid json }", encoding="utf-8")
            with self.assertRaises(VectorStoreError) as corrupt_ctx:
                MultimodalVectorStore.load(target)
            self.assertIn("corrupt", str(corrupt_ctx.exception).lower())

    def test_rebuild_overwrites_without_duplicates(self) -> None:
        chunks = [
            _chunk("text-1", ChunkType.TEXT, [1.0, 0.0, 0.0]),
            _chunk("table-1", ChunkType.TABLE, [0.0, 1.0, 0.0]),
            _chunk("figure-1", ChunkType.FIGURE, [0.0, 0.0, 1.0]),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "vector_store"

            first = MultimodalVectorStore.build(
                chunks,
                source="1706.03762v7.pdf",
                embedding_model="gemini-embedding-001",
            )
            first.save(target)

            second = MultimodalVectorStore.build(
                chunks,
                source="1706.03762v7.pdf",
                embedding_model="gemini-embedding-001",
            )
            second.save(target)

            loaded = MultimodalVectorStore.load(target)
            self.assertEqual(loaded.vector_count, len(chunks))
            self.assertEqual(len(loaded.metadata), len(chunks))

            with open(target / "store_info.json", "r", encoding="utf-8") as fh:
                info = json.load(fh)
            self.assertEqual(info["vector_count"], len(chunks))


if __name__ == "__main__":
    unittest.main()
