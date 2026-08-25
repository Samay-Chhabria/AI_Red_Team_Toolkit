"""Unit tests for the retrieval chunk schema.

No API calls are made in these tests.

Run with:
    python -m unittest tests.test_chunk_schema -v
"""

from __future__ import annotations

import unittest

from src.chunk_schema import (
    SUPPORTED_CHUNK_TYPES,
    ChunkType,
    ChunksCorpus,
    RetrievalChunk,
)


def _chunk(**overrides: object) -> RetrievalChunk:
    base: dict[str, object] = {
        "id": "figure-1-0",
        "content": "A caption and description.",
        "content_type": ChunkType.FIGURE,
        "source_document_id": "figure-1",
        "page": 3,
        "source": "attention_is_all_you_need.pdf",
        "section": "3 Model Architecture",
        "metadata": {
            "image_path": "data/extracted/images/page_03_figure_01.png",
            "description": "A description.",
        },
    }
    base.update(overrides)
    return RetrievalChunk(**base)  # type: ignore[arg-type]


class RetrievalChunkTest(unittest.TestCase):
    def test_valid_chunk_constructs(self) -> None:
        chunk = _chunk()
        self.assertEqual(chunk.id, "figure-1-0")
        self.assertEqual(chunk.content_type, ChunkType.FIGURE)
        self.assertEqual(chunk.chunk_index, 0)
        self.assertEqual(chunk.parent_id, "")
        self.assertEqual(chunk.issues(), [])

    def test_supported_types(self) -> None:
        self.assertEqual(
            SUPPORTED_CHUNK_TYPES,
            frozenset({"text", "heading", "table", "figure", "chart"}),
        )

    def test_empty_content_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _chunk(content="   ")

    def test_empty_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _chunk(id="")

    def test_empty_source_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _chunk(source="   ")

    def test_empty_source_document_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _chunk(source_document_id="")

    def test_zero_page_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _chunk(page=0)

    def test_negative_chunk_index_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _chunk(chunk_index=-1)

    def test_invalid_content_type_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _chunk(content_type="audio")  # type: ignore[arg-type]

    def test_table_chunk_reports_missing_structured_data(self) -> None:
        chunk = _chunk(
            content_type=ChunkType.TABLE,
            content="Table 1: text only.",
            metadata={},
        )
        self.assertTrue(any("structured data" in issue for issue in chunk.issues()))

    def test_table_chunk_with_structured_data_passes(self) -> None:
        chunk = _chunk(
            content_type=ChunkType.TABLE,
            content="Table 1: rows.",
            metadata={"headers": [["A", "B"]], "rows": [{"group": "", "cells": ["1", "2"]}]},
        )
        self.assertEqual(chunk.issues(), [])

    def test_figure_chunk_reports_missing_image_path(self) -> None:
        chunk = _chunk(metadata={"description": "Only a description."})
        self.assertTrue(any("image path" in issue for issue in chunk.issues()))

    def test_figure_chunk_reports_missing_description(self) -> None:
        chunk = _chunk(metadata={"image_path": "data/x.png"})
        self.assertTrue(any("description" in issue for issue in chunk.issues()))


class ChunksCorpusTest(unittest.TestCase):
    def test_count_must_match_chunks(self) -> None:
        chunks = [_chunk(id="a-0"), _chunk(id="b-0", content_type=ChunkType.TEXT, source_document_id="b")]
        corpus = ChunksCorpus(source="paper.pdf", chunk_count=2, chunks=chunks)
        self.assertEqual(corpus.chunk_count, 2)

    def test_mismatched_count_rejected(self) -> None:
        chunks = [_chunk(id="a-0")]
        with self.assertRaises(ValueError):
            ChunksCorpus(source="paper.pdf", chunk_count=7, chunks=chunks)

    def test_serializes_content_type_to_string(self) -> None:
        corpus = ChunksCorpus(
            source="paper.pdf",
            chunk_count=1,
            configuration={"chunk_size": 700, "chunk_overlap": 80},
            chunks=[_chunk()],
        )
        raw = corpus.model_dump(mode="json")
        self.assertEqual(raw["chunks"][0]["content_type"], "figure")


if __name__ == "__main__":
    unittest.main()
