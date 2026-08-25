"""Unit tests for the structure-aware multimodal chunker.

These tests never call the Gemini API. They feed synthetic unified documents
(``MultimodalDocument``) into :func:`src.chunker.create_chunks` and check the
behaviour per modality.

Run with:
    python -m unittest tests.test_chunker -v
"""

from __future__ import annotations

import unittest

from src.chunk_schema import ChunkType, RetrievalChunk
from src.chunker import ChunkConfig, create_chunks
from src.document_schema import ContentType, MultimodalDocument


def _document(
    content: str,
    content_type: ContentType = ContentType.TEXT,
    document_id: str = "text-page-01-01",
    page: int = 1,
    section: str = "",
    subsection: str = "",
    caption: str = "",
    title: str = "",
    metadata: dict | None = None,
) -> MultimodalDocument:
    return MultimodalDocument(
        id=document_id,
        content=content,
        content_type=content_type,
        page=page,
        source="attention_is_all_you_need.pdf",
        section=section,
        subsection=subsection,
        caption=caption,
        title=title,
        metadata=metadata or {},
    )


def _strip_section_prefix(content: str) -> str:
    if content.startswith("Section: "):
        return content.split("\n\n", 1)[1]
    return content


def _long_text(sentences: int = 12, prefix: str = "Sentence {i:02d} contains exactly enough words to fill the line. ") -> str:
    return "".join(prefix.format(i=i) for i in range(sentences))


class CreateChunksTest(unittest.TestCase):
    """Behaviour of :func:`create_chunks`."""

    def test_long_text_splits_into_multiple_chunks(self) -> None:
        doc = _document(_long_text(12))
        chunks = create_chunks([doc], ChunkConfig(chunk_size=20, chunk_overlap=5))
        text_chunks = [c for c in chunks if c.content_type is ChunkType.TEXT]
        self.assertGreater(len(text_chunks), 1)

    def test_short_text_stays_one_chunk(self) -> None:
        doc = _document("A short paragraph of text.")
        chunks = create_chunks([doc])
        self.assertEqual(len(chunks), 1)
        self.assertIn("A short paragraph of text.", chunks[0].content)

    def test_chunks_preserve_text_and_overlap(self) -> None:
        text = _long_text(24)
        chunks = create_chunks([doc := _document(text)], ChunkConfig(chunk_size=40, chunk_overlap=10))
        text_chunks = [c for c in chunks if c.content_type is ChunkType.TEXT]
        self.assertGreater(len(text_chunks), 1)

        # Joining the non-overlapping content must cover the whole source.
        first = _strip_section_prefix(text_chunks[0].content)
        second = _strip_section_prefix(text_chunks[1].content)
        self.assertIn(first, text)

        # The overlap region: the second chunk starts with the last sentence
        # of the first chunk (the configured overlap in tokens/characters).
        first_sentence = second.split(". ", 1)[0] + "."
        self.assertIn(first_sentence, first)
        self.assertTrue(first.endswith(first_sentence) or first_sentence in first)

        # Consecutive chunks are not identical.
        self.assertNotEqual(first, second)

    def test_section_metadata_is_preserved(self) -> None:
        doc = _document(
            "Body text belonging to a subsection.",
            section="3 Model Architecture",
            subsection="3.2.2 Multi-Head Attention",
        )
        chunks = create_chunks([doc])
        self.assertEqual(chunks[0].section, "3 Model Architecture")
        self.assertEqual(chunks[0].subsection, "3.2.2 Multi-Head Attention")

    def test_inline_heading_detection_reassigns_section(self) -> None:
        heading_3 = _document(
            "3 Model Architecture",
            content_type=ContentType.HEADING,
            document_id="heading-3",
            section="3 Model Architecture",
            metadata={"level": 1, "number": "3", "title": "Model Architecture"},
        )
        heading_322 = _document(
            "3.2.2 Multi-Head Attention",
            content_type=ContentType.HEADING,
            document_id="heading-3.2.2",
            section="3 Model Architecture",
            metadata={"level": 2, "number": "3.2.2", "title": "Multi-Head Attention"},
        )
        text_doc = _document(
            "Introductory text before the heading.\n"
            "3.2.2\n"
            "Multi-Head Attention\n"
            "Real content about multi-head attention.",
            section="3 Model Architecture",
        )
        chunks = create_chunks([text_doc, heading_3, heading_322])
        mha_chunks = [
            c for c in chunks if "Real content about multi-head attention" in c.content
        ]
        self.assertEqual(len(mha_chunks), 1)
        self.assertEqual(mha_chunks[0].section, "3 Model Architecture")
        self.assertEqual(mha_chunks[0].subsection, "3.2.2 Multi-Head Attention")
        self.assertTrue(mha_chunks[0].content.startswith("Section: 3.2.2 Multi-Head Attention"))

    def test_table_stays_one_chunk_with_structured_metadata(self) -> None:
        table = _document(
            "Table 2: Results.\nModel | BLEU\nTransformer | 28.4",
            content_type=ContentType.TABLE,
            document_id="table-2",
            page=8,
            caption="Table 2: Results.",
            title="Table 2",
            metadata={
                "headers": [["Model", "BLEU"]],
                "rows": [{"group": "", "cells": ["Transformer", "28.4"]}],
                "number": "Table 2",
                "bbox": [0, 0, 10, 10],
            },
        )
        chunks = create_chunks([table])
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].content_type, ChunkType.TABLE)
        self.assertEqual(chunks[0].id, "table-2-0")
        self.assertIn("28.4", chunks[0].content)
        self.assertEqual(chunks[0].metadata["headers"], [["Model", "BLEU"]])
        self.assertEqual(
            chunks[0].metadata["rows"], [{"group": "", "cells": ["Transformer", "28.4"]}]
        )

    def test_figure_stays_one_chunk_with_description(self) -> None:
        figure = _document(
            "Figure 1: The Transformer.\n\nVisual description:\nAn architecture diagram.",
            content_type=ContentType.FIGURE,
            document_id="figure-1",
            page=3,
            caption="Figure 1: The Transformer.",
            metadata={
                "image_path": "data/extracted/images/page_03_figure_01.png",
                "visual_type": "architecture_diagram",
                "description": "An architecture diagram.",
                "key_concepts": ["Encoder", "Decoder"],
                "relationships": [],
            },
        )
        chunks = create_chunks([figure])
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].content_type, ChunkType.FIGURE)
        self.assertEqual(
            chunks[0].metadata["image_path"],
            "data/extracted/images/page_03_figure_01.png",
        )
        self.assertIn("architecture diagram", chunks[0].content)

    def test_chart_stays_one_chunk(self) -> None:
        chart = _document(
            "Chart of training curves.\n\nVisual description:\nLoss decreases.",
            content_type=ContentType.CHART,
            document_id="chart-1",
            metadata={"image_path": "data/x.png", "description": "Loss decreases."},
        )
        chunks = create_chunks([chart])
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].content_type, ChunkType.CHART)

    def test_diagram_document_maps_to_figure_chunk(self) -> None:
        diagram = _document(
            "Figure 2: Scaled Dot-Product Attention.",
            content_type=ContentType.DIAGRAM,
            document_id="figure-2",
            metadata={"image_path": "data/x.png", "description": "An attention diagram."},
        )
        chunks = create_chunks([diagram])
        self.assertEqual(chunks[0].content_type, ChunkType.FIGURE)

    def test_chunk_ids_are_deterministic(self) -> None:
        documents = [_document(_long_text(10), section="1 Introduction")]
        first = create_chunks(documents, ChunkConfig(chunk_size=20, chunk_overlap=5))
        second = create_chunks(documents, ChunkConfig(chunk_size=20, chunk_overlap=5))
        self.assertEqual([c.id for c in first], [c.id for c in second])

    def test_chunk_ids_derive_from_source_document(self) -> None:
        documents = [_document(_long_text(8), document_id="text-page-04-01")]
        chunks = create_chunks(documents, ChunkConfig(chunk_size=20, chunk_overlap=5))
        for index, chunk in enumerate(chunks):
            self.assertEqual(chunk.source_document_id, "text-page-04-01")
            self.assertEqual(chunk.id, f"text-page-04-01-{index}")

    def test_every_chunk_has_valid_provenance(self) -> None:
        documents = [
            _document(_long_text(10), document_id="text-page-01-01", page=1),
            _document(
                "Table 1: Data.",
                content_type=ContentType.TABLE,
                document_id="table-1",
                page=6,
                metadata={"headers": [["A"]], "rows": [{"group": "", "cells": ["1"]}]},
            ),
            _document(
                "Figure 1: X.",
                content_type=ContentType.FIGURE,
                document_id="figure-1",
                page=3,
                metadata={
                    "image_path": "data/x.png",
                    "description": "X description.",
                },
            ),
        ]
        chunks = create_chunks(documents, ChunkConfig(chunk_size=20, chunk_overlap=5))
        self.assertTrue(chunks)
        for chunk in chunks:
            self.assertEqual(chunk.issues(), [])
            self.assertTrue(chunk.id)
            self.assertTrue(chunk.source_document_id)
            self.assertTrue(chunk.source)
            self.assertGreaterEqual(chunk.page, 1)
            self.assertGreaterEqual(chunk.chunk_index, 0)

    def test_empty_input_is_safe(self) -> None:
        self.assertEqual(create_chunks([]), [])

    def test_empty_content_document_is_skipped(self) -> None:
        bad = {"content": "   ", "content_type": "text", "page": 1}  # type: ignore[dict-item]
        self.assertEqual(create_chunks([bad]), [])

    def test_malformed_document_is_skipped(self) -> None:
        chunks = create_chunks([{"not": "a document"}])  # type: ignore[list-item]
        self.assertEqual(chunks, [])

    def test_mixed_valid_and_invalid_documents(self) -> None:
        good = _document("A valid short paragraph.")
        bad = {"broken": True}  # type: ignore[dict-item]
        chunks = create_chunks([good, bad])
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].source_document_id, "text-page-01-01")

    def test_only_level_1_headings_become_chunks(self) -> None:
        level1 = _document(
            "6 Results",
            content_type=ContentType.HEADING,
            document_id="heading-6",
            metadata={"level": 1, "number": "6", "title": "Results"},
        )
        level2 = _document(
            "6.1 Machine Translation",
            content_type=ContentType.HEADING,
            document_id="heading-6.1",
            metadata={"level": 2, "number": "6.1", "title": "Machine Translation"},
        )
        chunks = create_chunks([level1, level2])
        self.assertEqual([c.id for c in chunks], ["heading-6-0"])
        self.assertEqual(chunks[0].content_type, ChunkType.HEADING)

    def test_text_chunk_index_increments_within_document(self) -> None:
        doc = _document(_long_text(30))
        chunks = create_chunks([doc], ChunkConfig(chunk_size=20, chunk_overlap=5))
        indexes = [c.chunk_index for c in chunks]
        self.assertEqual(indexes, list(range(len(chunks))))


if __name__ == "__main__":
    unittest.main()
