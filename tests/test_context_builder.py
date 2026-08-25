"""Unit tests for the grounded context builder."""

from __future__ import annotations

import unittest

from src.config import Config
from src.context_builder import ContextBuilder
from src.retrieval_schema import RetrievalResult


class _FakeConfig:
    max_context_chunks = 3
    max_context_characters = 4000
    max_context_min_score = None


def _result(
    chunk_id: str,
    content_type: str,
    content: str,
    *,
    rank: int,
    score: float,
    page: int = 1,
    section: str = "3 Model Architecture",
    subsection: str = "",
    caption: str = "",
    source_document_id: str = "doc-1",
) -> RetrievalResult:
    return RetrievalResult(
        rank=rank,
        score=score,
        chunk_id=chunk_id,
        source_document_id=source_document_id,
        content=content,
        content_type=content_type,
        page=page,
        source="1706.03762v7.pdf",
        section=section,
        subsection=subsection,
        caption=caption,
        metadata={"kind": content_type},
    )


class ContextBuilderTest(unittest.TestCase):
    def test_empty_results_produce_valid_empty_context(self) -> None:
        builder = ContextBuilder("What is attention?", config=_FakeConfig())

        context = builder.build([])

        self.assertEqual(context.query, "What is attention?")
        self.assertEqual(context.source_count, 0)
        self.assertEqual(context.sources, [])
        self.assertEqual(context.formatted_context, "")

    def test_results_are_formatted_correctly(self) -> None:
        builder = ContextBuilder("What is attention?", config=_FakeConfig())
        results = [
            _result(
                "table-1",
                "table",
                "Table 2: BLEU scores for the Transformer.",
                rank=1,
                score=0.92,
                page=8,
                section="6 Results",
                caption="Table 2: BLEU scores for the Transformer.",
            )
        ]

        context = builder.build(results)

        self.assertIn("[Source 1]", context.formatted_context)
        self.assertIn("Content Type: TABLE", context.formatted_context)
        self.assertIn("Caption: Table 2: BLEU scores for the Transformer.", context.formatted_context)
        self.assertIn("Content:", context.formatted_context)

    def test_source_metadata_is_preserved(self) -> None:
        builder = ContextBuilder("What is attention?", config=_FakeConfig())
        result = _result(
            "figure-1",
            "figure",
            "Figure 1 content.",
            rank=1,
            score=0.81,
            page=3,
            section="3 Model Architecture",
            subsection="3.1 Encoder and Decoder Stacks",
            caption="Figure 1: The Transformer - model architecture.",
            source_document_id="figure-1-doc",
        )

        context = builder.build([result])

        source = context.sources[0]
        self.assertEqual(source.chunk_id, "figure-1")
        self.assertEqual(source.source_document_id, "figure-1-doc")
        self.assertEqual(source.page, 3)
        self.assertEqual(source.section, "3 Model Architecture")
        self.assertEqual(source.subsection, "3.1 Encoder and Decoder Stacks")
        self.assertEqual(source.caption, "Figure 1: The Transformer - model architecture.")
        self.assertEqual(source.score, 0.81)

    def test_content_types_are_preserved(self) -> None:
        builder = ContextBuilder("What is attention?", config=_FakeConfig())
        results = [
            _result("text-1", "text", "Text content.", rank=1, score=0.91),
            _result("figure-1", "figure", "Figure content.", rank=2, score=0.89),
        ]

        context = builder.build(results)

        self.assertEqual([source.content_type for source in context.sources], ["text", "figure"])
        self.assertIn("CONTENT TYPE: TEXT", context.formatted_context.upper())
        self.assertIn("CONTENT TYPE: FIGURE", context.formatted_context.upper())

    def test_maximum_source_count_is_respected(self) -> None:
        config = _FakeConfig()
        config.max_context_chunks = 2
        builder = ContextBuilder("What is attention?", config=config)
        results = [
            _result(f"text-{index}", "text", f"Text {index}", rank=index, score=1.0 - index * 0.1)
            for index in range(1, 5)
        ]

        context = builder.build(results)

        self.assertEqual(context.source_count, 2)
        self.assertEqual([source.chunk_id for source in context.sources], ["text-1", "text-2"])

    def test_maximum_character_budget_is_respected(self) -> None:
        config = _FakeConfig()
        config.max_context_characters = 160
        builder = ContextBuilder("What is attention?", config=config)
        results = [
            _result("text-1", "text", "A" * 300, rank=1, score=0.95),
            _result("text-2", "text", "B" * 10, rank=2, score=0.94),
        ]

        context = builder.build(results)

        self.assertLessEqual(len(context.formatted_context), 160)
        self.assertEqual(context.source_count, 1)

    def test_duplicate_chunk_ids_are_removed(self) -> None:
        builder = ContextBuilder("What is attention?", config=_FakeConfig())
        results = [
            _result("dup-1", "text", "First duplicate.", rank=1, score=0.95),
            _result("dup-1", "text", "Second duplicate.", rank=2, score=0.90),
            _result("text-2", "text", "Another chunk.", rank=3, score=0.89),
        ]

        context = builder.build(results)

        self.assertEqual([source.chunk_id for source in context.sources], ["dup-1", "text-2"])

    def test_scores_are_preserved(self) -> None:
        builder = ContextBuilder("What is attention?", config=_FakeConfig())
        results = [
            _result("text-1", "text", "Text content.", rank=1, score=0.97321),
        ]

        context = builder.build(results)

        self.assertAlmostEqual(context.sources[0].score, 0.97321)

    def test_source_ordering_is_preserved(self) -> None:
        builder = ContextBuilder("What is attention?", config=_FakeConfig())
        results = [
            _result("text-1", "text", "Text content.", rank=1, score=0.96),
            _result("table-1", "table", "Table content.", rank=2, score=0.95),
            _result("figure-1", "figure", "Figure content.", rank=3, score=0.94),
        ]

        context = builder.build(results)

        self.assertEqual([source.rank for source in context.sources], [1, 2, 3])
        self.assertEqual([source.chunk_id for source in context.sources], ["text-1", "table-1", "figure-1"])

    def test_no_embeddings_appear_in_final_context(self) -> None:
        builder = ContextBuilder("What is attention?", config=_FakeConfig())
        result = _result("text-1", "text", "Text content.", rank=1, score=0.96)

        context = builder.build([result])

        self.assertNotIn("embedding", context.formatted_context.lower())
        self.assertNotIn("[", context.formatted_context.split("Content:")[-1])

    def test_minimum_score_filters_results(self) -> None:
        builder = ContextBuilder("What is attention?", config=_FakeConfig())
        results = [
            _result("text-1", "text", "Text content.", rank=1, score=0.96),
            _result("text-2", "text", "Filtered out.", rank=2, score=0.50),
        ]

        context = builder.build(results, min_score=0.9)

        self.assertEqual([source.chunk_id for source in context.sources], ["text-1"])


if __name__ == "__main__":
    unittest.main()
