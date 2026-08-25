"""Unit tests for grounded answer generation.

These tests NEVER call the Gemini API. They mock the Gemini client layer.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.answer_schema import GroundedAnswer
from src.config import Config
from src.context_builder import ContextBuilder
from src.context_schema import ContextSource, GroundedContext
from src.generator import (
    EMPTY_CONTEXT_MESSAGE,
    GROUNDING_SYSTEM_INSTRUCTION,
    GeneratorError,
    GroundedAnswerGenerator,
    save_answer_record,
)
from src.retrieval_schema import RetrievalResult


class _FakeConfig:
    generation_model = "test-generation-model"
    gemini_temperature = 0.2
    gemini_max_output_tokens = 1024
    gemini_api_key = "secret-test-key-12345"
    max_context_chunks = 5
    max_context_characters = 12000
    max_context_min_score = None


def _context_source(
    *,
    rank: int = 1,
    content: str = "Multi-head attention allows the model to attend jointly.",
    content_type: str = "text",
) -> ContextSource:
    return ContextSource(
        rank=rank,
        score=0.91,
        chunk_id=f"chunk-{rank}",
        source_document_id="doc-1",
        content_type=content_type,
        page=4,
        source="1706.03762v7.pdf",
        section="3.2.2 Multi-Head Attention",
        content=content,
        metadata={},
    )


def _grounded_context(*, sources: list[ContextSource] | None = None) -> GroundedContext:
    selected = sources or [_context_source()]
    formatted = ContextBuilder("What is multi-head attention?", config=_FakeConfig()).build(
        [
            RetrievalResult(
                rank=source.rank,
                score=source.score,
                chunk_id=source.chunk_id,
                source_document_id=source.source_document_id,
                content=source.content,
                content_type=source.content_type,
                page=source.page,
                source=source.source,
                section=source.section,
                subsection=source.subsection,
                caption=source.caption,
                metadata=source.metadata,
            )
            for source in selected
        ]
    )
    return formatted


class GroundedAnswerGeneratorTest(unittest.TestCase):
    @mock.patch("src.generator.generate_text")
    def test_valid_context_produces_generated_answer(self, mock_generate) -> None:
        mock_generate.return_value = (
            "Multi-head attention lets the model attend jointly. [Source 1]\n\n"
            "Sources:\n[Source 1] Page 4 — 3.2.2 Multi-Head Attention"
        )
        generator = GroundedAnswerGenerator(config=_FakeConfig())
        context = _grounded_context()

        answer = generator.generate(query="What is multi-head attention?", context=context)

        self.assertIsInstance(answer, GroundedAnswer)
        self.assertIn("Multi-head attention", answer.answer)
        self.assertEqual(answer.model, "test-generation-model")
        self.assertEqual(len(answer.sources), 1)
        self.assertEqual(answer.sources[0].chunk_id, "chunk-1")

    def test_empty_context_is_handled_safely(self) -> None:
        generator = GroundedAnswerGenerator(config=_FakeConfig())
        context = GroundedContext(
            query="What is attention?",
            sources=[],
            formatted_context="",
            source_count=0,
        )

        with mock.patch("src.generator.generate_text") as mock_generate:
            answer = generator.generate(query="What is attention?", context=context)

        mock_generate.assert_not_called()
        self.assertEqual(answer.answer, EMPTY_CONTEXT_MESSAGE)
        self.assertEqual(answer.sources, [])

    @mock.patch("src.generator.generate_text")
    def test_query_is_included_in_generation_request(self, mock_generate) -> None:
        mock_generate.return_value = "Answer [Source 1]"
        generator = GroundedAnswerGenerator(config=_FakeConfig())
        context = _grounded_context()

        generator.generate(query="Explain attention heads", context=context)

        prompt = mock_generate.call_args.args[0]
        self.assertIn("Explain attention heads", prompt)
        self.assertIn("USER QUESTION:", prompt)

    @mock.patch("src.generator.generate_text")
    def test_retrieved_context_is_included(self, mock_generate) -> None:
        mock_generate.return_value = "Answer [Source 1]"
        generator = GroundedAnswerGenerator(config=_FakeConfig())
        context = _grounded_context()

        generator.generate(query="What is attention?", context=context)

        prompt = mock_generate.call_args.args[0]
        self.assertIn(context.formatted_context, prompt)
        self.assertIn("RETRIEVED CONTEXT:", prompt)

    @mock.patch("src.generator.generate_text")
    def test_grounding_instructions_are_included(self, mock_generate) -> None:
        mock_generate.return_value = "Answer [Source 1]"
        generator = GroundedAnswerGenerator(config=_FakeConfig())
        context = _grounded_context()

        generator.generate(query="What is attention?", context=context)

        kwargs = mock_generate.call_args.kwargs
        self.assertEqual(kwargs["system_instruction"], GROUNDING_SYSTEM_INSTRUCTION)
        self.assertIn("ONLY using the supplied retrieved context", GROUNDING_SYSTEM_INSTRUCTION)
        self.assertIn("evidence only", GROUNDING_SYSTEM_INSTRUCTION)

    @mock.patch("src.generator.generate_text")
    def test_source_metadata_is_preserved(self, mock_generate) -> None:
        mock_generate.return_value = "Answer [Source 1]"
        generator = GroundedAnswerGenerator(config=_FakeConfig())
        context = _grounded_context()

        answer = generator.generate(query="What is attention?", context=context)

        self.assertEqual(answer.sources[0].content_type, "text")
        self.assertEqual(answer.sources[0].page, 4)
        self.assertEqual(answer.sources[0].section, "3.2.2 Multi-Head Attention")
        self.assertAlmostEqual(answer.sources[0].score, 0.91)

    @mock.patch("src.generator.generate_text")
    def test_api_errors_are_handled(self, mock_generate) -> None:
        from src.gemini_client import GeminiClientError

        mock_generate.side_effect = GeminiClientError("API failed")
        generator = GroundedAnswerGenerator(config=_FakeConfig())
        context = _grounded_context()

        with self.assertRaises(GeneratorError) as ctx:
            generator.generate(query="What is attention?", context=context)
        self.assertIn("API failed", str(ctx.exception))

    @mock.patch("src.generator.generate_text")
    def test_api_keys_never_appear_in_logs(self, mock_generate) -> None:
        mock_generate.return_value = "Answer [Source 1]"
        generator = GroundedAnswerGenerator(config=_FakeConfig())
        context = _grounded_context()

        with mock.patch("builtins.print") as mock_print:
            generator.generate(query="What is attention?", context=context)

        combined_output = str(mock_generate.call_args) + str(mock_print.call_args_list)
        self.assertNotIn(_FakeConfig.gemini_api_key, combined_output)

    @mock.patch("src.generator.generate_text")
    def test_generator_does_not_perform_retrieval(self, mock_generate) -> None:
        mock_generate.return_value = "Answer [Source 1]"
        generator = GroundedAnswerGenerator(config=_FakeConfig())
        context = _grounded_context()

        with mock.patch("src.retriever.MultimodalRetriever.retrieve") as mock_retrieve:
            generator.generate(query="What is attention?", context=context)

        mock_retrieve.assert_not_called()

    def test_blank_query_is_rejected(self) -> None:
        generator = GroundedAnswerGenerator(config=_FakeConfig())
        context = _grounded_context()

        with self.assertRaises(GeneratorError):
            generator.generate(query="   ", context=context)


class SaveAnswerRecordTest(unittest.TestCase):
    def test_save_answer_record_excludes_api_key(self) -> None:
        context = _grounded_context()
        answer = GroundedAnswer(
            query="What is attention?",
            answer="Test answer",
            sources=[],
            model="test-generation-model",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            save_answer_record(
                query="What is attention?",
                context=context,
                answer=answer,
                top_k=5,
                log_dir=tmp_dir,
            )
            payloads = list(Path(tmp_dir).glob("answer_*.json"))
            self.assertEqual(len(payloads), 1)
            payload = payloads[0].read_text(encoding="utf-8")

        self.assertNotIn(_FakeConfig.gemini_api_key, payload)
        self.assertIn("Test answer", payload)


if __name__ == "__main__":
    unittest.main()
