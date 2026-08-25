"""Unit tests for grounding diagnostic utilities."""

from __future__ import annotations

import unittest

from src.answer_schema import AnswerSource, GroundedAnswer
from src.context_schema import ContextSource, GroundedContext
from src.grounding_checks import (
    extract_numeric_values,
    extract_source_references,
    find_unsupported_numbers,
    is_insufficient_context_answer,
    run_groundedness_checks,
    validate_source_references,
)


def _context_with_text(content: str) -> GroundedContext:
    source = ContextSource(
        rank=1,
        score=0.9,
        chunk_id="table-1",
        source_document_id="doc-1",
        content_type="table",
        page=8,
        source="paper.pdf",
        section="6 Results",
        caption="Table 2",
        content=content,
        metadata={},
    )
    return GroundedContext(
        query="BLEU scores?",
        sources=[source],
        formatted_context=f"[Source 1]\n{content}",
        source_count=1,
    )


class GroundingChecksTest(unittest.TestCase):
    def test_numeric_values_from_context_are_recognized(self) -> None:
        text = "Transformer (base) BLEU = 27.3 and Transformer (big) BLEU = 28.4"
        numbers = extract_numeric_values(text)
        self.assertIn(27.3, numbers)
        self.assertIn(28.4, numbers)

    def test_unsupported_answer_numbers_are_detected(self) -> None:
        context = "BLEU = 27.3 and training cost = 3.3"
        answer = "The model achieved BLEU = 27.5."
        report = find_unsupported_numbers(context, answer)
        self.assertIn(27.5, report.unsupported_numbers)
        self.assertNotIn(27.3, report.unsupported_numbers)

    def test_supported_answer_numbers_pass(self) -> None:
        context = "BLEU = 27.3"
        answer = "The Transformer achieved BLEU = 27.3. [Source 1]"
        report = find_unsupported_numbers(context, answer)
        self.assertEqual(report.unsupported_numbers, [])

    def test_empty_answers_are_detected(self) -> None:
        context = _context_with_text("Some content")
        answer = GroundedAnswer(
            query="Question?",
            answer="   ",
            sources=[],
            model="test-model",
        )
        result = run_groundedness_checks("Question?", context, answer)
        self.assertFalse(result.checks["non_empty_answer"])

    def test_source_references_are_validated(self) -> None:
        self.assertTrue(validate_source_references("Answer [Source 1]", available_ranks={1, 2}))
        self.assertFalse(validate_source_references("Answer [Source 9]", available_ranks={1, 2}))
        self.assertEqual(extract_source_references("See [Source 1] and [Source 2]"), [1, 2])

    def test_insufficient_context_detection(self) -> None:
        self.assertTrue(
            is_insufficient_context_answer(
                "The retrieved context does not contain enough information to answer this question."
            )
        )
        self.assertFalse(is_insufficient_context_answer("The Transformer uses attention. [Source 1]"))

    def test_table_numeric_check_in_summary(self) -> None:
        context = _context_with_text("Transformer base BLEU 27.3")
        answer = GroundedAnswer(
            query="BLEU?",
            answer="BLEU 27.3 [Source 1]",
            sources=[
                AnswerSource(
                    rank=1,
                    chunk_id="table-1",
                    content_type="table",
                    page=8,
                    section="6 Results",
                    score=0.9,
                )
            ],
            model="test-model",
        )
        result = run_groundedness_checks(
            "BLEU?",
            context,
            answer,
            expect_table_numbers=True,
        )
        self.assertTrue(result.checks["table_numbers_traceable"])

    def test_figure_source_reference_check(self) -> None:
        context = GroundedContext(
            query="Architecture?",
            sources=[
                ContextSource(
                    rank=1,
                    score=0.88,
                    chunk_id="fig-1",
                    source_document_id="doc-1",
                    content_type="figure",
                    page=3,
                    source="paper.pdf",
                    section="3 Model Architecture",
                    caption="Figure 1",
                    content="Encoder on the left and decoder on the right.",
                    metadata={},
                )
            ],
            formatted_context="figure context",
            source_count=1,
        )
        answer = GroundedAnswer(
            query="Architecture?",
            answer="The diagram shows encoder and decoder stacks. [Source 1]",
            sources=[
                AnswerSource(
                    rank=1,
                    chunk_id="fig-1",
                    content_type="figure",
                    page=3,
                    section="3 Model Architecture",
                    score=0.88,
                )
            ],
            model="test-model",
        )
        result = run_groundedness_checks(
            "Architecture?",
            context,
            answer,
            expect_figure_source=True,
        )
        self.assertTrue(result.checks["figure_source_referenced"])


if __name__ == "__main__":
    unittest.main()
