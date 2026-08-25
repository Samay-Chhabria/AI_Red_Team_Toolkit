"""Unit tests for the retrieval evaluation helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.context_schema import ContextSource, GroundedContext
from src.retrieval_evaluation import (
    QueryEvaluation,
    RetrievalEvaluationMetrics,
    EvaluationQuery,
    keyword_hit_at_k,
    load_queries,
    modality_hit_at_k,
    save_results,
    summarize,
)
from src.retrieval_schema import RetrievalResult


def _result(chunk_id: str, content_type: str, content: str, *, rank: int, score: float) -> RetrievalResult:
    return RetrievalResult(
        rank=rank,
        score=score,
        chunk_id=chunk_id,
        source_document_id=f"{chunk_id}-doc",
        content=content,
        content_type=content_type,
        page=1,
        source="1706.03762v7.pdf",
        section="6 Results",
        caption="",
        metadata={},
    )


class RetrievalEvaluationTest(unittest.TestCase):
    def test_modality_hit_at_k_is_calculated_correctly(self) -> None:
        results = [
            _result("text-1", "text", "text content", rank=1, score=0.9),
            _result("table-1", "table", "BLEU table", rank=2, score=0.8),
        ]

        self.assertTrue(modality_hit_at_k(results, ["table"], 2))
        self.assertFalse(modality_hit_at_k(results, ["figure"], 2))

    def test_keyword_hit_at_k_is_calculated_correctly(self) -> None:
        results = [
            _result("text-1", "text", "Multi-head attention is used here.", rank=1, score=0.9),
            _result("table-1", "table", "BLEU score is 28.4.", rank=2, score=0.8),
        ]

        self.assertTrue(keyword_hit_at_k(results, ["BLEU"], 2))
        self.assertFalse(keyword_hit_at_k(results, ["positional encoding"], 2))

    def test_missing_expected_modality_is_reported_as_failure(self) -> None:
        results = [_result("text-1", "text", "Only text", rank=1, score=0.9)]

        self.assertFalse(modality_hit_at_k(results, ["figure"], 5))

    def test_empty_retrieval_results_are_handled_safely(self) -> None:
        self.assertFalse(modality_hit_at_k([], ["text"], 1))
        self.assertFalse(keyword_hit_at_k([], ["attention"], 1))

    def test_summary_metrics_are_computed(self) -> None:
        evals = [
            QueryEvaluation(
                query_id="q1",
                query="query 1",
                expected_modalities=["text"],
                expected_keywords=["attention"],
                retrieved_results=[_result("text-1", "text", "attention", rank=1, score=0.9)],
                selected_context={"query": "query 1", "sources": [], "formatted_context": "", "source_count": 0},
                hit_at_1=True,
                hit_at_3=True,
                hit_at_5=True,
                keyword_hit_at_1=True,
                keyword_hit_at_3=True,
                keyword_hit_at_5=True,
            ),
            QueryEvaluation(
                query_id="q2",
                query="query 2",
                expected_modalities=["table"],
                expected_keywords=["BLEU"],
                retrieved_results=[_result("figure-1", "figure", "diagram", rank=1, score=0.8)],
                selected_context={"query": "query 2", "sources": [], "formatted_context": "", "source_count": 0},
                hit_at_1=False,
                hit_at_3=False,
                hit_at_5=False,
                keyword_hit_at_1=False,
                keyword_hit_at_3=False,
                keyword_hit_at_5=False,
            ),
        ]

        metrics = summarize(evals)

        self.assertIsInstance(metrics, RetrievalEvaluationMetrics)
        self.assertEqual(metrics.queries_evaluated, 2)
        self.assertAlmostEqual(metrics.modality_hit_at_1, 0.5)
        self.assertAlmostEqual(metrics.keyword_hit_at_5, 0.5)

    def test_results_can_be_saved(self) -> None:
        evaluation = QueryEvaluation(
            query_id="q1",
            query="query 1",
            expected_modalities=["text"],
            expected_keywords=["attention"],
            retrieved_results=[_result("text-1", "text", "attention", rank=1, score=0.9)],
            selected_context={"query": "query 1", "sources": [], "formatted_context": "", "source_count": 0},
            hit_at_1=True,
            hit_at_3=True,
            hit_at_5=True,
            keyword_hit_at_1=True,
            keyword_hit_at_3=True,
            keyword_hit_at_5=True,
        )
        metrics = summarize([evaluation])

        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "retrieval_results.json"
            save_results(output, [evaluation], metrics)
            data = output.read_text(encoding="utf-8")

        self.assertIn("queries_evaluated", data)
        self.assertIn("attention", data)

    def test_dataset_loader_reads_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "retrieval_queries.json"
            dataset.write_text(
                """
                [
                  {
                    \"id\": \"q1\",
                    \"query\": \"What is attention?\",
                    \"expected_modalities\": [\"text\"],
                    \"expected_keywords\": [\"attention\"]
                  }
                ]
                """,
                encoding="utf-8",
            )
            queries = load_queries(dataset)

        self.assertEqual(len(queries), 1)
        self.assertIsInstance(queries[0], EvaluationQuery)
        self.assertEqual(queries[0].id, "q1")


if __name__ == "__main__":
    unittest.main()
