"""Unit tests for the multimodal RAG pipeline.

These tests mock all external dependencies (Gemini, FAISS, vector store)
to test pipeline orchestration in isolation.

Test coverage:
  1. Valid query executes all stages
  2. Empty query is rejected
  3. No retrieval results -> controlled response
  4. Retriever fails -> PipelineError
  5. Generator fails -> PipelineError
  6. Grounding checks included
  7. Run is persisted
  8. Each run gets unique ID
  9. Pipeline does not rebuild vector store
  10. API keys not in saved logs
"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from src.answer_schema import AnswerSource, GroundedAnswer
from src.config import Config
from src.context_schema import ContextSource, GroundedContext
from src.grounding_checks import GroundednessCheckResult
from src.pipeline import MultimodalRAGPipeline, PipelineError
from src.pipeline_schema import RAGResult
from src.retrieval_schema import RetrievalResult
from src.run_logger import RunLogger


class TestPipeline(unittest.TestCase):
    """Unit tests for MultimodalRAGPipeline."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.runs_dir = Path(self.temp_dir.name) / "runs"
        self.runs_dir.mkdir(exist_ok=True)

    def tearDown(self) -> None:
        """Clean up temporary files."""
        self.temp_dir.cleanup()

    def _mock_retriever(self, results=None):
        """Create a mock retriever."""
        mock_retriever = mock.Mock()
        mock_retriever.config = Config()
        mock_retriever.retrieve.return_value = results or []
        return mock_retriever

    def _mock_generator(self):
        """Create a mock generator."""
        mock_generator = mock.Mock()
        mock_generator.config = Config()
        return mock_generator

    def _sample_retrieval_results(self) -> list[RetrievalResult]:
        """Return sample retrieval results."""
        return [
            RetrievalResult(
                rank=1,
                score=0.95,
                chunk_id="text-1",
                source_document_id="doc-1",
                content="Multi-head attention allows the model to attend to different parts.",
                content_type="text",
                page=2,
                source="paper.pdf",
                section="Introduction",
                subsection="Attention Mechanism",
                caption="",
                metadata={},
            ),
            RetrievalResult(
                rank=2,
                score=0.87,
                chunk_id="table-1",
                source_document_id="doc-1",
                content="BLEU: 28.4 (Transformer) vs 27.3 (baseline)",
                content_type="table",
                page=8,
                source="paper.pdf",
                section="Results",
                subsection="",
                caption="Table 2: BLEU scores",
                metadata={},
            ),
        ]

    def _sample_answer(self) -> GroundedAnswer:
        """Return a sample answer."""
        return GroundedAnswer(
            query="What is multi-head attention?",
            answer="Multi-head attention allows the model to attend to different parts of the input [Source 1].",
            sources=[AnswerSource(rank=1, chunk_id="text-1", content_type="text", page=2, score=0.95)],
            model="gemini-3.6-flash",
        )

    # Test 1: Valid query executes all stages
    def test_valid_query_executes_all_stages(self) -> None:
        """Test that a valid query executes all pipeline stages."""
        results = self._sample_retrieval_results()
        answer = self._sample_answer()

        retriever = self._mock_retriever(results)
        generator = self._mock_generator()
        generator.generate.return_value = answer
        logger = RunLogger(runs_dir=self.runs_dir)

        pipeline = MultimodalRAGPipeline(
            retriever=retriever,
            generator=generator,
            logger=logger,
        )

        result = pipeline.query("What is multi-head attention?")

        # Verify stages executed
        retriever.retrieve.assert_called_once()
        generator.generate.assert_called_once()

        # Verify result
        self.assertEqual(result.query, "What is multi-head attention?")
        self.assertEqual(len(result.retrieval_results), 2)
        self.assertEqual(result.answer.answer, answer.answer)
        self.assertIsNotNone(result.grounding_checks)

    # Test 2: Empty query is rejected
    def test_empty_query_rejected(self) -> None:
        """Test that empty queries are rejected."""
        pipeline = MultimodalRAGPipeline()
        with self.assertRaises(PipelineError):
            pipeline.query("")
        with self.assertRaises(PipelineError):
            pipeline.query("   ")

    # Test 3: No retrieval results -> controlled response
    def test_no_retrieval_results_controlled_response(self) -> None:
        """Test controlled response when retrieval returns no results."""
        retriever = self._mock_retriever(results=[])
        generator = self._mock_generator()
        logger = RunLogger(runs_dir=self.runs_dir)

        # Mock generator to handle empty context
        empty_answer = GroundedAnswer(
            query="What is foo?",
            answer="I couldn't find enough relevant information in the retrieved paper context to answer that question.",
            sources=[],
            model="gemini-3.6-flash",
        )
        generator.generate.return_value = empty_answer

        pipeline = MultimodalRAGPipeline(
            retriever=retriever,
            generator=generator,
            logger=logger,
        )

        result = pipeline.query("What is foo?")

        # Generator should have been called with empty context
        generator.generate.assert_called_once()
        call_args = generator.generate.call_args
        self.assertEqual(len(call_args.kwargs["context"].sources), 0)

        # Result should reflect empty retrieval
        self.assertEqual(len(result.retrieval_results), 0)
        self.assertEqual(len(result.grounded_context.sources), 0)

    # Test 4: Retriever fails
    def test_retriever_failure_raises_pipeline_error(self) -> None:
        """Test that retriever failure raises PipelineError."""
        retriever = self._mock_retriever()
        retriever.retrieve.side_effect = Exception("Retrieval failed")

        pipeline = MultimodalRAGPipeline(retriever=retriever)
        with self.assertRaises(PipelineError) as ctx:
            pipeline.query("What is multi-head attention?")
        self.assertIn("Retrieval failed", str(ctx.exception))

    # Test 5: Generator fails
    def test_generator_failure_raises_pipeline_error(self) -> None:
        """Test that generator failure raises PipelineError."""
        results = self._sample_retrieval_results()
        retriever = self._mock_retriever(results)
        generator = self._mock_generator()
        generator.generate.side_effect = Exception("Generation failed")

        pipeline = MultimodalRAGPipeline(
            retriever=retriever,
            generator=generator,
        )
        with self.assertRaises(PipelineError) as ctx:
            pipeline.query("What is multi-head attention?")
        self.assertIn("Answer generation failed", str(ctx.exception))

    # Test 6: Grounding checks included
    def test_grounding_checks_included(self) -> None:
        """Test that grounding checks are included in result."""
        results = self._sample_retrieval_results()
        answer = self._sample_answer()

        retriever = self._mock_retriever(results)
        generator = self._mock_generator()
        generator.generate.return_value = answer
        logger = RunLogger(runs_dir=self.runs_dir)

        pipeline = MultimodalRAGPipeline(
            retriever=retriever,
            generator=generator,
            logger=logger,
        )

        result = pipeline.query("What is multi-head attention?")

        # Verify grounding checks
        self.assertIsNotNone(result.grounding_checks)
        self.assertIsInstance(result.grounding_checks, GroundednessCheckResult)
        self.assertIn("non_empty_answer", result.grounding_checks.checks)

    # Test 7: Run is persisted
    def test_run_persisted(self) -> None:
        """Test that completed runs are saved."""
        results = self._sample_retrieval_results()
        answer = self._sample_answer()

        retriever = self._mock_retriever(results)
        generator = self._mock_generator()
        generator.generate.return_value = answer
        logger = RunLogger(runs_dir=self.runs_dir)

        pipeline = MultimodalRAGPipeline(
            retriever=retriever,
            generator=generator,
            logger=logger,
        )

        result = pipeline.query("What is multi-head attention?")

        # Verify saved path
        self.assertIsNotNone(result.saved_path)
        saved_path = Path(result.saved_path)
        self.assertTrue(saved_path.exists())

        # Verify content
        saved_data = json.loads(saved_path.read_text())
        self.assertEqual(saved_data["query"], "What is multi-head attention?")
        self.assertEqual(len(saved_data["retrieval_results"]), 2)

    # Test 8: Each run gets unique ID
    def test_unique_run_ids(self) -> None:
        """Test that each run gets a unique ID."""
        results = self._sample_retrieval_results()
        answer = self._sample_answer()

        retriever = self._mock_retriever(results)
        generator = self._mock_generator()
        generator.generate.return_value = answer
        logger = RunLogger(runs_dir=self.runs_dir)

        pipeline = MultimodalRAGPipeline(
            retriever=retriever,
            generator=generator,
            logger=logger,
        )

        result1 = pipeline.query("Query 1?")
        result2 = pipeline.query("Query 2?")

        self.assertNotEqual(result1.run_id, result2.run_id)

    # Test 9: Pipeline does not rebuild vector store
    def test_pipeline_uses_existing_vector_store(self) -> None:
        """Test that pipeline loads existing vector store once."""
        results = self._sample_retrieval_results()
        answer = self._sample_answer()

        retriever = self._mock_retriever(results)
        generator = self._mock_generator()
        generator.generate.return_value = answer
        logger = RunLogger(runs_dir=self.runs_dir)

        pipeline = MultimodalRAGPipeline(
            retriever=retriever,
            generator=generator,
            logger=logger,
        )

        # Execute two queries
        pipeline.query("Query 1?")
        pipeline.query("Query 2?")

        # Verify retriever was called twice (not recreated)
        self.assertEqual(retriever.retrieve.call_count, 2)
        # Verify same retriever object used
        self.assertIs(pipeline.retriever, retriever)

    # Test 10: API keys not in saved logs
    def test_no_api_keys_in_saved_logs(self) -> None:
        """Test that API keys are not persisted in saved runs."""
        results = self._sample_retrieval_results()
        answer = self._sample_answer()

        retriever = self._mock_retriever(results)
        generator = self._mock_generator()
        generator.generate.return_value = answer
        logger = RunLogger(runs_dir=self.runs_dir)

        pipeline = MultimodalRAGPipeline(
            retriever=retriever,
            generator=generator,
            logger=logger,
        )

        result = pipeline.query("What is multi-head attention?")

        # Load saved run
        saved_data = json.loads(Path(result.saved_path).read_text())

        # Verify no API keys or sensitive data
        saved_str = json.dumps(saved_data)
        self.assertNotIn("GEMINI_API_KEY", saved_str)
        self.assertNotIn("api_key", saved_str.lower())
        self.assertNotIn("apikey", saved_str.lower())

        # Verify safe data is present
        self.assertIn("query", saved_data)
        self.assertIn("retrieval_results", saved_data)
        self.assertIn("answer", saved_data)
        self.assertIn("grounding_checks", saved_data)


class TestRunLogger(unittest.TestCase):
    """Unit tests for RunLogger persistence."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.runs_dir = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        """Clean up temporary files."""
        self.temp_dir.cleanup()

    def test_save_and_load_run(self) -> None:
        """Test saving and loading a run."""
        logger = RunLogger(runs_dir=self.runs_dir)

        # Create a sample result
        result = RAGResult(
            run_id="20260810_085406_a81f",
            timestamp=datetime.now(timezone.utc),
            query="What is attention?",
            retrieval_results=[],
            retrieval_top_k=5,
            grounded_context=GroundedContext(
                query="What is attention?",
                sources=[],
                formatted_context="No context",
                source_count=0,
            ),
            answer=GroundedAnswer(
                query="What is attention?",
                answer="Insufficient context.",
                sources=[],
                model="gemini-3.6-flash",
            ),
            grounding_checks=GroundednessCheckResult(),
            model="gemini-3.6-flash",
            retrieval_model="gemini-embedding-001",
        )

        # Save
        path = logger.save_run(result)
        self.assertTrue(Path(path).exists())

        # Load
        loaded = logger.load_run("20260810_085406_a81f")
        self.assertEqual(loaded.query, result.query)
        self.assertEqual(loaded.run_id, result.run_id)


if __name__ == "__main__":
    unittest.main()
