"""Unit tests for the multimodal retriever.

These tests never call Gemini or FAISS directly. The embedding service and
vector store are mocked so query validation, ranking, metadata mapping,
filtering, logging and context formatting can be exercised offline.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src.config import Config
from src.embeddings import EmbeddingError
from src.retrieval_schema import RetrievalResult
from src.retriever import MultimodalRetriever, RetrieverError


@dataclass
class _FakeStore:
    embedding_model: str = "test-embedding-model"
    vector_count: int = 4
    dimension: int = 3

    def __post_init__(self) -> None:
        self.metadata = {
            0: {
                "chunk_id": "text-1",
                "content": "What is attention?",
                "content_type": "text",
                "page": 1,
                "source": "paper.pdf",
                "section": "Abstract",
                "subsection": "",
                "caption": "",
                "metadata": {"unit": "text"},
            },
            1: {
                "chunk_id": "table-1",
                "content": "BLEU scores table",
                "content_type": "table",
                "page": 8,
                "source": "paper.pdf",
                "section": "6 Results",
                "subsection": "",
                "caption": "Table 2: BLEU scores",
                "metadata": {"unit": "table"},
            },
            2: {
                "chunk_id": "figure-1",
                "content": "Transformer architecture figure",
                "content_type": "figure",
                "page": 3,
                "source": "paper.pdf",
                "section": "3 Model Architecture",
                "subsection": "",
                "caption": "Figure 1: Transformer architecture",
                "metadata": {"unit": "figure"},
            },
            3: {
                "chunk_id": "text-dup",
                "content": "Duplicate text",
                "content_type": "text",
                "page": 2,
                "source": "paper.pdf",
                "section": "1 Introduction",
                "subsection": "",
                "caption": "",
                "metadata": {"unit": "dup"},
            },
        }
        self.search_calls: list[tuple[list[float], int]] = []

    def search(self, query_vector, top_k: int = 5):
        self.search_calls.append((list(query_vector), top_k))
        return [
            SimpleNamespace(rank=1, vector_id=0, score=0.96),
            SimpleNamespace(rank=2, vector_id=1, score=0.92),
            SimpleNamespace(rank=3, vector_id=2, score=0.88),
            SimpleNamespace(rank=4, vector_id=3, score=0.72),
            SimpleNamespace(rank=5, vector_id=3, score=0.60),
        ]


class _FakeConfig:
    gemini_api_key = "test-secret-api-key-12345"
    embedding_model = "test-embedding-model"
    retrieval_top_k = 3
    retrieval_min_score = None
    retrieval_max_top_k = 10


class RetrieverTest(unittest.TestCase):
    def _make_retriever(self, store: _FakeStore | None = None, *, log_dir: Path | None = None):
        fake_store = store or _FakeStore()
        embedding_service = mock.Mock()
        embedding_service.embed_text.return_value = [1.0, 0.0, 0.0]
        with mock.patch("src.retriever.MultimodalVectorStore.load", return_value=fake_store) as load_mock:
            with mock.patch("src.retriever.MultimodalVectorStore.build") as build_mock:
                retriever = MultimodalRetriever(
                    vector_store_dir=Path("data/vector_store"),
                    config=_FakeConfig(),
                    embedding_service=embedding_service,
                    log_dir=log_dir,
                )
        return retriever, embedding_service, load_mock, build_mock, fake_store

    def test_empty_query_is_rejected(self) -> None:
        retriever, _, _, _, _ = self._make_retriever()
        with self.assertRaises(RetrieverError):
            retriever.retrieve("")

    def test_whitespace_query_is_rejected(self) -> None:
        retriever, _, _, _, _ = self._make_retriever()
        with self.assertRaises(RetrieverError):
            retriever.retrieve("   \n\t  ")

    def test_valid_query_calls_embedding_service(self) -> None:
        retriever, embedding_service, _, _, _ = self._make_retriever()

        retriever.retrieve("What is attention?", top_k=2)

        embedding_service.embed_text.assert_called_once_with("What is attention?")

    def test_query_embedding_is_passed_to_vector_store(self) -> None:
        retriever, embedding_service, _, _, store = self._make_retriever()

        retriever.retrieve("What is attention?", top_k=2)

        self.assertEqual(store.search_calls[0][0], [1.0, 0.0, 0.0])
        self.assertEqual(store.search_calls[0][1], store.vector_count)
        embedding_service.embed_text.assert_called_once()

    def test_top_k_is_respected(self) -> None:
        retriever, _, _, _, _ = self._make_retriever()

        results = retriever.retrieve("What is attention?", top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual([result.rank for result in results], [1, 2])

    def test_results_are_ranked_correctly(self) -> None:
        retriever, _, _, _, _ = self._make_retriever()

        results = retriever.retrieve("What is attention?", top_k=3)

        self.assertEqual([result.chunk_id for result in results], ["text-1", "table-1", "figure-1"])
        self.assertEqual([result.rank for result in results], [1, 2, 3])
        self.assertGreater(results[0].score, results[1].score)
        self.assertGreater(results[1].score, results[2].score)

    def test_metadata_is_preserved(self) -> None:
        retriever, _, _, _, _ = self._make_retriever()

        result = retriever.retrieve("What is attention?", top_k=1)[0]

        self.assertEqual(result.source, "paper.pdf")
        self.assertEqual(result.section, "Abstract")
        self.assertEqual(result.content, "What is attention?")
        self.assertEqual(result.metadata, {"unit": "text"})

    def test_duplicate_chunk_ids_are_removed(self) -> None:
        retriever, _, _, _, _ = self._make_retriever()

        results = retriever.retrieve("What is attention?", top_k=5)

        self.assertEqual([result.chunk_id for result in results].count("text-dup"), 1)

    def test_content_type_filtering_works(self) -> None:
        retriever, _, _, _, _ = self._make_retriever()

        results = retriever.retrieve("What are the BLEU scores?", top_k=5, content_type="table")

        self.assertTrue(results)
        self.assertTrue(all(result.content_type == "table" for result in results))

    def test_minimum_similarity_threshold_works(self) -> None:
        retriever, _, _, _, _ = self._make_retriever()

        results = retriever.retrieve("What is attention?", top_k=5, min_score=0.9)

        self.assertTrue(all(result.score >= 0.9 for result in results))
        self.assertEqual([result.chunk_id for result in results], ["text-1", "table-1"])

    def test_context_formatting_separates_sources(self) -> None:
        retriever, _, _, _, _ = self._make_retriever()
        results = retriever.retrieve("What is attention?", top_k=2)

        context = retriever.format_context(results)

        self.assertIn("[Source 1]", context)
        self.assertIn("CONTENT TYPE: TEXT", context)
        self.assertIn("CONTENT TYPE: TABLE", context)
        self.assertIn("Caption: Table 2: BLEU scores", context)

    def test_retriever_uses_existing_vector_store_not_rebuild(self) -> None:
        _, _, load_mock, build_mock, _ = self._make_retriever()

        load_mock.assert_called_once()
        build_mock.assert_not_called()

    def test_no_api_key_is_leaked_into_logs(self) -> None:
        store = _FakeStore()
        embedding_service = mock.Mock()
        embedding_service.embed_text.side_effect = EmbeddingError("temporary failure")
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch("src.retriever.MultimodalVectorStore.load", return_value=store):
                retriever = MultimodalRetriever(
                    vector_store_dir=Path("data/vector_store"),
                    config=_FakeConfig(),
                    embedding_service=embedding_service,
                    log_dir=Path(tmpdir),
                )
                with self.assertRaises(RetrieverError):
                    retriever.retrieve("What is attention?")

            log_files = list(Path(tmpdir).glob("*.jsonl"))
            self.assertFalse(log_files)

    def test_invalid_top_k_is_rejected(self) -> None:
        retriever, _, _, _, _ = self._make_retriever()
        with self.assertRaises(RetrieverError):
            retriever.retrieve("What is attention?", top_k=0)
        with self.assertRaises(RetrieverError):
            retriever.retrieve("What is attention?", top_k=11)


if __name__ == "__main__":
    unittest.main()
