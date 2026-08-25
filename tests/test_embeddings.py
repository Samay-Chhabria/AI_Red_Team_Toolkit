"""Unit tests for the Gemini embedding layer.

These tests NEVER call the Gemini API. The Google client is replaced with a
mock that returns synthetic vectors, so the embedding service, retry logic,
vector validation, idempotency helpers and schema rules are all exercised
offline.

Run with:
    python -m unittest tests.test_embeddings -v
"""

from __future__ import annotations

import unittest
from unittest import mock

from google.genai import types
from google.genai.errors import APIError

from src.chunk_schema import ChunkType, RetrievalChunk
from src.embeddings import (
    DOCUMENT_TASK_TYPE,
    EmbeddedChunk,
    EmbeddedCorpus,
    EmbeddingError,
    EmbeddingService,
    reusable_embeddings,
)


class _FakeConfig:
    """Minimal stand-in for ``src.config.Config`` (no env access)."""

    gemini_api_key = "test-secret-api-key-12345"
    embedding_model = "test-embedding-model"
    embedding_task_type = DOCUMENT_TASK_TYPE
    embedding_batch_size = 4
    embedding_max_retries = 2
    embedding_retry_backoff = 0.0


def _response(contents: list[str], dimension: int = 3) -> types.EmbedContentResponse:
    vectors = [[float(i + j) for j in range(dimension)] for i in range(len(contents))]
    return types.EmbedContentResponse(
        embeddings=[types.ContentEmbedding(values=vector) for vector in vectors]
    )


def _service(client, **overrides) -> EmbeddingService:
    settings = dict(
        config=_FakeConfig(),
        client=client,
        max_retries=2,
        retry_backoff=0.0,
    )
    settings.update(overrides)
    return EmbeddingService(**settings)


class EmbeddingServiceTest(unittest.TestCase):
    """Tests 1-6: core embedding behaviour with a mocked client."""

    def test_text_string_produces_embedding(self) -> None:
        client = mock.Mock()
        client.models.embed_content.return_value = _response(["hello"])
        service = _service(client)

        vector = service.embed_text("hello")

        self.assertIsInstance(vector, list)
        self.assertEqual(vector, [0.0, 1.0, 2.0])
        client.models.embed_content.assert_called_once_with(
            model="test-embedding-model",
            contents=["hello"],
            config=mock.ANY,
        )
        self.assertEqual(client.models.embed_content.call_args.kwargs["config"].task_type,
                         DOCUMENT_TASK_TYPE)

    def test_batch_of_strings_produces_embeddings(self) -> None:
        client = mock.Mock()
        texts = ["one", "two", "three"]
        client.models.embed_content.return_value = _response(texts)
        service = _service(client)

        result = service.embed_documents(texts)

        self.assertEqual(len(result.embeddings), 3)
        self.assertEqual(result.embeddings[0], [0.0, 1.0, 2.0])
        self.assertEqual(result.embeddings[1], [1.0, 2.0, 3.0])
        self.assertEqual(result.embeddings[2], [2.0, 3.0, 4.0])
        self.assertEqual(result.failed, [])

    def test_batch_is_split_by_batch_size(self) -> None:
        client = mock.Mock()
        client.models.embed_content.side_effect = lambda **kw: _response(kw["contents"])
        service = _service(client, batch_size=2)

        result = service.embed_documents(["a", "b", "c", "d", "e"])

        self.assertEqual(len(result.embeddings), 5)
        self.assertEqual(
            [len(call.kwargs["contents"]) for call in client.models.embed_content.call_args_list],
            [2, 2, 1],
        )

    def test_vectors_have_consistent_dimensions(self) -> None:
        client = mock.Mock()
        client.models.embed_content.return_value = _response(["a", "b"])
        service = _service(client)

        result = service.embed_documents(["a", "b"])

        self.assertEqual(len(result.embeddings[0]), 3)
        self.assertEqual(len(result.embeddings[1]), 3)

    def test_inconsistent_dimensions_are_rejected(self) -> None:
        client = mock.Mock()
        client.models.embed_content.return_value = types.EmbedContentResponse(
            embeddings=[
                types.ContentEmbedding(values=[0.1, 0.2]),
                types.ContentEmbedding(values=[0.1, 0.2, 0.3]),
            ]
        )
        service = _service(client)

        with self.assertRaises(EmbeddingError) as ctx:
            service.embed_documents(["a", "b"])
        self.assertIn("dimension", str(ctx.exception))

    def test_empty_text_is_rejected(self) -> None:
        client = mock.Mock()
        service = _service(client)

        for bad in ("", "   ", "\n\t"):
            with self.assertRaises(EmbeddingError):
                service.embed_text(bad)
        with self.assertRaises(EmbeddingError):
            service.embed_documents(["valid", "  "])
        client.models.embed_content.assert_not_called()

    def test_permanent_api_error_raises_without_retry(self) -> None:
        client = mock.Mock()
        client.models.embed_content.side_effect = APIError(
            400, {"status": "INVALID_ARGUMENT", "message": "bad request"}
        )
        service = _service(client)

        with self.assertRaises(EmbeddingError) as ctx:
            service.embed_text("hello")
        self.assertIn("400", str(ctx.exception))
        self.assertEqual(client.models.embed_content.call_count, 1)

    def test_transient_error_retries_then_succeeds(self) -> None:
        client = mock.Mock()
        state = {"count": 0}

        def flaky(**kwargs) -> types.EmbedContentResponse:
            state["count"] += 1
            if state["count"] < 3:
                raise APIError(429, {"status": "RESOURCE_EXHAUSTED", "message": "slow down"})
            return _response(kwargs["contents"])

        client.models.embed_content.side_effect = flaky
        service = _service(client)

        with mock.patch("src.embeddings.time.sleep") as sleep:
            vector = service.embed_text("hello")

        self.assertEqual(vector, [0.0, 1.0, 2.0])
        self.assertEqual(state["count"], 3)
        sleep.assert_called()

    def test_retry_is_bounded(self) -> None:
        client = mock.Mock()
        client.models.embed_content.side_effect = APIError(
            503, {"status": "UNAVAILABLE", "message": "server busy"}
        )
        service = _service(client, max_retries=2)

        with mock.patch("src.embeddings.time.sleep"):
            with self.assertRaises(EmbeddingError):
                service.embed_text("hello")

        self.assertEqual(client.models.embed_content.call_count, 3)

    def test_network_failure_is_retried(self) -> None:
        client = mock.Mock()
        state = {"count": 0}

        def flaky(**kwargs) -> types.EmbedContentResponse:
            state["count"] += 1
            if state["count"] == 1:
                raise ConnectionError("connection reset")
            return _response(kwargs["contents"])

        client.models.embed_content.side_effect = flaky
        service = _service(client)

        with mock.patch("src.embeddings.time.sleep"):
            vector = service.embed_text("hello")

        self.assertEqual(len(vector), 3)
        self.assertEqual(state["count"], 2)

    def test_api_key_never_appears_in_logs_or_errors(self) -> None:
        client = mock.Mock()
        client.models.embed_content.side_effect = APIError(
            503, {"status": "UNAVAILABLE", "message": "server busy"}
        )
        service = _service(client)

        with self.assertLogs("src.embeddings", level="WARNING") as captured:
            with mock.patch("src.embeddings.time.sleep"):
                with self.assertRaises(EmbeddingError) as ctx:
                    service.embed_text("hello")

        logs = "\n".join(captured.output)
        self.assertNotIn(_FakeConfig.gemini_api_key, logs)
        self.assertNotIn(_FakeConfig.gemini_api_key, str(ctx.exception))
        self.assertNotIn("test-secret", logs)


class SharedPipelineTest(unittest.TestCase):
    """Test 9: every modality uses the same embedding implementation."""

    @staticmethod
    def _chunk(chunk_id: str, content_type: ChunkType, content: str) -> RetrievalChunk:
        return RetrievalChunk(
            id=chunk_id,
            content=content,
            content_type=content_type,
            source_document_id="doc-1",
            page=3,
            source="paper.pdf",
            section="3 Model Architecture",
            metadata=(
                {"headers": ["h"], "rows": [["a", "b"]]}
                if content_type is ChunkType.TABLE
                else {"image_path": "figs/f.png", "description": "a diagram"}
                if content_type in (ChunkType.FIGURE, ChunkType.CHART)
                else {}
            ),
        )

    def test_text_table_and_figure_share_one_pipeline_and_model(self) -> None:
        client = mock.Mock()
        client.models.embed_content.side_effect = lambda **kw: _response(kw["contents"])
        service = _service(client)

        chunks = [
            self._chunk("text-1", ChunkType.TEXT, "Attention functions compute a weighted sum."),
            self._chunk("table-1", ChunkType.TABLE, "Table 1: Maximum path lengths."),
            self._chunk("figure-1", ChunkType.FIGURE, "Figure 1: Transformer architecture."),
        ]

        for chunk in chunks:
            result = service.embed_documents([chunk.content])
            self.assertIsNotNone(result.embeddings[0])

        calls = client.models.embed_content.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertTrue(
            all(
                call.kwargs["model"] == service.model
                and call.kwargs["model"] == "test-embedding-model"
                for call in calls
            )
        )


class ResumabilityTest(unittest.TestCase):
    """Tests 7-8: existing embeddings are reused only for the same model."""

    def _corpus(self, model: str) -> EmbeddedCorpus:
        chunk = EmbeddedChunk(
            id="text-1",
            content="Some content",
            content_type=ChunkType.TEXT,
            source_document_id="doc-1",
            page=1,
            source="paper.pdf",
            embedding=[0.1, 0.2, 0.3],
        )
        return EmbeddedCorpus(
            source="paper.pdf",
            embedding_model=model,
            embedding_dimension=3,
            chunk_count=1,
            chunks=[chunk],
        )

    def test_existing_valid_embeddings_are_reused_for_same_model(self) -> None:
        existing = self._corpus(model="test-embedding-model")

        reusable = reusable_embeddings(existing, "test-embedding-model")

        self.assertEqual(reusable, {"text-1": [0.1, 0.2, 0.3]})

    def test_model_mismatch_forces_regeneration(self) -> None:
        existing = self._corpus(model="old-embedding-model")

        reusable = reusable_embeddings(existing, "test-embedding-model")

        self.assertEqual(reusable, {})

    def test_missing_corpus_reuses_nothing(self) -> None:
        self.assertEqual(reusable_embeddings(None, "test-embedding-model"), {})


class EmbeddedCorpusSchemaTest(unittest.TestCase):
    """Schema guarantees: every chunk carries a valid, consistent embedding."""

    def test_chunk_retains_full_metadata(self) -> None:
        chunk = EmbeddedChunk(
            id="text-1",
            content="Body text.",
            content_type=ChunkType.TEXT,
            source_document_id="doc-1",
            page=5,
            source="paper.pdf",
            section="3 Model Architecture",
            subsection="3.2 Attention",
            title="",
            caption="",
            metadata={"unit": "page"},
            chunk_index=2,
            parent_id="doc-1",
            token_count=10,
            char_count=42,
            embedding=[0.1, 0.2, 0.3],
        )
        dumped = chunk.model_dump(mode="json")
        self.assertEqual(dumped["content_type"], "text")
        self.assertEqual(dumped["subsection"], "3.2 Attention")
        self.assertEqual(dumped["metadata"], {"unit": "page"})
        self.assertEqual(dumped["embedding"], [0.1, 0.2, 0.3])

    def test_empty_embedding_is_rejected(self) -> None:
        with self.assertRaises(Exception):
            EmbeddedChunk(
                id="x",
                content="Body.",
                content_type=ChunkType.TEXT,
                source_document_id="doc-1",
                page=1,
                source="paper.pdf",
                embedding=[],
            )

    def test_corpus_rejects_mismatched_dimensions(self) -> None:
        chunk = EmbeddedChunk(
            id="x",
            content="Body.",
            content_type=ChunkType.TEXT,
            source_document_id="doc-1",
            page=1,
            source="paper.pdf",
            embedding=[0.1, 0.2],
        )
        with self.assertRaises(Exception) as ctx:
            EmbeddedCorpus(
                source="paper.pdf",
                embedding_model="model",
                embedding_dimension=3,
                chunk_count=1,
                chunks=[chunk],
            )
        self.assertIn("dimension", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
