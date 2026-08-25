"""Unit tests for retrieval result and logging schemas."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.retrieval_schema import RetrievalLog, RetrievalLogRecord, RetrievalResult


class RetrievalSchemaTest(unittest.TestCase):
    def test_retrieval_result_accepts_expected_fields(self) -> None:
        result = RetrievalResult(
            rank=1,
            score=0.875,
            chunk_id="table-2-0",
            content="Table content",
            content_type="table",
            page=8,
            source="1706.03762v7.pdf",
            section="6 Results",
            subsection="",
            caption="Table 2: BLEU scores",
            metadata={"rows": [["Transformer", "28.4"]]},
        )

        self.assertEqual(result.rank, 1)
        self.assertEqual(result.score, 0.875)
        self.assertEqual(result.content_type, "table")
        self.assertEqual(result.caption, "Table 2: BLEU scores")

    def test_retrieval_log_record_serializes_to_jsonl(self) -> None:
        result = RetrievalResult(
            rank=1,
            score=0.9,
            chunk_id="figure-1-0",
            content="Figure content",
            content_type="figure",
            page=3,
            source="1706.03762v7.pdf",
            section="3 Model Architecture",
            subsection="",
            caption="Transformer architecture",
            metadata={"image_path": "fig.png"},
        )
        record = RetrievalLogRecord(
            timestamp="2026-08-10T00:00:00+00:00",
            query="Describe the architecture",
            top_k=5,
            content_type_filter=None,
            min_score=None,
            results=[result],
        )

        payload = json.loads(record.to_jsonl())

        self.assertEqual(payload["query"], "Describe the architecture")
        self.assertEqual(payload["results"][0]["chunk_id"], "figure-1-0")
        self.assertEqual(payload["results"][0]["score"], 0.9)

    def test_retrieval_log_appends_jsonl(self) -> None:
        result = RetrievalResult(
            rank=1,
            score=0.8,
            chunk_id="text-1-0",
            content="Text content",
            content_type="text",
            page=1,
            source="1706.03762v7.pdf",
            section="Abstract",
            metadata={},
        )
        record = RetrievalLogRecord(
            timestamp="2026-08-10T00:00:00+00:00",
            query="What is attention?",
            top_k=3,
            content_type_filter="text",
            min_score=0.5,
            results=[result],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = RetrievalLog.daily_path(Path(tmpdir))
            with RetrievalLog(path) as log:
                log.append(record)

            lines = path.read_text(encoding="utf-8").strip().splitlines()

        self.assertEqual(len(lines), 1)
        payload = json.loads(lines[0])
        self.assertEqual(payload["content_type_filter"], "text")
        self.assertEqual(payload["results"][0]["chunk_id"], "text-1-0")


if __name__ == "__main__":
    unittest.main()
