"""Unit tests for configuration validation.

These tests do NOT call the Gemini API. They only verify that configuration
loads, validates, and exposes settings correctly.

Run with:
    python -m unittest tests.test_config -v
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

from src.config import Config, ConfigError


class ConfigValidationTest(unittest.TestCase):
    """Verify configuration behaviour without any network access."""

    def test_missing_api_key_raises_clear_error(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            with self.assertRaises(ConfigError) as ctx:
                Config()
            self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_whitespace_only_key_is_rejected(self) -> None:
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "   "}, clear=False):
            with self.assertRaises(ConfigError):
                Config()

    def test_present_api_key_is_exposed(self) -> None:
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-123"}, clear=False):
            config = Config()
            self.assertEqual(config.gemini_api_key, "test-key-123")

    def test_text_generation_model_has_default(self) -> None:
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-123"}, clear=False):
            config = Config()
            self.assertIsInstance(config.text_generation_model, str)
            self.assertTrue(config.text_generation_model)

    def test_embedding_model_has_default(self) -> None:
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-123"}, clear=False):
            config = Config()
            self.assertEqual(config.embedding_model, "gemini-embedding-001")
            self.assertEqual(config.embedding_task_type, "RETRIEVAL_DOCUMENT")

    def test_vision_model_defaults_to_none(self) -> None:
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-123"}, clear=False):
            config = Config()
            self.assertIsNone(config.vision_model)

    def test_text_model_env_override(self) -> None:
        env = {
            "GEMINI_API_KEY": "test-key-123",
            "GEMINI_TEXT_MODEL": "my-model",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            config = Config()
            self.assertEqual(config.text_generation_model, "my-model")

    def test_embedding_model_env_override(self) -> None:
        env = {
            "GEMINI_API_KEY": "test-key-123",
            "GEMINI_EMBEDDING_MODEL": "my-embed-model",
            "GEMINI_EMBEDDING_TASK_TYPE": "SEMANTIC_SIMILARITY",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            config = Config()
            self.assertEqual(config.embedding_model, "my-embed-model")
            self.assertEqual(config.embedding_task_type, "SEMANTIC_SIMILARITY")

    def test_embedding_batch_and_retry_defaults(self) -> None:
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-123"}, clear=False):
            config = Config()
            self.assertEqual(config.embedding_batch_size, 32)
            self.assertEqual(config.embedding_max_retries, 3)
            self.assertEqual(config.embedding_retry_backoff, 1.0)


if __name__ == "__main__":
    unittest.main()
