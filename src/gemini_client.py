"""Gemini client initialization and lightweight text generation.

This module is the only place (besides :mod:`src.config`) that touches the
Google GenAI SDK. It builds a single reusable :class:`google.genai.Client`
from configuration and exposes a small helper for text generation.

The API key is read from :class:`src.config.Config` and is never hardcoded or
printed. Future pipeline modules (embeddings, vision, generator) should import
from here instead of constructing clients themselves.

Dependency flow:
    .env -> src.config.Config -> this module -> future application modules
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Any

from google import genai
from google.genai.errors import APIError

from src.config import Config, get_config

logger = logging.getLogger(__name__)

#: Status names indicating quota exhaustion / rate limiting (transient).
_TRANSIENT_STATUS_NAMES = frozenset({"RESOURCE_EXHAUSTED", "RATE_LIMIT_EXCEEDED"})

#: Default retry policy for transient generation failures.
_GENERATION_MAX_RETRIES = 5
_GENERATION_RETRY_BACKOFF = 5.0


class GeminiClientError(RuntimeError):
    """Raised when the Gemini client cannot be initialized or used."""


@lru_cache(maxsize=1)
def get_client(config: Config | None = None) -> genai.Client:
    """Return the single, cached Gemini client.

    The client is built from the API key in ``config`` (or the application
    config when ``config`` is ``None``). Reusing one client avoids creating
    unnecessary connections on repeated calls.
    """
    cfg = config if config is not None else get_config()
    try:
        return genai.Client(api_key=cfg.gemini_api_key)
    except Exception as exc:  # noqa: BLE001 - surface init failures clearly
        raise GeminiClientError(
            f"Failed to initialize the Gemini client: {exc}"
        ) from exc


def generate_text(
    prompt: str,
    *,
    model: str | None = None,
    system_instruction: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    config: Config | None = None,
) -> str:
    """Send ``prompt`` to Gemini and return the model's text response.

    Args:
        prompt: The user-facing text to send to the model.
        model: Optional model name override. Defaults to
            ``config.generation_model``.
        system_instruction: Optional system instruction kept separate from the
            user prompt for clearer prompt-injection boundaries.
        temperature: Optional sampling temperature override.
        max_output_tokens: Optional output token limit override.
        config: Optional configuration override (mainly for tests). Defaults
            to the application config.

    Returns:
        The model's response text.

    Raises:
        GeminiClientError: if the request fails (bad key, network/API error,
            non-transient quota/rate-limit error) or the response contains no
            usable text.
    """
    cfg = config if config is not None else get_config()
    client = get_client(cfg)
    model_name = model if model else cfg.generation_model

    request_config = _build_generation_config(
        cfg,
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )

    kwargs: dict[str, Any] = {"model": model_name, "contents": prompt}
    if request_config is not None:
        kwargs["config"] = request_config

    max_retries = _GENERATION_MAX_RETRIES
    backoff = _GENERATION_RETRY_BACKOFF
    attempts = 0
    while True:
        try:
            response = client.models.generate_content(**kwargs)
            return _extract_text(response)
        except APIError as exc:
            if _is_transient(exc):
                attempts += 1
                if attempts > max_retries:
                    raise GeminiClientError(
                        f"Gemini generation failed after {attempts} attempt(s): "
                        f"{_format_api_error(exc)}"
                    ) from exc
                delay = backoff * (2 ** (attempts - 1))
                logger.warning(
                    "Transient Gemini generation failure (attempt %d/%d), "
                    "retrying in %.1fs: %s",
                    attempts,
                    max_retries,
                    delay,
                    _format_api_error(exc),
                )
                time.sleep(delay)
                continue
            raise GeminiClientError(_format_api_error(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - network / transport failures
            raise GeminiClientError(
                f"Gemini request failed ({type(exc).__name__}): {exc}"
            ) from exc


def _is_transient(exc: APIError) -> bool:
    """Return True when an API error is a transient rate/quota failure."""
    code = getattr(exc, "code", None)
    status = getattr(exc, "status", None) or ""
    if code in (429, 500, 502, 503, 504):
        return True
    return status in _TRANSIENT_STATUS_NAMES


def _build_generation_config(
    cfg: Config,
    *,
    system_instruction: str | None,
    temperature: float | None,
    max_output_tokens: int | None,
) -> Any | None:
    """Build a GenerateContentConfig when any generation setting is present."""
    effective_temperature = cfg.gemini_temperature if temperature is None else temperature
    effective_max_tokens = (
        cfg.gemini_max_output_tokens if max_output_tokens is None else max_output_tokens
    )
    if system_instruction is None and temperature is None and max_output_tokens is None:
        # Still apply centralized defaults when no explicit overrides are passed.
        pass

    try:
        from google.genai import types
    except ImportError:
        if system_instruction:
            raise GeminiClientError(
                "System instructions require google-genai types support."
            ) from None
        return None

    config_kwargs: dict[str, Any] = {
        "temperature": effective_temperature,
        "max_output_tokens": effective_max_tokens,
    }
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    return types.GenerateContentConfig(**config_kwargs)


def _format_api_error(exc: APIError) -> str:
    status = getattr(exc, "status", None)
    message = getattr(exc, "message", None) or str(exc)
    if status is not None:
        return f"Gemini API error (HTTP {status}): {message}"
    return f"Gemini API error: {message}"


def _extract_text(response) -> str:
    text = getattr(response, "text", None)
    if text is None or not str(text).strip():
        raise GeminiClientError(
            "Gemini returned an empty or malformed response (no text content)."
        )
    return str(text)
