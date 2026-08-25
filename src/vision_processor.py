"""Gemini multimodal understanding of extracted figures and images.

This module feeds every extracted figure image to the Gemini vision model and
produces a structured, retrieval-friendly description:

- ``description``: a few sentences describing what the figure shows
- ``key_concepts``: short concepts or terms visible in the figure
- ``relationships``: relationships between components (when relevant)
- ``visual_type``: a coarse classification (diagram, chart, ...)

The result is persisted as ``data/extracted/metadata/visual_descriptions.json``
by :mod:`scripts.generate_visual_descriptions`.

Only this module (and the script that drives it) talks to the Gemini vision
model. Later stages — the unified document builder, chunking, embeddings and
retrieval — consume ``visual_descriptions.json`` and never call Gemini
themselves.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from google import genai

from src.config import Config, get_config
from src.gemini_client import get_client


class VisualDescriptionError(RuntimeError):
    """Raised when a figure cannot be described by the vision model."""


#: Coarse visual types the model may return. Anything else is coerced to "other".
ALLOWED_VISUAL_TYPES = (
    "architecture_diagram",
    "diagram",
    "attention_visualization",
    "chart",
    "graph",
    "plot",
    "other",
)

_DESCRIPTION_PROMPT = """\
You are analyzing a figure extracted from the research paper "Attention Is All \
You Need" (Vaswani et al., 2017).

The figure caption is:
{caption}

The figure belongs to section: {section}

Write a visual description that will later be embedded and matched against \
natural-language questions. Describe what the figure actually shows, its layout, \
and the semantic content it conveys. Be precise and concrete.

Return STRICT JSON with exactly these keys:
{{
  "description": "2-4 sentence description of the figure (semantic content, layout)",
  "key_concepts": ["3-8 short concepts or terms shown in the figure"],
  "relationships": ["relationships between components, or an empty list"],
  "visual_type": "one of {visual_types}"
}}
Do not include any text outside the JSON object.
"""

#: Transient HTTP statuses that warrant retrying with backoff.
_RETRYABLE_STATUSES = {429, 500, 503}

#: Default retry behaviour for transient API failures.
DEFAULT_MAX_ATTEMPTS = 4
DEFAULT_RETRY_DELAY = 3.0


def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status", None)
    return status in _RETRYABLE_STATUSES


def _image_part(path: Path) -> genai.types.Part:
    if not path.exists():
        raise VisualDescriptionError(f"Image not found: {path}")
    data = path.read_bytes()
    return genai.types.Part.from_bytes(data=data, mime_type="image/png")


def _parse_json_response(raw: str) -> dict[str, Any]:
    """Extract the first JSON object from a model response."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise VisualDescriptionError("Vision model did not return a JSON object.")
    return json.loads(text[start : end + 1])


def _coerce_visual_type(value: Any) -> str:
    if isinstance(value, str):
        cleaned = value.strip().lower().replace(" ", "_")
        for allowed in ALLOWED_VISUAL_TYPES:
            if cleaned == allowed or allowed in cleaned:
                return allowed
    return "other"


def describe_figure(
    figure: dict[str, Any],
    *,
    model: str | None = None,
    config: Config | None = None,
    client: genai.Client | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_delay: float = DEFAULT_RETRY_DELAY,
) -> dict[str, Any]:
    """Describe one figure with the Gemini vision model.

    Args:
        figure: A figure entry from ``extraction.json``.
        model: Optional vision model override. Defaults to the configured
            vision model, falling back to the text generation model.
        config: Optional configuration override (mainly for tests).
        client: Optional pre-built Gemini client.
        max_attempts: Number of tries before giving up on transient errors.
        retry_delay: Base seconds to wait between retries (exponential backoff).

    Returns:
        A structured description dict keyed by the figure id.

    Raises:
        VisualDescriptionError: if the image is missing, the request fails, or
            the response cannot be parsed.
    """
    cfg = config if config is not None else get_config()
    client = client if client is not None else get_client(cfg)
    model_name = model or cfg.vision_model or cfg.text_generation_model

    image_path = Path(figure["image_path"])
    caption = figure.get("caption") or figure.get("number") or ""
    section = figure.get("context", {}).get("section", "")

    prompt = _DESCRIPTION_PROMPT.format(
        caption=caption,
        section=section,
        visual_types=", ".join(ALLOWED_VISUAL_TYPES),
    )

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[prompt, _image_part(image_path)],
            )
            raw = getattr(response, "text", "")
            if not raw or not raw.strip():
                raise VisualDescriptionError(
                    f"Vision model returned an empty response for {figure['id']}."
                )
            break
        except VisualDescriptionError:
            raise
        except Exception as exc:  # noqa: BLE001 - surface transport/API failures
            last_error = exc
            if attempt < max_attempts and _is_retryable(exc):
                time.sleep(retry_delay * (2 ** (attempt - 1)))
                continue
            raise VisualDescriptionError(
                f"Failed to describe {figure['id']}: {exc}"
            ) from exc
    else:
        raise VisualDescriptionError(
            f"Failed to describe {figure['id']}: {last_error}"
        )

    parsed = _parse_json_response(raw)
    description = str(parsed.get("description", "")).strip()
    if not description:
        raise VisualDescriptionError(
            f"Vision model returned no description for {figure['id']}."
        )

    return {
        "figure_id": figure["id"],
        "page": figure.get("page"),
        "number": figure.get("number", ""),
        "caption": caption,
        "image_path": figure.get("image_path", ""),
        "description": description,
        "key_concepts": parsed.get("key_concepts", []),
        "relationships": parsed.get("relationships", []),
        "visual_type": _coerce_visual_type(parsed.get("visual_type")),
    }


def describe_figures(
    figures: list[dict[str, Any]],
    *,
    model: str | None = None,
    config: Config | None = None,
    client: genai.Client | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Describe every figure, collecting per-figure errors.

    Returns:
        A tuple of ``(descriptions, errors)`` where each error is a human
        readable message for one failed figure. Failed figures are omitted
        from ``descriptions``.
    """
    cfg = config if config is not None else get_config()
    client = client if client is not None else get_client(cfg)

    descriptions: list[dict[str, Any]] = []
    errors: list[str] = []
    for figure in figures:
        try:
            descriptions.append(
                describe_figure(figure, model=model, config=cfg, client=client)
            )
        except VisualDescriptionError as exc:
            errors.append(str(exc))
    return descriptions, errors


def build_visual_descriptions_manifest(
    manifest: dict[str, Any],
    descriptions: list[dict[str, Any]],
    *,
    model: str | None = None,
) -> dict[str, Any]:
    """Wrap figure descriptions in the ``visual_descriptions.json`` shape."""
    return {
        "schema_version": 1,
        "source_pdf": manifest.get("source_pdf", ""),
        "source_name": manifest.get("source_name", ""),
        "model": model or "",
        "descriptions": descriptions,
    }
