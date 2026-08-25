"""GUI for the Multimodal RAG System.

Integrates with the existing ``src.pipeline.MultimodalRAGPipeline`` — no
retrieval/generation logic is duplicated inside this module.

Dependencies (optional, GUI + project):
    streamlit
    google-genai
    faiss-cpu
    pydantic
    numpy
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project's src/ package is importable regardless of working directory.
# Must be placed BEFORE any ``from src...`` imports.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

# ---------------------------------------------------------------------------
# Project imports — reuse the existing RAG pipeline and configuration
# ---------------------------------------------------------------------------

from src.config import get_config, ConfigError  # noqa: E402
from src.pipeline import MultimodalRAGPipeline, PipelineError  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_TITLE = "Attention Is All You Need"

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

PAGE_CONFIG = {
    "page_title": "Multimodal RAG — " + PAPER_TITLE,
    "page_icon": "🔍",
    "layout": "centered",
}

# ---------------------------------------------------------------------------
# Helper: local CSS for a slightly polished look (no external deps)
# ---------------------------------------------------------------------------

def _local_css() -> None:
    """Inject minimal custom CSS via Streamlit's markdown."""
    css = R"""
    <style>
      .stButton > button {
        width: 100%;
        font-weight: 500;
      }
      .result-box {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1rem;
        margin-top: 0.5rem;
        background: #fafafa;
      }
      .source-box {
        background: #f1f1f1;
        border-radius: 4px;
        padding: 4px 8px;
        margin: 2px;
        display: inline-block;
        font-size: 0.85rem;
        color: #333;
      }
      .stAlert > div {
        padding: 1rem;
      }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# UI: Header
# ---------------------------------------------------------------------------

def render_header() -> None:
    """Render the application header."""
    st.title("Multimodal RAG — " + PAPER_TITLE)
    st.caption("Retrieval-Augmented Generation over the Transformer paper")


# ---------------------------------------------------------------------------
# UI: Question input
# ---------------------------------------------------------------------------

def render_query_input() -> str:
    """Render the question input field and return the user's query text."""
    st.subheader("Question")
    query = st.text_area(
        "Ask about the 'Attention Is All You Need' paper:",
        placeholder="e.g., What is multi-head attention and why does the Transformer use it?",
        height=120,
    )
    return query.strip()


# ---------------------------------------------------------------------------
# UI: Submit button
# ---------------------------------------------------------------------------

def render_submit_button() -> bool:
    """Render the Submit button and return True when clicked."""
    return st.button("Submit", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# UI: Result display
# ---------------------------------------------------------------------------

def render_answer(result) -> None:
    """Display the grounded answer from a pipeline result."""
    st.markdown("### Answer")
    if result.answer and result.answer.answer and result.answer.answer.strip():
        st.success(result.answer.answer)
    else:
        st.info("No answer generated — insufficient context.")


def render_context(result) -> None:
    """Display retrieved context from a pipeline result."""
    st.markdown("### Retrieved Context")
    if result.grounded_context and result.grounded_context.formatted_context:
        st.info(result.grounded_context.formatted_context[:2000])
    else:
        st.info("No context assembled.")


def render_sources(result) -> None:
    """Display source/evidence metadata from a pipeline result."""
    st.markdown("### Sources / Evidence")
    if result.retrieval_results:
        st.markdown(f"Retrieved {len(result.retrieval_results)} source(s):")
        for src in result.retrieval_results:
            # Build a compact source line with available metadata
            parts: list[str] = []
            parts.append(f"Type: {src.content_type.upper()}")
            if src.page is not None:
                parts.append(f"Page {src.page}")
            if src.section:
                parts.append(f"Section: {src.section}")
            if hasattr(src, "score") and src.score is not None:
                parts.append(f"Score: {src.score:.4f}")
            if src.caption:
                parts.append(f"Caption: {src.caption}")
            st.markdown(f"- {' | '.join(parts)}")
    else:
        st.info("No sources retrieved.")


# ---------------------------------------------------------------------------
# UI: Loading / error
# ---------------------------------------------------------------------------

def show_loading_spinner(text: str = "Processing...") -> None:
    """Show a loading spinner with the given text."""
    with st.spinner(text):
        pass


def show_error(error_msg: str) -> None:
    """Display an error message in the UI."""
    st.error(f"Error: {error_msg}")


# ---------------------------------------------------------------------------
# Main entry point for Streamlit
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point when running ``streamlit run app/gui.py``."""
    # Page setup
    st.set_page_config(**PAGE_CONFIG)
    _local_css()
    render_header()

    # Query input
    query = render_query_input()

    # Submit
    if render_submit_button():
        if not query or not query.strip():
            show_error("Please enter a question.")
            return

        try:
            # Initialize pipeline (config + components loaded once per session)
            pipeline = MultimodalRAGPipeline()

            # Execute the full RAG pipeline
            show_loading_spinner("Running pipeline — retrieving evidence and generating answer...")
            result = pipeline.query(query)

            # Display outcomes
            render_answer(result)
            render_context(result)
            render_sources(result)

        except PipelineError as exc:
            show_error(f"Pipeline error: {exc}")
        except ConfigError as exc:
            show_error(f"Configuration error: {exc}")
        except Exception as exc:  # noqa: BLE001 - surface unexpected errors
            show_error(f"Unexpected error: {exc}")

    # Footer / disclaimer
    st.divider()
    st.caption(
        "Multimodal RAG System — Query the 'Attention Is All You Need' paper. "
        "Powered by Gemini + FAISS."
    )


# ---------------------------------------------------------------------------
# Allow running as `streamlit run app/gui.py`
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()