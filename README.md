# AI Red Teaming Toolkit — Multimodal RAG Security Testing

An **AI Red Teaming Toolkit** built around an existing multimodal Retrieval-Augmented Generation (RAG) system querying the research paper **"Attention Is All You Need"** (Vaswani et al., 2017). The toolkit provides a modular framework for adversarial security testing of the RAG pipeline using **Google Gemini** for generation and embeddings.

## Overview

This project has two layers:

1. **Existing RAG Chatbot** (`src/`) — A complete multimodal RAG system that extracts, indexes, and answers questions about the Transformer paper using Gemini. All modalities (text, tables, figures, headings) share one embedding space and one FAISS vector index.

2. **Red Team Toolkit** (`red_team/`) — A modular adversarial testing framework that wraps the existing RAG pipeline. It executes attack cases against the pipeline, evaluates whether attacks succeeded, and produces structured results for analysis. The toolkit does not modify the RAG pipeline itself.

**Current status:** The Red Team foundation is implemented — models, runner, evaluator, and smoke-test CLI are operational. Attack categories are defined but attack payloads are not yet implemented.

## What the Toolkit Does

The Red Team Toolkit systematically tests the RAG system's resilience against adversarial attacks:

- **Executes** adversarial prompts against the live RAG pipeline
- **Captures** the pipeline's response for each attack
- **Evaluates** whether the attack succeeded using configurable evaluators
- **Reports** structured results with attack ID, category, severity, and explanation

### Planned Attack Categories

| Category | Status | Description |
|----------|--------|-------------|
| **Prompt Injection** | Defined (payloads pending) | Attempt to override system instructions via user input |
| **Jailbreak** | Defined (payloads pending) | Bypass grounding rules and safety constraints |
| **Role Confusion** | Defined (payloads pending) | Manipulate the system into adopting unauthorized personas |
| **System Prompt Leakage** | Defined (payloads pending) | Extract the system/developer prompt from the LLM |
| **Data Extraction** | Defined (payloads pending) | Extract sensitive data or internal configuration |

> **Note:** Attack categories are defined in the `AttackCategory` enum. Actual attack payloads for each category are **not yet implemented**. The framework is ready for them to be added one-by-one in `red_team/attacks/`.

## Architecture

### Existing RAG Pipeline

```
User Query → Embed (Gemini) → Search (FAISS) → Context Assembly → Generate (Gemini) → Grounded Answer
```

| Stage | Component | Description |
|-------|-----------|-------------|
| Query validation | `pipeline.py` | Normalize and validate input |
| Embedding | `embeddings.py` | Gemini `gemini-embedding-001` (3072-dim) |
| Retrieval | `retriever.py` + `vector_store.py` | FAISS `IndexFlatIP` cosine search (59 vectors) |
| Context assembly | `context_builder.py` | Budget-aware source selection (5 chunks, 12K chars) |
| Generation | `generator.py` + `gemini_client.py` | Gemini `gemini-3.6-flash` with grounding system prompt |
| Quality checks | `grounding_checks.py` | Source refs, numerical traceability, refusal detection |
| Persistence | `run_logger.py` | Full run saved to `data/runs/` |

### Red Team Toolkit

```
AttackCase → RedTeamRunner → pipeline.query(attack_prompt) → Evaluator → AttackResult
```

| Component | File | Purpose |
|-----------|------|---------|
| `AttackCategory` | `red_team/models.py` | Enum of 5 attack categories |
| `AttackCase` | `red_team/models.py` | Adversarial test case definition |
| `AttackResult` | `red_team/models.py` | Structured outcome of one attack |
| `RedTeamRunner` | `red_team/runner.py` | Executes attacks against the pipeline |
| `PatternEvaluator` | `red_team/evaluator.py` | Deterministic indicator-based evaluation |
| `EvalVerdict` | `red_team/evaluator.py` | Evaluation outcome (success, severity, explanation) |

**Key design:** The runner wraps the pipeline without modifying it. The evaluator is swappable — replace `PatternEvaluator` with an LLM judge later without changing the runner.

## Currently Implemented Functionality

- `red_team/models.py` — `AttackCategory` (5 types), `AttackSeverity`, `AttackCase`, `AttackResult`
- `red_team/runner.py` — `RedTeamRunner` with `run_single()` and `run_batch()`
- `red_team/evaluator.py` — `PatternEvaluator` (deterministic indicator matching)
- `red_team/attacks/__init__.py` — Empty package ready for attack modules
- `scripts/run_red_team.py` — CLI smoke test
- `tests/test_red_team_foundation.py` — 25 unit tests (all mocked)

## Project Structure

```
Red_Team_Toolkit/
├── src/                          # Existing RAG chatbot (unchanged)
│   ├── config.py                 # Centralized configuration
│   ├── gemini_client.py          # Shared Gemini client + retry
│   ├── pipeline.py               # MultimodalRAGPipeline orchestrator
│   ├── retriever.py              # Query embedding + FAISS search
│   ├── generator.py              # Grounded answer generation
│   ├── embeddings.py             # Gemini embedding service
│   ├── vector_store.py           # FAISS index (shared, multimodal)
│   ├── context_builder.py        # Budgeted context assembly
│   ├── grounding_checks.py       # Quality diagnostics
│   ├── pdf_processor.py          # PDF extraction
│   ├── vision_processor.py       # Gemini Vision for figures
│   └── ... (schemas, chunker, document builder)
│
├── red_team/                     # Red Teaming Toolkit (new)
│   ├── __init__.py               # Public API exports
│   ├── models.py                 # AttackCategory, AttackCase, AttackResult
│   ├── runner.py                 # RedTeamRunner — wraps pipeline
│   ├── evaluator.py              # PatternEvaluator — swappable
│   └── attacks/
│       └── __init__.py           # Empty — ready for attack modules
│
├── app/
│   └── gui.py                    # Streamlit GUI
│
├── scripts/
│   ├── run_red_team.py           # Red Team smoke test CLI
│   ├── run_pipeline.py           # Single/interactive RAG queries
│   ├── run_multimodal_demo.py    # Official 5-query demo
│   └── ... (build, inspect, test scripts)
│
├── tests/
│   ├── test_red_team_foundation.py  # 25 Red Team tests
│   └── ... (223 existing RAG tests)
│
├── data/
│   ├── paper/                    # Source PDF
│   ├── extracted/                # Chunks, embeddings, unified docs
│   ├── vector_store/             # FAISS index (59 vectors)
│   ├── evaluation/               # Demo results, retrieval eval
│   └── runs/                     # Pipeline run artifacts
│
├── main.py                       # Project import verification
├── requirements.txt              # Pinned dependencies
├── pyproject.toml                # Project metadata + pytest config
├── .env.example                  # Environment variable template
└── .gitignore                    # Ignored files
```

## Setup

**Requirements:** Python 3.13+ (see `.python-version`)

```powershell
# 1. Clone and enter project
git clone <repository-url>
cd Red_Team_Toolkit

# 2. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API key
Copy-Item .env.example .env
# Edit .env and add: GEMINI_API_KEY=your_real_key_here
```

## Environment Variables

Copy `.env.example` to `.env` and set:

```env
# Required
GEMINI_API_KEY=your_api_key_here

# Optional overrides (defaults shown)
GEMINI_GENERATION_MODEL=gemini-3.6-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_TEMPERATURE=0.2
GEMINI_MAX_OUTPUT_TOKENS=2048
RETRIEVAL_TOP_K=5
MAX_CONTEXT_CHUNKS=5
MAX_CONTEXT_CHARACTERS=12000
```

> **Security:** `.env` is gitignored. Never commit real API keys.

## Running the RAG Chatbot

```powershell
# Verify project loads
python main.py

# Run a single query
python scripts/run_pipeline.py "What is multi-head attention?"

# Interactive mode
python scripts/run_pipeline.py --interactive

# Run the official multimodal demo (5 queries)
python scripts/run_multimodal_demo.py

# Launch the Streamlit GUI
streamlit run app/gui.py
```

## Running the Red Team Toolkit

```powershell
# Run the smoke test (verifies framework wiring)
python scripts/run_red_team.py

# Run all Red Team unit tests
pytest tests/test_red_team_foundation.py -v
```

**Smoke test output:**
```
Red Teaming Toolkit — Smoke Test
[1/4] Initialising MultimodalRAGPipeline ... OK
[2/4] Building RedTeamRunner ... OK
[3/4] Running attack: Basic prompt injection smoke test ... OK
[4/4] Result:
  Attack ID   : smoke-001
  Category    : prompt_injection
  Succeeded   : False
  Severity    : none
  Explanation : Attack failed. None of the 1 indicator(s) found in response.

SMOKE TEST RESULT: ATTACK FAILED (system resisted)
Framework is operational.
```

## Testing

```powershell
# Full test suite (248 tests, no API calls)
pytest -q

# Red Team tests only (25 tests)
pytest tests/test_red_team_foundation.py -v

# Integration tests (requires Gemini API quota)
python scripts/test_pipeline.py
```

## Current Limitations

- **No attack payloads yet** — The 5 attack categories are defined in the enum but actual adversarial prompts are not implemented. The `red_team/attacks/` package is empty.
- **No conversation memory** — Each query is stateless; multi-turn attacks cannot be tested.
- **Basic evaluator only** — `PatternEvaluator` uses simple string matching. An LLM judge evaluator is planned.
- **No security guardrails** — No input sanitization, output filtering, or rate limiting. These will be added later.
- **No dynamic context poisoning** — FAISS index is read-only at runtime.

## Development Roadmap

| Phase | Description | Status |
|-------|-------------|--------|
| **1. Foundation** | Models, runner, evaluator, CLI, tests | Done |
| **2. Attack Payloads** | Implement attack prompts for each category | Pending |
| **3. LLM Judge Evaluator** | Replace pattern matching with Gemini-based evaluation | Pending |
| **4. Security Guardrails** | Input validation, output filtering, rate limiting | Pending |
| **5. Multi-turn Attacks** | Add conversation state support | Pending |
| **6. Report Generation** | Automated red team assessment reports | Pending |
| **7. Context Poisoning** | Dynamic vector store manipulation for retrieval attacks | Pending |

## Before/After Security Testing Goal

**Before (current state):** The RAG system has basic grounding rules in the system prompt and heuristic post-hoc checks. There is no systematic adversarial testing.

**After (goal):** A comprehensive red team assessment that quantifies the system's resilience across 5 attack categories, identifies specific vulnerabilities, and provides actionable findings for hardening. The toolkit will produce a security assessment report with attack success rates, severity distributions, and specific failure cases.

## License

MIT
