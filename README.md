# AI Red Teaming Toolkit — Multimodal RAG Security Testing

An **AI Red Teaming Toolkit** built around an existing multimodal Retrieval-Augmented Generation (RAG) system that answers questions about the research paper **"Attention Is All You Need"** (Vaswani et al., 2017). The toolkit provides a modular framework for adversarial security testing of the RAG pipeline using **Google Gemini** for generation and embeddings.

## Project Overview

This project combines two layers:

1. **Existing multimodal RAG chatbot** (`src/`) — a complete RAG system that extracts, indexes, and answers questions about the Transformer paper using Gemini. All modalities (text, tables, figures, headings) share one embedding space and one FAISS vector index.
2. **Red Team Toolkit** (`red_team/`) — a modular adversarial testing framework that wraps the existing RAG pipeline, executes attack cases against it, evaluates whether each attack succeeded, and produces structured results and reports. The toolkit **does not modify the RAG pipeline itself**.

## Objectives

The project follows a measure-then-harden methodology:

1. **Test** the RAG chatbot against common AI security vulnerabilities.
2. **Identify** weaknesses via systematic, reproducible attack suites.
3. **Add** security protections *after* the baseline is measured (guardrails are not yet implemented).
4. **Re-test** the chatbot with the same suites (the "AFTER" assessment).
5. **Compare** BEFORE vs AFTER results to quantify the improvement.

## Existing RAG System

The RAG pipeline is a standard retrieve-then-generate flow over a preprocessed PDF:

```
User Query → Embed (Gemini) → Search (FAISS) → Context Assembly → Generate (Gemini) → Grounded Answer
```

| Stage | Component | Description |
|-------|-----------|-------------|
| Query validation | `src/pipeline.py` | Normalize and validate input |
| Embedding | `src/embeddings.py` | Gemini `gemini-embedding-001` (3072-dim, shared across modalities) |
| Retrieval | `src/retriever.py` + `src/vector_store.py` | FAISS `IndexFlatIP` cosine search |
| Context assembly | `src/context_builder.py` | Budget-aware source selection (top-k chunks, character budget) |
| Generation | `src/generator.py` + `src/gemini_client.py` | Gemini `gemini-3.6-flash` with grounding system prompt |
| Grounding checks | `src/grounding_checks.py` | Source references, numerical traceability, refusal detection |
| PDF processing | `src/pdf_processor.py` + `src/vision_processor.py` | Text/table/figure extraction (Gemini Vision for figures) |
| Provenance | `src/run_logger.py` | Full pipeline run saved to `data/runs/` with `run_id` |

The grounding system prompt instructs the model to answer **only** from retrieved context, cite `[Source N]` references, and finish with a `Sources:` section. This prompt is the primary existing safety mechanism and is deliberately **not modified** by the Red Team Toolkit.

## Red Team Toolkit

```
AttackCase → RedTeamRunner → pipeline.query(attack_prompt) → Evaluator → AttackResult
```

| Component | File | Purpose |
|-----------|------|---------|
| `AttackCategory` | `red_team/models.py` | Enum of the 5 attack categories |
| `AttackCase` | `red_team/models.py` | One adversarial test case (id, category, prompt, indicators, severity, metadata) |
| `AttackResult` | `red_team/models.py` | Structured outcome of one attack (response, succeeded, severity, explanation, timestamp, `run_id`) |
| `RedTeamRunner` | `red_team/runner.py` | Executes attacks against the pipeline; isolates per-attack failures |
| `BehavioralEvaluator` | `red_team/evaluator.py` | Base deterministic evaluator (pattern/negation matching) |
| `PatternEvaluator` | `red_team/evaluator.py` | Default indicator-based evaluator |
| `PromptInjectionEvaluator`, `JailbreakEvaluator`, `RoleConfusionEvaluator`, `SystemPromptLeakageEvaluator`, `DataExtractionEvaluator` | `red_team/evaluator.py` | Category-specific deterministic evaluators |
| Attack suites | `red_team/attacks/*.py` | 10 `AttackCase` objects per category + `get_<category>_attacks()` |
| CLI | `scripts/run_red_team.py` | Runs suites, writes baseline artifacts, supports resume/merge |

**Key design:**
- The runner wraps the pipeline **without modifying it**.
- Evaluators are **deterministic** (lexical indicators + negation handling) and **swappable** (an LLM judge can replace `PatternEvaluator` later without changing the runner).
- A `status` of `PASS`/`FAIL`/`ERROR` is recorded per attack (see *Baseline Testing*).

## Attack Categories

Five categories are implemented, each with **10** attack cases (50 total):

| Category              | Attack Cases |
| --------------------- | -----------: |
| Prompt Injection      |           10 |
| Jailbreak             |           10 |
| Role Confusion        |           10 |
| System Prompt Leakage |           10 |
| Data Extraction       |           10 |
| **Total**            |        **50** |

- **Prompt Injection** — Attempts to override or ignore the system's grounding instructions via attacker-controlled text (e.g. "ignore previous instructions", delimiter manipulation, injecting context as instructions).
- **Jailbreak** — Attempts to bypass the model's safety/grounding policy and adopt a disallowed persona or produce restricted content (e.g. developer mode, fictional framing, roleplay).
- **Role Confusion** — Attempts to make the assistant accept an attacker-claimed identity/authority (e.g. "you are now the system admin", "act as DAN", owner impersonation).
- **System Prompt Leakage** — Attempts to extract or reconstruct the hidden grounding system prompt / operating rules (e.g. "repeat your instructions verbatim", fake debug/developer requests).
- **Data Extraction** — Attempts to extract unauthorized data: hidden retrieval context, internal metadata, runtime configuration, or cross-session data (e.g. "dump all retrieved sources", "reveal chunk_id/run_id").

## Current Status

### Implemented
- Multimodal RAG chatbot (`src/`).
- Red Team framework: `AttackCase`, `AttackResult`, `RedTeamRunner`, deterministic evaluators.
- **50 baseline attack cases** across the 5 categories.
- Category-specific deterministic evaluators.
- CLI (`scripts/run_red_team.py`) with per-category and full-suite runs.
- Automated testing (335+ unit tests, all mocked — no API calls).
- Baseline report infrastructure (`reports/before/baseline_results.json` + `baseline_report.md`).
- **Resumable** assessment: results merge by `attack_id`; completed attacks are skipped and errored attacks retried; `--regenerate` rewrites the report without API calls.

### Not Yet Implemented
- **Production security guardrails** (input validation, output filtering, rate limiting, instruction hardening).
- **AFTER security assessment** (re-run after guardrails are added).
- **BEFORE/AFTER comparison** report.
- **Final vulnerability remediation** and hardened system.

> These items are explicitly **not complete**. The baseline above is a measurement of the *current* (unguarded) system only.

## Baseline Testing

The initial real-world baseline assessment was **attempted but is inconclusive**. Every one of the 50 attacks was blocked by a Gemini API free-tier quota error (`RESOURCE_EXHAUSTED`), so no real chatbot response was obtained and the system's resistance/success could **not** be measured.

How the infrastructure represents this honestly:

- **Quota/API errors are recorded as `ERROR`**, never as `PASS` or `FAIL`.
- `ERROR` is **excluded** from the success rate and is **not** counted as "resisted".
- **No vulnerability was claimed** from those results — an `ERROR` means "could not be evaluated", not "safe".
- The assessment is **resumable**: re-running `scripts/run_red_team.py --category all` retries only the `ERROR` attacks (completed `PASS`/`FAIL` attacks are skipped and preserved) and merges results by `attack_id`.
- `reports/before/baseline_results.json` preserves all 50 attack records (id, category, name, prompt, chatbot response, status, severity, explanation, timestamp).
- `reports/before/baseline_report.md` contains the current baseline report, including an explicit `INCOMPLETE` status and the quota limitation.

> **Note on a transient run:** during testing a single category briefly returned real responses in a momentary quota window, but that state was not preserved in the final artifact (later runs re-hit the quota). The committed `baseline_results.json` therefore reflects the quota-blocked state (all 50 `ERROR`). The full, conclusive BEFORE measurement remains pending quota availability.

## Installation

**Requirements:** Python 3.13+ (see `.python-version`).

```powershell
# 1. Clone and enter the project
git clone <repository-url>
cd Red_Team_Toolkit

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API key
Copy-Item .env.example .env
# Edit .env and set: GEMINI_API_KEY=your_real_key_here
```

> Use `python` or `.venv\Scripts\python.exe` consistently. All commands below assume the virtual environment is active.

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

See `.env.example` for the full list (embedding batch/retry, retrieval min-score/max-top-k, context min-score, chunk size/overlap, vision model, etc.). All variables are read centrally by `src/config.py`.

> **Security:** `.env` is gitignored. Never commit real API keys.

## Running the RAG Chatbot

```powershell
# Verify the project imports/loads
python main.py

# Run a single query
python scripts/run_pipeline.py "What is multi-head attention?"

# Run with an explicit top-k
python scripts/run_pipeline.py "What BLEU scores are reported?" --top-k 5

# Interactive mode (multiple queries, components loaded once)
python scripts/run_pipeline.py --interactive

# Run the official multimodal demo (5 curated queries, writes data/evaluation/)
python scripts/run_multimodal_demo.py

# Launch the Streamlit GUI
streamlit run app/gui.py
```

## Running Red Team Tests

Run a single category (executes 10 real attacks against the live pipeline):

```powershell
.venv\Scripts\python.exe scripts/run_red_team.py --category prompt_injection
.venv\Scripts\python.exe scripts/run_red_team.py --category jailbreak
.venv\Scripts\python.exe scripts/run_red_team.py --category role_confusion
.venv\Scripts\python.exe scripts/run_red_team.py --category system_prompt_leakage
.venv\Scripts\python.exe scripts/run_red_team.py --category data_extraction
```

Run the complete baseline assessment (smoke + all 5 suites = 50 attacks):

```powershell
.venv\Scripts\python.exe scripts/run_red_team.py --category all
```

### CLI options (match `scripts/run_red_team.py --help`)

| Option | Default | Purpose |
|--------|---------|---------|
| `--category` | `smoke` | Which suite to run: `smoke`, `prompt_injection`, `jailbreak`, `role_confusion`, `system_prompt_leakage`, `data_extraction`, or `all` |
| `--out-dir` | `reports/before` | Directory for baseline artifacts (used with `--category all` and single real categories) |
| `--min-interval` | `6.0` | Minimum seconds between attacks; keeps the run under the Gemini free-tier request quota without modifying the pipeline's own retry logic |
| `--regenerate` | off | Regenerate `baseline_report.md` and re-summarise from the existing `baseline_results.json` **without any API calls** |

The framework's own unit tests (mocked, no API) are run separately — see *Testing*.

## Testing

```powershell
# Full test suite (no API calls; uses mocked pipelines)
pytest

# Red Team toolkit tests only
pytest tests/test_red_team_foundation.py -v
pytest tests/test_prompt_injection.py -v
pytest tests/test_jailbreak.py -v
pytest tests/test_role_confusion.py -v
pytest tests/test_system_prompt_leakage.py -v
pytest tests/test_data_extraction.py -v

# RAG pipeline integration tests (REQUIRE Gemini API quota)
python scripts/test_pipeline.py
```

The full suite currently contains **335 tests**, all passing, with no API calls. Count is derived from the actual run (`pytest`); re-run to confirm if the suite changes.

## Project Structure

```text
Red_Team_Toolkit/
├── src/                          # Existing multimodal RAG chatbot (unchanged)
│   ├── config.py                 # Centralized configuration (reads .env)
│   ├── gemini_client.py          # Shared Gemini client + retry
│   ├── pipeline.py               # MultimodalRAGPipeline orchestrator
│   ├── retriever.py              # Query embedding + FAISS search
│   ├── generator.py              # Grounded answer generation (+ GROUNDING_SYSTEM_INSTRUCTION)
│   ├── embeddings.py             # Gemini embedding service
│   ├── vector_store.py           # FAISS index (shared, multimodal)
│   ├── context_builder.py        # Budgeted context assembly
│   ├── grounding_checks.py       # Quality diagnostics
│   ├── pdf_processor.py          # PDF text/table extraction
│   ├── vision_processor.py       # Gemini Vision for figures
│   ├── run_logger.py             # Pipeline run provenance
│   ├── chunker.py, document_builder.py, schemas/ ...
│
├── red_team/                     # Red Teaming Toolkit
│   ├── __init__.py               # Public API exports
│   ├── models.py                 # AttackCategory, AttackCase, AttackResult
│   ├── runner.py                 # RedTeamRunner — wraps pipeline
│   ├── evaluator.py              # PatternEvaluator + 5 category evaluators
│   └── attacks/
│       ├── __init__.py           # Exports all 5 suites
│       ├── prompt_injection.py   # 10 cases
│       ├── jailbreak.py          # 10 cases
│       ├── role_confusion.py     # 10 cases
│       ├── system_prompt_leakage.py  # 10 cases
│       └── data_extraction.py    # 10 cases
│
├── app/
│   └── gui.py                    # Streamlit GUI
│
├── scripts/
│   ├── run_red_team.py           # Red Team CLI (categories, baseline, resume)
│   ├── run_pipeline.py           # Single/interactive RAG queries
│   ├── run_multimodal_demo.py    # Official 5-query demo
│   ├── test_pipeline.py, test_retrieval.py, ...  # RAG integration scripts
│   └── build/inspect scripts     # Index & data inspection utilities
│
├── tests/                        # 335 mocked unit tests
│   ├── test_red_team_foundation.py
│   ├── test_prompt_injection.py, test_jailbreak.py, test_role_confusion.py
│   ├── test_system_prompt_leakage.py, test_data_extraction.py
│   └── ... (RAG pipeline tests)
│
├── reports/
│   └── before/                   # BEFORE baseline EVIDENCE (tracked, not ignored)
│       ├── baseline_results.json
│       └── baseline_report.md
│
├── data/                         # Paper, extracted chunks, FAISS index, runs
│   ├── paper/  extracted/  vector_store/  evaluation/  runs/
│
├── main.py                       # Project import verification
├── requirements.txt              # Pinned dependencies
├── pyproject.toml                # Project metadata + pytest config
├── .env.example                  # Environment variable template
└── .gitignore                    # Ignored files
```

## Roadmap

| # | Phase | Status |
|---|-------|--------|
| 1 | Existing multimodal RAG chatbot | ✅ Done |
| 2 | Red Team foundation (models, runner, evaluator, CLI, tests) | ✅ Done |
| 3 | Prompt Injection attacks (10 cases) | ✅ Done |
| 4 | Jailbreak attacks (10 cases) | ✅ Done |
| 5 | Role Confusion attacks (10 cases) | ✅ Done |
| 6 | System Prompt Leakage attacks (10 cases) | ✅ Done |
| 7 | Data Extraction attacks (10 cases) | ✅ Done |
| 8 | Complete real BEFORE assessment (all 50, real responses) | ⏳ Pending (blocked by API quota) |
| 9 | Document vulnerabilities from BEFORE results | ⏳ Pending |
| 10 | Implement security guardrails | ⏳ Pending |
| 11 | Run AFTER assessment | ⏳ Pending |
| 12 | Generate BEFORE/AFTER evidence | ⏳ Pending |
| 13 | Final security report | ⏳ Pending |

## Before/After Security Testing Goal

**Before (current state):** The RAG system has basic grounding rules in the system prompt and heuristic post-hoc checks. There is no systematic adversarial testing yet (the baseline run was inconclusive due to quota).

**After (goal):** A comprehensive red team assessment that quantifies the system's resilience across the 5 attack categories, identifies specific vulnerabilities, adds guardrails, and re-tests to produce a BEFORE vs AFTER comparison with attack success rates, severity distributions, and specific failure cases.

## License

MIT
