# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PaperQA2 is an agentic RAG system for scientific literature. It indexes PDFs/text/Office docs, retrieves relevant chunks via embedding search, creates contextual summaries with an LLM, and generates cited answers. The system uses a tool-calling agent (aviary framework) that iteratively searches, gathers evidence, and generates answers.

## Development Setup

Uses `uv` for package management. Python 3.11+.

```bash
uv sync                    # Install all dependencies
pip install -e ".[dev]"    # Alternative: pip editable install
```

Tests require an OpenAI API key in the environment.

## Common Commands

```bash
pytest                                      # Run all tests
pytest -n auto                              # Parallel tests
pytest tests/test_paperqa.py::test_name     # Run single test
pytest --record-mode=once tests/test_x.py   # Record new VCR cassette
pre-commit run --all-files                  # Format + lint + type check
mypy paperqa                               # Type check only
refurb paperqa                             # Refurb lint
pylint src packages                         # Pylint analysis
```

Linters: ruff (formatting + linting), mypy (types), pylint, refurb. Config is in `pyproject.toml`.

## Architecture

### Data Flow

```
User Query → ask()/agent_query() → PaperQAEnvironment
  → PaperSearch tool → Tantivy full-text index → add docs to Docs
  → GatherEvidence tool → NumpyVectorStore (MMR search) → contextual summaries via LLM
  → GenerateAnswer tool → LLM synthesizes cited answer
  → AnswerResponse (answer, context, question)
```

### Core Modules (`src/paperqa/`)

- **`docs.py`** — `Docs` class: manages document collection, handles parsing/chunking/embedding/retrieval. Main orchestrator for document operations.
- **`types.py`** — Data models: `Doc`, `DocDetails`, `Text`, `Context`, `PQASession`, `ParsedText`, `ParsedMedia`.
- **`settings.py`** — Pydantic settings hierarchy: `Settings` > `AgentSettings`, `AnswerSettings`, `ParsingSettings`, `PromptSettings`, `IndexSettings`. Configs loaded from JSON files in `configs/`, CLI args, or env vars.
- **`llms.py`** — `VectorStore` base + `NumpyVectorStore` (cosine similarity, MMR search). Also `HuggingFaceEmbeddingModel`, `SparseEmbeddingModel`, `HybridEmbeddingModel`.
- **`readers.py`** — Document parsing protocols, chunking logic (`chunk_pdf`), PDF/text/HTML/image readers.
- **`core.py`** — LLM utilities: JSON response parsing, context summarization with retry (`_map_fxn_summary`).
- **`prompts.py`** — All prompt templates (summary, QA, citation, enrichment, agent system prompts).

### Agent System (`src/paperqa/agents/`)

- **`__init__.py`** — Entry points: `ask()`, `search_query()`, `build_index()`, CLI `main()`
- **`main.py`** — Agent orchestration: `agent_query()` → `run_agent()` dispatches to fake/aviary/ldp agent types
- **`env.py`** — `PaperQAEnvironment` (aviary `Environment` subclass) manages state and tool loop
- **`tools.py`** — Tool definitions: `PaperSearch`, `GatherEvidence`, `GenerateAnswer`, `Complete`, `Reset`, `ClinicalTrialsSearch`
- **`search.py`** — Tantivy-based full-text search index for paper discovery
- **`models.py`** — Response models: `AnswerResponse`, `AgentStatus`, `SimpleProfiler`

### Metadata Clients (`src/paperqa/clients/`)

`DocMetadataClient` orchestrates parallel queries to Crossref, Semantic Scholar, OpenAlex, Unpaywall, then post-processes with journal quality and retraction checks. `ALL_CLIENTS` includes all providers; `DEFAULT_CLIENTS` is a subset.

### Sub-packages (`packages/`)

Each provides a `parse_pdf_to_pages` function implementing the `PDFParserFn` protocol:

| Package | Parser | Notes |
|---------|--------|-------|
| `paper-qa-pypdf` | PyPDF | Default fallback, optional `[enhanced]` (pdfplumber tables) and `[media]` (screenshots) extras |
| `paper-qa-pymupdf` | PyMuPDF | Default parser (AGPL license) |
| `paper-qa-docling` | Docling v2+ | Model-based parsing for tables/formulas/images |
| `paper-qa-nemotron` | NVIDIA Nemotron VLM | API-based visual parsing |

Main package defaults to `paperqa_pypdf.parse_pdf_to_pages` for `Settings.parsing.parse_pdf`, tries `paperqa_pymupdf` first at runtime.

### Key Entry Points

- **CLI**: `pqa ask "question"`, `pqa index`, `pqa search` — defined in `agents/__init__.py:main()`
- **Python API**: `ask(query, settings)` and `agent_query(query, settings)` for async
- **Direct Docs API**: `Docs().aadd()` → `Docs().aquery()` for manual control

### Async Pattern

The codebase is async-first. Sync methods (`add`, `query`, `get_evidence`) are thin wrappers around async equivalents (`aadd`, `aquery`, `aget_evidence`).

## Testing

- Uses `pytest-recording` with VCR cassettes (YAML in `tests/cassettes/`) to mock HTTP calls
- Cassettes filter out API keys. Keep cassettes under 1MB
- `conftest.py` provides fixtures for agent settings, temp directories, and VCR config
- `record_mode="once"` locally, `"none"` in CI (via `CI` env var)

## Environment Variables

Key env vars for API access: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`, `CROSSREF_API_KEY`. See clients for per-service options (`*_MAILTO`, `*_TIMEOUT`).

`PQA_HOME` controls the paper-qa home directory (default `~/.pqa/`).
