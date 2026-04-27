# PaperQA RAG Plugin — Design Specification

**Date:** 2026-04-27
**Status:** Draft

## Overview

A Claude Code plugin that provides literature RAG (Retrieval-Augmented Generation) capabilities. It extracts and adapts paper-qa's core retrieval logic into standalone MCP tools, uses subagents for evidence synthesis, and employs a skill file to direct the main agent's workflow.

The plugin indexes a local folder of PDFs/text documents, performs embedding-based retrieval via an MCP backend, and generates cited answers through a coordinated main agent → subagent → MCP pipeline.

## Architecture

Three-layer design with strict separation of concerns:

```
┌─────────────────────────────────────────────────┐
│  Skill Layer (paperqa-rag skill)                │
│  Guides the main agent through the RAG loop:    │
│  understand query → keywords → subagent →       │
│  evaluate evidence → continue or answer         │
├─────────────────────────────────────────────────┤
│  Subagent Layer                                 │
│  Spawned per retrieval round. Calls MCP tools,  │
│  scores/ranks/summarizes chunks, returns        │
│  compressed evidence cards to main agent        │
├─────────────────────────────────────────────────┤
│  MCP Backend (paperqa-rag-server)               │
│  Tools: index_folder, query_index               │
│  Parsing → Chunking → Embedding → Vector Store  │
│  OpenAI-compatible embedding API (configurable) │
└─────────────────────────────────────────────────┘
```

The main agent never receives raw retrieved text. All retrieval, scoring, summarization, and ranking happens inside subagents. The main agent is solely responsible for understanding queries, generating keyword queries, dispatching subagents, receiving compressed evidence summaries, deciding whether to continue retrieval, and generating final responses.

## Directory Structure

```
paperqa-rag-plugin/
├── config.yaml              # User-facing configuration
├── README.md                # Plugin documentation
├── skills/
│   └── paperqa-rag.md       # Skill file orchestrating the main agent
├── server/
│   ├── __init__.py
│   ├── server.py            # MCP server entry point
│   ├── indexer.py           # Document parsing, chunking, embedding
│   ├── retriever.py         # Vector search + MMR diversification
│   ├── models.py            # Data models (Chunk, SearchResult, IndexStats)
│   ├── config.py            # config.yaml loader (Pydantic)
│   ├── parsers/
│   │   ├── base.py          # ParsedDocument, parser protocol
│   │   ├── pymupdf_parser.py
│   │   ├── pypdf_parser.py
│   │   └── nemotron_parser.py
│   ├── frontend/
│   │   ├── app.py           # Web app (FastAPI + Jinja2 + HTMX)
│   │   └── templates/
│   │       ├── base.html
│   │       ├── dashboard.html
│   │       ├── detail.html
│   │       └── search.html
│   └── static/
│       └── style.css
├── pyproject.toml
└── tests/
    ├── test_parsers.py
    ├── test_indexer.py
    ├── test_retriever.py
    ├── test_change_detection.py
    ├── test_server.py
    └── test_frontend.py
```

## Configuration

### Config file location

The MCP server looks for `config.yaml` in the following order:
1. Path specified via `--config` CLI argument
2. `PQA_RAG_CONFIG` environment variable
3. `config.yaml` in the current working directory
4. `config.yaml` next to the server package

If no config file is found, the server creates a default one in the CWD on first run.

### config.yaml

```yaml
# Paper folder to index
paper_folder: "./papers"

# Text extraction configuration
parser:
  # Options: "pymupdf", "pypdf", "nemotron"
  engine: "pymupdf"

  # Nemotron (NVIDIA VLM) specific settings
  nemotron:
    api_key_env: "NVIDIA_API_KEY"
    model: "nvidia/nemotron-vlm"
    extra_params: {}

  # PyMuPDF / PyPDF specific settings
  pdf:
    page_size_limit: 3000

# Embedding configuration
embedding:
  model: "text-embedding-3-small"
  api_base: "https://api.openai.com/v1"
  api_key_env: "OPENAI_API_KEY"
  dimension: 1536

# Index configuration
index:
  chunk_size: 3000
  chunk_overlap: 500
  storage_path: "./paperqa_index"

# Retrieval defaults
retrieval:
  default_top_k: 10
  mmr_lambda: 0.5

# Citation format: "numbered" or "author_year"
citation_style: "numbered"

# Frontend configuration
frontend:
  enabled: true
  host: "localhost"
  port: 8765
```

### Plugin Registration

User adds to Claude Code settings:

```json
{
  "mcpServers": {
    "paperqa-rag": {
      "command": "python",
      "args": ["-m", "paperqa_rag_server", "--config", "/path/to/config.yaml"],
      "cwd": "/path/to/paperqa-rag-plugin"
    }
  }
}
```

The skill file `skills/paperqa-rag.md` is loaded from the plugin's skill directory.

## Data Models

```python
class ChunkMetadata(BaseModel):
    doc_id: str           # unique document identifier
    filename: str         # source filename
    title: str | None     # extracted title
    authors: list[str]    # extracted authors
    year: int | None
    page: int | None
    section: str | None

class ScoredChunk(BaseModel):
    chunk_id: str
    text: str             # the chunk text
    score: float          # similarity score
    metadata: ChunkMetadata

class QueryResult(BaseModel):
    query: str
    chunks: list[ScoredChunk]
    total_indexed_docs: int
    total_indexed_chunks: int

class IndexStats(BaseModel):
    total_docs: int
    total_chunks: int
    skipped_files: int           # unsupported formats skipped during indexing
    index_time: float
    file_hashes: dict[str, str]  # filename → content hash for change detection

class DocumentMetadata(BaseModel):
    doc_id: str
    title: str | None
    authors: list[str]
    year: int | None
    doi: str | None
    venue: str | None            # journal or conference name
    bibtex: str | None
```

## MCP Tools

### `index_folder(path: str | None) -> IndexStats`

Called by the main agent only when the user explicitly requests reindexing (e.g., "rebuild the RAG index"). Does NOT involve retrieval-generation tasks.

- If `path` is provided, indexes that folder. If omitted, uses `paper_folder` from config.
- Force full re-parse of all files.
- Re-chunk, re-embed everything.
- Rebuild FAISS index from scratch.
- Returns `IndexStats`.

### `query_index(query: str, top_k: int | None, mmr_lambda: float | None) -> QueryResult`

Called by subagents during the RAG retrieval loop.

**Lazy change detection** — on each invocation:
1. Check folder for file changes via hash comparison against stored hashes.
2. If changes detected: parse new/modified files, chunk, embed, update FAISS index and stored hashes. Log auto-indexed count.
3. Perform vector search: embed the query string, search FAISS for top candidates.
4. Apply MMR (Maximal Marginal Relevance) diversification to re-rank results, balancing relevance and diversity.
5. Return `QueryResult` with scored, diversified chunks and metadata.

Uses defaults from config if `top_k` or `mmr_lambda` are omitted.

### Tool Responsibility Summary

| Tool | Caller | Trigger | Behavior |
|------|--------|---------|----------|
| `index_folder` | Main agent | User explicitly requests reindex | Force full rebuild |
| `query_index` | Subagent | Part of RAG retrieval loop | Auto-detect changes → reindex if needed → search |

## Index Persistence

```
paperqa_index/
├── faiss.index           # FAISS vector index
├── chunks.pkl            # Serialized chunk text + metadata
├── doc_hashes.json       # {filename: content_hash} for change detection
└── index_meta.json       # index timestamp, stats
```

## Parser Engine

Dispatches to one of three engines based on `parser.engine` config:

| Engine | Source | Notes |
|--------|--------|-------|
| `pymupdf` | paper-qa-pymupdf | Default. Fast, handles most PDFs well. AGPL license. |
| `pypdf` | paper-qa-pypdf | Fallback. Pure Python, optional enhanced/media extras. |
| `nemotron` | paper-qa-nemotron | NVIDIA VLM-based. Best for complex layouts (tables, formulas). Requires NVIDIA API key. |

Common interface:

```python
class ParsedDocument(BaseModel):
    doc_id: str
    text: str
    pages: list[str]
    metadata: DocumentMetadata  # title, authors, year, etc.
    bibtex: str | None

async def parse_pdf(path: Path, config: ParserConfig) -> ParsedDocument
```

## Browser Frontend

A lightweight HTML UI served by the MCP server on a local port, for browsing and managing indexed documents.

**Tech stack:** FastAPI + Jinja2 templates + HTMX. No JavaScript build step. Bundled with the plugin.

**Routes:**

| Route | Purpose |
|-------|---------|
| `/` | Dashboard — list all indexed documents with title, authors, year, chunk count |
| `/doc/{doc_id}` | Document detail — full extracted text (by page), BibTeX entry, editable metadata |
| `/search?q=...` | Simple search — query the index and view matching chunks with scores |

**Features:**
- View extracted text per page for any indexed document
- View and edit BibTeX citation data (saves back to index metadata)
- Search the index and view scored results
- See index statistics (total docs, chunks, last index time)

## Subagent Architecture

### RAG Pipeline

```
User question
    │
    ▼
Main agent: decompose query into 1-3 keyword queries
    │
    ▼
Spawn subagent (per keyword query, in parallel)
    │
    ├─ Subagent calls MCP: query_index(query, top_k, mmr_lambda)
    │   (MCP handles auto-indexing internally if needed)
    ├─ Subagent scores/ranks chunks by relevance to original question
    ├─ Subagent deduplicates across sources
    ├─ Subagent summarizes each chunk into an evidence card
    └─ Returns: EvidencePackage
    │
    ▼
Main agent: evaluate evidence quality
    │
    ├── Insufficient → refine keywords, spawn next round of subagents
    │
    └── Sufficient → generate final cited answer
```

### Evidence Package (subagent output)

The subagent returns a compressed, structured package — the main agent never sees raw chunks:

```python
class EvidenceCard(BaseModel):
    card_id: int
    summary: str           # 1-3 sentence summary of the chunk's relevance
    key_finding: str       # single sentence distillation
    relevance_score: float # 0-1, subagent's assessed relevance
    source: SourceRef      # citation metadata

class SourceRef(BaseModel):
    doc_id: str
    title: str
    authors: list[str]
    year: int | None
    page: int | None
    bibtex: str | None

class EvidencePackage(BaseModel):
    cards: list[EvidenceCard]
    coverage_assessment: str  # subagent's note on what's covered vs. missing
    total_chunks_retrieved: int
    queries_used: list[str]
```

### Subagent Prompt Template

The skill instructs the main agent to spawn subagents with this workflow:

1. You are a research evidence analyst. Given a question and keyword query, retrieve and summarize relevant evidence.
2. Call `query_index` with the provided keywords.
3. For each returned chunk, assess relevance (0-1) to the original question.
4. Summarize each relevant chunk into an `EvidenceCard`.
5. Deduplicate cards from the same document covering the same finding.
6. Write a brief `coverage_assessment`: what aspects does this evidence address, and what's still missing?
7. Return the `EvidencePackage` as structured output.

### Loop Termination

The skill instructs the main agent to evaluate after each round:
- **Continue**: if `coverage_assessment` identifies significant gaps AND fewer than 3 rounds completed
- **Answer**: if evidence covers all aspects OR 3 rounds reached

## Skill: paperqa-rag

**Trigger conditions** — activates when:
- User asks a question about a topic that literature in the paper folder could address
- User asks to compare findings, summarize research, or explain a concept from papers
- User explicitly requests index management

**Does NOT activate for:**
- General programming questions
- Questions unrelated to the document corpus
- When the user's question can be confidently answered from general knowledge

**Workflow:**

1. **Index management path** — if user explicitly requests reindexing: call `index_folder(path)`, report stats, done.
2. **Query decomposition** — break user question into 1-3 focused keyword queries.
3. **Parallel retrieval** — spawn subagent per keyword query.
4. **Evidence evaluation** — merge `EvidencePackage`s from all subagents, deduplicate, assess coverage.
5. **Loop decision** — if insufficient coverage and < 3 rounds, refine keywords and go to step 3. Otherwise proceed.
6. **Answer generation** — synthesize answer using evidence cards. Format citations per `citation_style` config. Include References section and evidence coverage note.

## Error Handling

| Scenario | Layer | Behavior |
|----------|-------|----------|
| Embedding API failure | MCP backend | Retry 3x with exponential backoff. If exhausted, return error to subagent → subagent reports to main agent → main agent informs user. |
| Empty paper folder | MCP backend | `query_index` returns empty `QueryResult`. Subagent returns empty `EvidencePackage` with `coverage_assessment: "No documents indexed"`. Main agent informs user. |
| Unsupported file format | MCP backend | Skip file during indexing, log warning. Report skipped count in `IndexStats`. |
| Subagent retrieval returns low relevance | Subagent | Return `EvidencePackage` with low scores. Main agent decides to refine or inform user that literature doesn't cover the topic. |
| Config file missing | MCP backend | Use defaults, log warning. Create default `config.yaml` on first run if none exists. |
| Index corruption | MCP backend | Detect via FAISS load failure. Auto-trigger full rebuild via `index_folder` logic. |

## Testing Strategy

| Layer | Tests | Approach |
|-------|-------|----------|
| Parsers | `test_parsers.py` | Unit tests per engine with sample PDFs. Assert extracted text, metadata, BibTeX. |
| Indexer | `test_indexer.py` | Integration tests: index a folder → verify chunk count, embedding dimensions, hash tracking. |
| Retriever | `test_retriever.py` | Index known docs → query → verify top-K results, MMR diversification, scoring. |
| Change detection | `test_change_detection.py` | Index → modify/add/delete file → query_index → verify only changed files reprocessed. |
| MCP server | `test_server.py` | Test tool schemas, input validation, full index→query round trip. |
| Frontend | `test_frontend.py` | HTTP tests: dashboard loads, doc detail renders, search returns results, BibTeX editing works. |
| Subagent prompt | Manual / eval | Verify evidence card quality with sample queries against a known paper set. |

## Packaging

### Dependencies

```
core: pydantic, pydantic-settings, faiss-cpu, openai, pyyaml, numpy
parsers (optional):
  pymupdf: paper-qa-pymupdf
  pypdf: paper-qa-pypdf
  nemotron: paper-qa-nemotron
frontend: fastapi, jinja2, uvicorn
```

### Optional Extras

```bash
pip install paperqa-rag-plugin[pymupdf]     # default parser
pip install paperqa-rag-plugin[nemotron]    # VLM parser
pip install paperqa-rag-plugin[all]         # everything
```

## TODO (Post-launch)

- Web search integration via skill + subagent pattern (download papers to folder, then standard RAG)
- Zotero library sync
- Additional embedding backends (SentenceTransformers, litellm)
- Multi-folder support
