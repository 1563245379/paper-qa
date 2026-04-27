# PaperQA RAG Plugin

A Claude Code plugin for literature retrieval-augmented generation (RAG). Index PDFs and text documents, perform vector-based semantic search with MMR diversification, and synthesize cited answers through a subagent-driven evidence pipeline.

## Overview

The plugin provides two MCP tools that Claude Code can call:

- **`index_folder`** -- Rebuild the document index from a folder of papers (PDF, TXT, DOCX).
- **`query_index`** -- Semantic search over the index. Returns scored, diversified text chunks with metadata. Automatically reindexes if source files changed since the last query.

A companion browser UI lets you inspect index status, browse documents, and run test queries.

## Installation

```bash
# Core install (no PDF parser -- use the built-in pypdf fallback)
pip install .

# With PyMuPDF parser (recommended for best quality)
pip install ".[pymupdf]"

# With all optional parsers
pip install ".[all]"

# Development dependencies
pip install ".[dev]"
```

### Optional Parser Extras

| Extra | Package | Notes |
|-------|---------|-------|
| `[pymupdf]` | paper-qa-pymupdf | Best quality; AGPL license |
| `[pypdf]` | paper-qa-pypdf | Fallback; Apache-2.0 |
| `[nemotron]` | paper-qa-nemotron | NVIDIA VLM-based visual parsing |
| `[all]` | All of the above | Everything |

## Configuration

The plugin reads settings from `config.yaml` using this search order:

1. Explicit `--config` CLI argument
2. `PQA_RAG_CONFIG` environment variable
3. `config.yaml` in the current working directory
4. `server/config.yaml` next to the package
5. Built-in defaults (no file needed)

### config.yaml Options

```yaml
# Folder containing papers to index
paper_folder: "./papers"

# Parser selection and settings
parser:
  engine: "pymupdf"          # "pymupdf" | "pypdf" | "nemotron"
  nemotron:
    api_key_env: "NVIDIA_API_KEY"
    model: "nvidia/nemotron-vlm"
    extra_params: {}          # Arbitrary kwargs passed to the Nemotron client
  pdf:
    page_size_limit: 3000     # Max characters per page before splitting

# Embedding model for vectorisation
embedding:
  model: "text-embedding-3-small"
  api_base: "https://api.openai.com/v1"
  api_key_env: "OPENAI_API_KEY"
  dimension: 1536

# Chunking and index storage
index:
  chunk_size: 3000            # Characters per chunk
  chunk_overlap: 500          # Overlap between consecutive chunks
  storage_path: "./paperqa_index"

# Retrieval strategy
retrieval:
  default_top_k: 10           # Chunks returned per query
  mmr_lambda: 0.5             # 0 = pure diversity, 1 = pure relevance

# Citation format in synthesised answers
citation_style: "numbered"    # "numbered" | "author_year"

# Browser UI
frontend:
  enabled: true
  host: "localhost"
  port: 8765
```

### Environment Variables

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Required for embeddings (and LLM calls) |
| `NVIDIA_API_KEY` | Required if using the Nemotron parser |
| `PQA_RAG_CONFIG` | Path to a custom `config.yaml` |
| `PQA_RAG_PAPER_FOLDER` | Override `paper_folder` via env prefix |

## MCP Server Registration

Add the server to your Claude Code settings (`.claude/settings.json` or global settings):

```json
{
  "mcpServers": {
    "paperqa-rag": {
      "command": "paperqa-rag-server",
      "args": [],
      "env": {
        "OPENAI_API_KEY": "${OPENAI_API_KEY}"
      }
    }
  }
}
```

Alternatively, run directly with Python:

```json
{
  "mcpServers": {
    "paperqa-rag": {
      "command": "python",
      "args": ["-m", "server.server"],
      "cwd": "/path/to/paperqa-rag-plugin"
    }
  }
}
```

## Skill File

The skill at `skills/paperqa-rag.md` is loaded by Claude Code to define when and how the RAG tools should be used. It describes:

- **When to activate** -- user asks a question answerable from the document corpus
- **When NOT to activate** -- general knowledge or unrelated questions
- **RAG workflow** -- query decomposition, parallel retrieval via subagents, evidence evaluation, answer synthesis
- **Citation formatting** -- numbered `[1]` or author-year style

Place the `skills/` directory in your project or reference it in your Claude Code configuration so the skill is automatically loaded.

## Browser Frontend

When `frontend.enabled` is `true` in config, a web UI starts alongside the MCP server.

```bash
# The frontend starts automatically with the server
python -m server.server

# Then open in browser
open http://localhost:8765
```

The UI provides:

- **Dashboard** -- index status, document count, chunk count
- **Search** -- interactive query interface with result display
- **Detail** -- per-document metadata and chunk inspection

Customise the host/port in `config.yaml` under `frontend`.

## Usage Examples

### In Claude Code

```
> What are the main findings about transformer attention mechanisms in my papers?

> Rebuild the index, I added new PDFs to my papers folder.

> Summarize the methodology section across all my documents.

> Compare findings about climate feedback loops between Smith 2023 and Jones 2024.
```

### Programmatic (Python)

```python
import asyncio
from server.config import load_config
from server.indexer import Indexer
from server.retriever import Retriever
from server.storage import StorageLayer

async def main():
    config = load_config()
    storage = StorageLayer(config.index.storage_path)
    from server.indexer import EmbeddingClient
    embedding_client = EmbeddingClient(config.embedding)
    indexer = Indexer(config)
    retriever = Retriever(storage, embedding_client, config.retrieval)

    # Index a folder
    stats = await indexer.force_rebuild()
    print(f"Indexed {stats.total_docs} docs, {stats.total_chunks} chunks")

    # Query
    result = await retriever.search("transformer attention")
    for chunk in result.chunks:
        print(f"[{chunk.score:.3f}] {chunk.text[:100]}...")

asyncio.run(main())
```

## Dependencies

Core runtime dependencies:

- **pydantic** / **pydantic-settings** -- configuration and data models
- **faiss-cpu** -- vector similarity search
- **openai** -- embedding API client
- **numpy** -- numerical operations
- **mcp[server]** -- Model Context Protocol SDK for Claude Code integration
- **fastapi** / **uvicorn** / **jinja2** -- browser frontend
- **httpx** / **anyio** -- async HTTP and concurrency
- **pyyaml** -- config file parsing

## License

Apache-2.0
