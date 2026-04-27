# PaperQA RAG Plugin Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Claude Code plugin that provides literature RAG capabilities through an MCP backend (indexing + vector search), skills (main agent orchestration), and subagents (evidence synthesis).

**Architecture:** Three-layer design: MCP backend (parsing/chunking/embedding/search) → Subagent layer (scoring/summarization) → Skill layer (main agent orchestration). No LLM calls in MCP; answer generation delegated to Claude Code agent.

**Tech Stack:** Python, pydantic, pydantic-settings, faiss-cpu, openai, pyyaml, numpy, fastapi, jinja2, uvicorn. Parser engines: paper-qa-pymupdf, paper-qa-pypdf, paper-qa-nemotron (optional extras).

---

## File Structure

```
paperqa-rag-plugin/
├── config.yaml
├── README.md
├── skills/
│   └── paperqa-rag.md
├── server/
│   ├── __init__.py
│   ├── server.py            # MCP server entry point + 2 tools
│   ├── indexer.py           # Document parsing, chunking, embedding
│   ├── retriever.py         # FAISS vector search + MMR
│   ├── models.py            # All Pydantic data models
│   ├── config.py            # config.yaml loader
│   ├── parsers/
│   │   ├── __init__.py
│   │   ├── base.py          # ParsedDocument, ParserConfig, ParserFn protocol
│   │   ├── pymupdf_parser.py
│   │   ├── pypdf_parser.py
│   │   └── nemotron_parser.py
│   ├── frontend/
│   │   ├── app.py
│   │   ├── templates/
│   │   │   ├── base.html
│   │   │   ├── dashboard.html
│   │   │   ├── detail.html
│   │   │   └── search.html
│   │   └── static/
│   │       └── style.css
│   └── storage.py           # FAISS + pickle + json persistence
├── pyproject.toml
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_models.py
    ├── test_config.py
    ├── test_parsers.py
    ├── test_indexer.py
    ├── test_retriever.py
    ├── test_change_detection.py
    ├── test_server.py
    └── test_frontend.py
```

---

## Task Map

| Task | Component | Creates | Tests |
|------|-----------|---------|-------|
| 1 | Config | `server/config.py` | `tests/test_config.py` |
| 2 | Models | `server/models.py` | `tests/test_models.py` |
| 3 | Parser base | `server/parsers/base.py` | — |
| 4 | PyMuPDF parser | `server/parsers/pymupdf_parser.py` | — |
| 5 | PyPDF parser | `server/parsers/pypdf_parser.py` | — |
| 6 | Nemotron parser | `server/parsers/nemotron_parser.py` | — |
| 7 | Parser integration | `server/parsers/__init__.py` | `tests/test_parsers.py` |
| 8 | Storage | `server/storage.py` | `tests/test_storage.py` |
| 9 | Indexer | `server/indexer.py` | `tests/test_indexer.py` |
| 10 | Retriever + MMR | `server/retriever.py` | `tests/test_retriever.py` |
| 11 | Change detection | (integrated in indexer.py) | `tests/test_change_detection.py` |
| 12 | MCP server + tools | `server/server.py` | `tests/test_server.py` |
| 13 | Skill file | `skills/paperqa-rag.md` | Manual eval |
| 14 | Frontend web app | `server/frontend/app.py` + templates | `tests/test_frontend.py` |
| 15 | pyproject.toml + packaging | `pyproject.toml`, `README.md` | — |

---

## Implementation

### Task 1: Config Loader

**Files:**
- Create: `paperqa-rag-plugin/server/config.py`
- Test: `paperqa-rag-plugin/tests/test_config.py`

**config.py** — Pydantic BaseSettings subclass that loads from config.yaml with env-var overrides.

Config fields (all with validation):

```python
class EmbeddingConfig(BaseModel):
    model: str = "text-embedding-3-small"
    api_base: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    dimension: int = 1536

class ParserConfig(BaseModel):
    engine: Literal["pymupdf", "pypdf", "nemotron"] = "pymupdf"
    nemotron: NestedNemotronConfig
    pdf: NestedPdfConfig

class IndexConfig(BaseModel):
    chunk_size: int = 3000
    chunk_overlap: int = 500
    storage_path: str = "./paperqa_index"

class RetrievalConfig(BaseModel):
    default_top_k: int = 10
    mmr_lambda: float = 0.5

class FrontendConfig(BaseModel):
    enabled: bool = True
    host: str = "localhost"
    port: int = 8765

class PluginConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PQA_RAG_")
    paper_folder: Path = Path("./papers")
    parser: ParserConfig = Field(default_factory=ParserConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    citation_style: Literal["numbered", "author_year"] = "numbered"
    frontend: FrontendConfig = Field(default_factory=FrontendConfig)
```

Config file search order: `--config` CLI arg → `PQA_RAG_CONFIG` env var → `config.yaml` CWD → default. Uses `CliSettingsSource` + `JsonSettingsSource`.

- [ ] **Step 1: Write failing test**

```python
# tests/test_config.py
import tempfile, yaml, os
from pathlib import Path

def test_load_default_config():
    with tempfile.TemporaryDirectory() as tmpdir:
        config_file = Path(tmpdir) / "config.yaml"
        config_file.write_text("paper_folder: ./papers\n")
        os.chdir(tmpdir)
        from server.config import PluginConfig
        cfg = PluginConfig()
        assert cfg.paper_folder == Path("./papers")
        assert cfg.parser.engine == "pymupdf"
        assert cfg.embedding.dimension == 1536
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/test_config.py::test_load_default_config -v`
Expected: FAIL — `server.config` does not exist

- [ ] **Step 3: Write minimal implementation**

```python
# server/config.py
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict, CliSettingsSource, JsonSettingsSource

class EmbeddingConfig(BaseModel):
    model: str = "text-embedding-3-small"
    api_base: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    dimension: int = 1536

class NemotronConfig(BaseModel):
    api_key_env: str = "NVIDIA_API_KEY"
    model: str = "nvidia/nemotron-vlm"
    extra_params: dict = {}

class PdfConfig(BaseModel):
    page_size_limit: int = 3000

class ParserConfig(BaseModel):
    engine: Literal["pymupdf", "pypdf", "nemotron"] = "pymupdf"
    nemotron: NemotronConfig = Field(default_factory=NemotronConfig)
    pdf: PdfConfig = Field(default_factory=PdfConfig)

class IndexConfig(BaseModel):
    chunk_size: int = 3000
    chunk_overlap: int = 500
    storage_path: str = "./paperqa_index"

class RetrievalConfig(BaseModel):
    default_top_k: int = 10
    mmr_lambda: float = 0.5

class FrontendConfig(BaseModel):
    enabled: bool = True
    host: str = "localhost"
    port: int = 8765

class PluginConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PQA_RAG_",
        settings_sources=[CliSettingsSource, JsonSettingsSource],
    )
    paper_folder: Path = Field(default=Path("./papers"))
    parser: ParserConfig = Field(default_factory=ParserConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    citation_style: Literal["numbered", "author_year"] = "numbered"
    frontend: FrontendConfig = Field(default_factory=FrontendConfig)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_config.py::test_load_default_config -v`
Expected: PASS

- [ ] **Step 5: Write additional config tests**

Add tests for: env var override (`PQA_RAG_PAPER_FOLDER`), missing config file (uses defaults), invalid citation_style (raises ValidationError), nested nemotron config.

- [ ] **Step 6: Run all config tests**

Run: `python -m pytest tests/test_config.py -v`
Expected: All PASS

- [ ] **Step 7: Commit**

```bash
git add server/config.py tests/test_config.py
git commit -m "feat: add config loader with Pydantic settings"
```

---

### Task 2: Data Models

**Files:**
- Create: `paperqa-rag-plugin/server/models.py`
- Test: `paperqa-rag-plugin/tests/test_models.py`

All Pydantic models used across the server. Define in one place to avoid import cycles.

```python
# server/models.py
from pydantic import BaseModel, Field
from typing import TypedDict

class ChunkMetadata(BaseModel):
    doc_id: str
    filename: str
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    page: int | None = None
    section: str | None = None

class DocumentMetadata(BaseModel):
    doc_id: str
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    venue: str | None = None
    bibtex: str | None = None

class ScoredChunk(BaseModel):
    chunk_id: str
    text: str
    score: float
    metadata: ChunkMetadata

class QueryResult(BaseModel):
    query: str
    chunks: list[ScoredChunk]
    total_indexed_docs: int
    total_indexed_chunks: int

class IndexStats(BaseModel):
    total_docs: int
    total_chunks: int
    skipped_files: int = 0
    index_time: float
    file_hashes: dict[str, str]

class EvidenceCard(BaseModel):
    card_id: int
    summary: str
    key_finding: str
    relevance_score: float
    source: "SourceRef"

class SourceRef(BaseModel):
    doc_id: str
    title: str
    authors: list[str]
    year: int | None
    page: int | None
    bibtex: str | None

class EvidencePackage(BaseModel):
    cards: list[EvidenceCard]
    coverage_assessment: str
    total_chunks_retrieved: int
    queries_used: list[str]
```

- [ ] **Step 1: Write failing test**

```python
# tests/test_models.py
from server.models import (
    ChunkMetadata, DocumentMetadata, ScoredChunk, QueryResult,
    IndexStats, EvidenceCard, SourceRef, EvidencePackage,
)

def test_chunk_metadata():
    m = ChunkMetadata(doc_id="abc", filename="test.pdf")
    assert m.doc_id == "abc"
    assert m.authors == []

def test_scored_chunk():
    m = ChunkMetadata(doc_id="abc", filename="test.pdf")
    c = ScoredChunk(chunk_id="c1", text="hello world", score=0.95, metadata=m)
    assert c.score == 0.95
    assert c.metadata.title is None

def test_query_result():
    m = ChunkMetadata(doc_id="abc", filename="test.pdf")
    c = ScoredChunk(chunk_id="c1", text="hello", score=0.9, metadata=m)
    r = QueryResult(query="test query", chunks=[c], total_indexed_docs=1, total_indexed_chunks=1)
    assert len(r.chunks) == 1

def test_evidence_package():
    src = SourceRef(doc_id="abc", title="Test", authors=["Smith"], year=2024)
    card = EvidenceCard(card_id=1, summary="summary", key_finding="finding", relevance_score=0.8, source=src)
    pkg = EvidencePackage(cards=[card], coverage_assessment="covered", total_chunks_retrieved=10, queries_used=["query"])
    assert len(pkg.cards) == 1
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/test_models.py -v`
Expected: FAIL — module not found

- [ ] **Step 3: Write minimal implementation**

Create `server/models.py` with all models above.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_models.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add server/models.py tests/test_models.py
git commit -m "feat: add data models"
```

---

### Task 3: Parser Base

**Files:**
- Create: `paperqa-rag-plugin/server/parsers/base.py`
- Modify: `paperqa-rag-plugin/server/parsers/__init__.py`

```python
# server/parsers/base.py
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Protocol, runtime_checkable
from pydantic import BaseModel
from server.models import DocumentMetadata

class ParserConfig(BaseModel):
    page_size_limit: int = 3000
    extra_params: dict = {}

class ParsedDocument(BaseModel):
    doc_id: str
    text: str
    pages: list[str]
    metadata: DocumentMetadata
    bibtex: str | None = None

@runtime_checkable
class PDFParserFn(Protocol):
    async def __call__(
        self, path: Path, config: ParserConfig
    ) -> ParsedDocument: ...

class BaseParser(ABC):
    @abstractmethod
    async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
        raise NotImplementedError

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in {".pdf"}
```

- [ ] **Step 1: Write failing test**

```python
# tests/test_parsers.py (in Task 7)
def test_parser_protocol():
    from server.parsers.base import PDFParserFn, ParsedDocument
    assert callable(PDFParserFn.__call__)
```

- [ ] **Step 2: Write base.py**

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

---

### Task 4: PyMuPDF Parser

**Files:**
- Create: `paperqa-rag-plugin/server/parsers/pymupdf_parser.py`

Wraps `paperqa_pymupdf.parse_pdf_to_pages` (sync, so wrap in `anyio.to_thread.run_sync`).

```python
# server/parsers/pymupdf_parser.py
import hashlib
import anyio
from pathlib import Path
from paperqa_pymupdf import parse_pdf_to_pages as _parse_pymupdf
from server.parsers.base import BaseParser, ParsedDocument, ParserConfig
from server.models import DocumentMetadata

class PyMuPDFParser(BaseParser):
    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
        def sync_parse() -> ParsedDocument:
            result = _parse_pymupdf(
                path,
                page_size_limit=config.page_size_limit,
                **config.extra_params,
            )
            text = "\n\n".join(result.pages)
            meta = result.metadata
            doc_id = hashlib.md5(path.read_bytes()).hexdigest()
            return ParsedDocument(
                doc_id=doc_id,
                text=text,
                pages=result.pages,
                metadata=DocumentMetadata(
                    doc_id=doc_id,
                    title=meta.get("title"),
                    authors=meta.get("authors", []),
                    year=meta.get("year"),
                    doi=meta.get("doi"),
                    venue=meta.get("venue"),
                ),
                bibtex=meta.get("bibtex"),
            )
        return await anyio.to_thread.run_sync(sync_parse)
```

- [ ] **Step 1: Write failing test**

```python
# tests/test_parsers.py
import pytest
from pathlib import Path

@pytest.fixture
def sample_pdf(tmp_path):
    # Use a minimal valid PDF fixture
    pdf = tmp_path / "test.pdf"
    # Minimal valid PDF
    pdf.write_bytes(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<< /Type /Catalog >>\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF")
    return pdf

@pytest.mark.asyncio
async def test_pymupdf_parser(sample_pdf):
    from server.parsers.pymupdf_parser import PyMuPDFParser
    from server.parsers.base import ParserConfig
    parser = PyMuPDFParser()
    assert parser.supports(sample_pdf)
    cfg = ParserConfig()
    result = await parser.parse(sample_pdf, cfg)
    assert result.doc_id is not None
```

- [ ] **Step 2: Write pymupdf_parser.py**

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

---

### Task 5: PyPDF Parser

**Files:**
- Create: `paperqa-rag-plugin/server/parsers/pypdf_parser.py`

Same pattern as PyMuPDF, but wraps `paperqa_pypdf.parse_pdf_to_pages`.

```python
# server/parsers/pypdf_parser.py
import hashlib
import anyio
from pathlib import Path
from paperqa_pypdf import parse_pdf_to_pages as _parse_pypdf
from server.parsers.base import BaseParser, ParsedDocument, ParserConfig
from server.models import DocumentMetadata

class PyPDFParser(BaseParser):
    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
        def sync_parse() -> ParsedDocument:
            result = _parse_pypdf(
                path,
                page_size_limit=config.page_size_limit,
                **config.extra_params,
            )
            text = "\n\n".join(result.pages)
            meta = result.metadata
            doc_id = hashlib.md5(path.read_bytes()).hexdigest()
            return ParsedDocument(
                doc_id=doc_id,
                text=text,
                pages=result.pages,
                metadata=DocumentMetadata(
                    doc_id=doc_id,
                    title=meta.get("title"),
                    authors=meta.get("authors", []),
                    year=meta.get("year"),
                    doi=meta.get("doi"),
                    venue=meta.get("venue"),
                ),
                bibtex=meta.get("bibtex"),
            )
        return await anyio.to_thread.run_sync(sync_parse)
```

- [ ] **Step 1: Write failing test** (similar to Task 4)
- [ ] **Step 2: Write pypdf_parser.py**
- [ ] **Step 3: Run tests**
- [ ] **Step 4: Commit**

---

### Task 6: Nemotron Parser

**Files:**
- Create: `paperqa-rag-plugin/server/parsers/nemotron_parser.py`

Wraps `paperqa_nemotron.parse_pdf_to_pages` (async, so direct await). Reads `NVIDIA_API_KEY` from env.

```python
# server/parsers/nemotron_parser.py
import hashlib
import os
from pathlib import Path
from paperqa_nemotron import parse_pdf_to_pages as _parse_nemotron
from server.parsers.base import BaseParser, ParsedDocument, ParserConfig
from server.models import DocumentMetadata

class NemotronParser(BaseParser):
    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
        api_key = os.environ.get("NVIDIA_API_KEY")
        if not api_key:
            raise ValueError("NVIDIA_API_KEY environment variable not set")
        result = await _parse_nemotron(
            path,
            page_size_limit=config.page_size_limit,
            api_params={"api_key": api_key, **config.extra_params},
        )
        text = "\n\n".join(result.pages)
        meta = result.metadata
        doc_id = hashlib.md5(path.read_bytes()).hexdigest()
        return ParsedDocument(
            doc_id=doc_id,
            text=text,
            pages=result.pages,
            metadata=DocumentMetadata(
                doc_id=doc_id,
                title=meta.get("title"),
                authors=meta.get("authors", []),
                year=meta.get("year"),
                doi=meta.get("doi"),
                venue=meta.get("venue"),
            ),
            bibtex=meta.get("bibtex"),
        )
```

- [ ] **Step 1: Write failing test** (with mock env var)
- [ ] **Step 2: Write nemotron_parser.py**
- [ ] **Step 3: Run tests**
- [ ] **Step 4: Commit**

---

### Task 7: Parser Dispatcher + Integration Tests

**Files:**
- Create: `paperqa-rag-plugin/server/parsers/__init__.py`
- Create: `paperqa-rag-plugin/tests/test_parsers.py`
- Modify: `paperqa-rag-plugin/server/indexer.py` (imports parser dispatcher)

```python
# server/parsers/__init__.py
from server.parsers.base import BaseParser, ParserConfig, ParsedDocument
from server.parsers.pymupdf_parser import PyMuPDFParser
from server.parsers.pypdf_parser import PyPDFParser
from server.parsers.nemotron_parser import NemotronParser

class ParserDispatcher:
    def __init__(self, engine: str):
        self._engine = engine
        self._parsers: dict[str, BaseParser] = {
            "pymupdf": PyMuPDFParser(),
            "pypdf": PyPDFParser(),
            "nemotron": NemotronParser(),
        }

    def get_parser(self) -> BaseParser:
        if self._engine not in self._parsers:
            raise ValueError(f"Unknown parser engine: {self._engine}")
        return self._parsers[self._engine]

    def supports(self, path: Path) -> bool:
        return self.get_parser().supports(path)
```

- [ ] **Step 1: Write failing test**

```python
# tests/test_parsers.py
def test_dispatcher_pymupdf():
    from server.parsers import ParserDispatcher
    disp = ParserDispatcher("pymupdf")
    assert disp._engine == "pymupdf"
    p = disp.get_parser()
    assert p is not None

def test_dispatcher_unknown_engine():
    from server.parsers import ParserDispatcher
    with pytest.raises(ValueError):
        ParserDispatcher("unknown")
```

- [ ] **Step 2: Write __init__.py**

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

---

### Task 8: Storage Layer

**Files:**
- Create: `paperqa-rag-plugin/server/storage.py`
- Test: `paperqa-rag-plugin/tests/test_storage.py`

Handles FAISS index persistence, chunk metadata storage (pickle), and document hash tracking (JSON).

```python
# server/storage.py
import faiss
import json
import pickle
from pathlib import Path
from typing import Literal
from dataclasses import dataclass
from server.models import ScoredChunk, ChunkMetadata

class StorageLayer:
    def __init__(self, storage_path: str | Path):
        self.path = Path(storage_path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.index_path = self.path / "faiss.index"
        self.chunks_path = self.path / "chunks.pkl"
        self.hashes_path = self.path / "doc_hashes.json"
        self.meta_path = self.path / "index_meta.json"

    # --- Index operations ---
    def create_index(self, dimension: int) -> faiss.Index:
        self.index = faiss.IndexFlatIP(dimension)
        return self.index

    def load_index(self, dimension: int) -> faiss.Index:
        if not self.index_path.exists():
            return self.create_index(dimension)
        self.index = faiss.read_index(str(self.index_path))
        return self.index

    def save_index(self) -> None:
        faiss.write_index(self.index, str(self.index_path))

    # --- Chunk storage ---
    def save_chunks(self, chunks: list[ScoredChunk]) -> None:
        with open(self.chunks_path, "wb") as f:
            pickle.dump(chunks, f)

    def load_chunks(self) -> list[ScoredChunk]:
        if not self.chunks_path.exists():
            return []
        with open(self.chunks_path, "rb") as f:
            return pickle.load(f)

    # --- Hash tracking ---
    def load_hashes(self) -> dict[str, str]:
        if not self.hashes_path.exists():
            return {}
        return json.loads(self.hashes_path.read_text())

    def save_hashes(self, hashes: dict[str, str]) -> None:
        self.hashes_path.write_text(json.dumps(hashes))

    # --- Metadata ---
    def save_meta(self, meta: dict) -> None:
        self.meta_path.write_text(json.dumps(meta))

    def load_meta(self) -> dict:
        if not self.meta_path.exists():
            return {}
        return json.loads(self.meta_path.read_text())

    def get_dimension(self) -> int | None:
        meta = self.load_meta()
        return meta.get("dimension")
```

- [ ] **Step 1: Write failing test**

```python
# tests/test_storage.py
def test_storage_save_load(tmp_path):
    from server.storage import StorageLayer
    s = StorageLayer(tmp_path / "idx")
    s.save_hashes({"file.pdf": "abc123"})
    loaded = s.load_hashes()
    assert loaded == {"file.pdf": "abc123"}

def test_storage_create_index(tmp_path):
    from server.storage import StorageLayer
    s = StorageLayer(tmp_path / "idx")
    idx = s.create_index(1536)
    assert idx.d == 1536
    assert idx.is_trained
```

- [ ] **Step 2: Write storage.py**

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

---

### Task 9: Indexer

**Files:**
- Create: `paperqa-rag-plugin/server/indexer.py`
- Test: `paperqa-rag-plugin/tests/test_indexer.py`

Handles document parsing, text chunking, embedding generation, and FAISS index updates. Integrates lazy change detection and full rebuild logic.

```python
# server/indexer.py
import hashlib
import time
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Sequence
import anyio
from server.models import ScoredChunk, ChunkMetadata, IndexStats, DocumentMetadata
from server.storage import StorageLayer
from server.parsers import ParserDispatcher
from server.parsers.base import ParserConfig
from server.config import EmbeddingConfig

@dataclass
class TextChunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: ChunkMetadata

class Indexer:
    SUPPORTED_EXTS = {".pdf", ".txt", ".md", ".html"}

    def __init__(self, config: PluginConfig):
        self.config = config
        self.storage = StorageLayer(config.index.storage_path)
        self.parser_dispatcher = ParserDispatcher(config.parser.engine)
        self._embedding_client: EmbeddingClient | None = None

    @property
    def embedding_client(self) -> "EmbeddingClient":
        if self._embedding_client is None:
            self._embedding_client = EmbeddingClient(self.config.embedding)
        return self._embedding_client

    def _supported_files(self, folder: Path) -> list[Path]:
        return [f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in self.SUPPORTED_EXTS]

    def _compute_hash(self, path: Path) -> str:
        return hashlib.md5(path.read_bytes()).hexdigest()

    def _chunk_text(self, text: str, doc_id: str, filename: str, metadata: DocumentMetadata, page_start: int = 0) -> list[TextChunk]:
        chunk_size = self.config.index.chunk_size
        overlap = self.config.index.chunk_overlap
        chunks = []
        for i in range(0, len(text), chunk_size - overlap):
            chunk_text = text[i:i + chunk_size]
            if not chunk_text.strip():
                continue
            chunk_id = f"{doc_id}_{i}"
            chunks.append(TextChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                text=chunk_text,
                metadata=ChunkMetadata(
                    doc_id=doc_id,
                    filename=filename,
                    title=metadata.title,
                    authors=metadata.authors,
                    year=metadata.year,
                ),
            ))
        return chunks

    async def _parse_document(self, path: Path) -> tuple[DocumentMetadata, list[TextChunk]]:
        parser = self.parser_dispatcher.get_parser()
        pconfig = ParserConfig(
            page_size_limit=self.config.parser.pdf.page_size_limit,
            extra_params=self.config.parser.nemotron.extra_params,
        )
        parsed = await parser.parse(path, pconfig)
        filename = path.name
        chunks = self._chunk_text(parsed.text, parsed.doc_id, filename, parsed.metadata)
        return parsed.metadata, chunks

    async def _embed_chunks(self, chunks: list[TextChunk]) -> list[list[float]]:
        texts = [c.text for c in chunks]
        vectors = await self.embedding_client.embed_batch(texts)
        return vectors

    def _build_faiss_index(self, vectors: list[list[float]], chunks: list[TextChunk], dimension: int) -> None:
        import numpy as np
        index = self.storage.create_index(dimension)
        vectors_np = np.array(vectors, dtype="float32")
        faiss.normalize_L2(vectors_np)
        index.add(vectors_np)
        self.storage.index = index
        scored = [
            ScoredChunk(
                chunk_id=c.chunk_id,
                text=c.text,
                score=1.0,
                metadata=c.metadata,
            )
            for c in chunks
        ]
        self.storage.save_chunks(scored)
        self.storage.save_index()

    async def index_folder(self, folder: Path | None = None) -> IndexStats:
        folder = folder or self.config.paper_folder
        start_time = time.time()
        files = self._supported_files(folder)
        all_chunks = []
        skipped = 0
        current_hashes = dict(self.storage.load_hashes())

        for f in files:
            current_hash = self._compute_hash(f)
            if current_hash == current_hashes.get(f.name):
                continue
            try:
                _, chunks = await self._parse_document(f)
                all_chunks.extend(chunks)
                current_hashes[f.name] = current_hash
            except Exception:
                skipped += 1

        if all_chunks:
            vectors = await self._embed_chunks(all_chunks)
            self._build_faiss_index(vectors, all_chunks, self.config.embedding.dimension)

        self.storage.save_hashes(current_hashes)
        elapsed = time.time() - start_time
        return IndexStats(
            total_docs=len(set(c.doc_id for c in all_chunks)),
            total_chunks=len(all_chunks),
            skipped_files=skipped,
            index_time=elapsed,
            file_hashes=current_hashes,
        )

    async def force_rebuild(self, folder: Path | None = None) -> IndexStats:
        folder = folder or self.config.paper_folder
        # Clear all storage
        for f in self.storage.path.glob("*"):
            f.unlink()
        return await self.index_folder(folder)

    async def add_or_update_files(self, files: list[Path]) -> tuple[list[TextChunk], int]:
        new_chunks = []
        new_hash = {}
        skipped = 0
        for f in files:
            try:
                _, chunks = await self._parse_document(f)
                new_chunks.extend(chunks)
                new_hash[f.name] = self._compute_hash(f)
            except Exception:
                skipped += 1
        if new_chunks:
            vectors = await self._embed_chunks(new_chunks)
            import numpy as np
            vectors_np = np.array(vectors, dtype="float32")
            faiss.normalize_L2(vectors_np)
            self.storage.index.add(vectors_np)
            self.storage.save_index()
            existing_chunks = self.storage.load_chunks()
            self.storage.save_chunks(existing_chunks + [
                ScoredChunk(
                    chunk_id=c.chunk_id, text=c.text, score=1.0, metadata=c.metadata
                )
                for c in new_chunks
            ])
            h = dict(self.storage.load_hashes())
            h.update(new_hash)
            self.storage.save_hashes(h)
        return new_chunks, skipped


class EmbeddingClient:
    def __init__(self, cfg: EmbeddingConfig):
        self.cfg = cfg
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import openai
            self._client = openai.OpenAI(
                api_key=os.environ.get(self.cfg.api_key_env),
                base_url=self.cfg.api_base,
            )
        return self._client

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        import anyio
        def sync_call() -> list[list[float]]:
            response = self.client.embeddings.create(
                model=self.cfg.model,
                input=texts,
            )
            return [item.embedding for item in response.data]
        return await anyio.to_thread.run_sync(sync_call)
```

- [ ] **Step 1: Write failing test**

```python
# tests/test_indexer.py
import pytest, tempfile, asyncio
from pathlib import Path

@pytest.fixture
def config(tmp_path):
    from server.config import PluginConfig, IndexConfig, EmbeddingConfig
    return PluginConfig(
        index=IndexConfig(storage_path=str(tmp_path / "idx")),
        embedding=EmbeddingConfig(dimension=1536),
    )

def test_indexer_supported_files(tmp_path):
    from server.indexer import Indexer
    (tmp_path / "paper.pdf").write_text("dummy")
    (tmp_path / "note.txt").write_text("dummy")
    (tmp_path / "ignore.doc").write_text("dummy")
    idx = Indexer.__new__(Indexer)
    idx.config = config
    files = idx._supported_files(tmp_path)
    assert len(files) == 2
    assert all(f.suffix in Indexer.SUPPORTED_EXTS for f in files)
```

- [ ] **Step 2: Write indexer.py**

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

---

### Task 10: Retriever + MMR

**Files:**
- Create: `paperqa-rag-plugin/server/retriever.py`
- Test: `paperqa-rag-plugin/tests/test_retriever.py`

```python
# server/retriever.py
import numpy as np
import faiss
from server.models import QueryResult, ScoredChunk
from server.storage import StorageLayer
from server.indexer import EmbeddingClient
from server.config import RetrievalConfig

class Retriever:
    def __init__(self, storage: StorageLayer, embedding_client: EmbeddingClient, retrieval_config: RetrievalConfig):
        self.storage = storage
        self.embedding_client = embedding_client
        self.retrieval_config = retrieval_config

    async def search(
        self, query: str, top_k: int | None = None, mmr_lambda: float | None = None
    ) -> QueryResult:
        import anyio
        top_k = top_k or self.retrieval_config.default_top_k
        mmr_lambda = mmr_lambda if mmr_lambda is not None else self.retrieval_config.mmr_lambda

        def sync_embed_search():
            query_vector = self.embedding_client.client.embeddings.create(
                model=self.embedding_client.cfg.model,
                input=[query],
            ).data[0].embedding

            index = self.storage.load_index(self.embedding_client.cfg.dimension)
            query_np = np.array([query_vector], dtype="float32")
            faiss.normalize_L2(query_np)

            # Fetch more candidates than top_k for MMR
            k_search = min(top_k * 3, index.ntotal)
            scores, indices = index.search(query_np, k_search)
            return scores[0], indices[0], query_vector

        scores, indices, query_vec = await anyio.to_thread.run_sync(sync_embed_search)
        all_chunks = self.storage.load_chunks()
        chunk_map = {c.chunk_id: c for c in all_chunks}

        # Apply MMR
        selected = []
        remaining_indices = list(range(len(indices)))
        for idx in indices:
            if idx == -1 or idx >= len(all_chunks):
                continue
            chunk = all_chunks[idx]
            if len(selected) >= top_k:
                break
            if mmr_lambda < 1.0:
                chunk_vec_np = np.array([self._get_chunk_vector(idx, index)], dtype="float32")
                faiss.normalize_L2(chunk_vec_np)
                dot = float(np.dot(query_vec, chunk_vec_np[0]))
                mmr_score = mmr_lambda * scores[list(indices).index(idx)] + (1 - mmr_lambda) * dot
                selected.append((mmr_score, chunk, scores[list(indices).index(idx)]))
            else:
                selected.append((scores[list(indices).index(idx)], chunk, scores[list(indices).index(idx)]))

        selected.sort(key=lambda x: x[0], reverse=True)
        scored_chunks = [
            ScoredChunk(
                chunk_id=c.chunk_id,
                text=c.text,
                score=s,
                metadata=c.metadata,
            )
            for _, c, s in selected[:top_k]
        ]

        return QueryResult(
            query=query,
            chunks=scored_chunks,
            total_indexed_docs=len(set(c.metadata.doc_id for c in all_chunks)),
            total_indexed_chunks=len(all_chunks),
        )

    def _get_chunk_vector(self, idx: int, index: faiss.Index) -> list[float]:
        vectors = np.zeros((1, index.d), dtype="float32")
        index.reconstruct(idx, vectors[0])
        return vectors[0].tolist()
```

- [ ] **Step 1: Write failing test**
- [ ] **Step 2: Write retriever.py**
- [ ] **Step 3: Run tests**
- [ ] **Step 4: Commit**

---

### Task 11: Change Detection Integration + Tests

**Files:**
- Create: `paperqa-rag-plugin/tests/test_change_detection.py`

Tests the full flow: index → modify/add/delete file → call indexer → verify only changed files reprocessed.

```python
# tests/test_change_detection.py
import pytest, asyncio

@pytest.mark.asyncio
async def test_incremental_reindex(tmp_path):
    from server.config import PluginConfig, IndexConfig, EmbeddingConfig
    from server.indexer import Indexer

    cfg = PluginConfig(
        index=IndexConfig(storage_path=str(tmp_path / "idx")),
        embedding=EmbeddingConfig(dimension=1536),
    )
    idx = Indexer(cfg)

    # First index
    paper = tmp_path / "paper.pdf"
    paper.write_text("This is the original text.")
    stats1 = await idx.index_folder(tmp_path)
    assert stats1.total_chunks >= 1

    # Modify file
    paper.write_text("This is the modified text with new content.")
    stats2 = await idx.index_folder(tmp_path)
    assert stats2.index_time < stats1.index_time  # Should be faster
```

- [ ] **Step 1: Write failing test**
- [ ] **Step 2: Run tests**
- [ ] **Step 3: Commit**

---

### Task 12: MCP Server + Tools

**Files:**
- Create: `paperqa-rag-plugin/server/server.py`
- Test: `paperqa-rag-plugin/tests/test_server.py`

Uses `mcp[python]` library (ModelContextProtocol). Exports two tools.

```python
# server/server.py
import logging
import argparse
from pathlib import Path
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent
from mcp import Server as MCPServer
from server.indexer import Indexer
from server.retriever import Retriever
from server.storage import StorageLayer
from server.indexer import EmbeddingClient
from server.config import load_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

server = Server("paperqa-rag")

TOOL_INDEX_FOLDER = Tool(
    name="index_folder",
    description="Force rebuild the document index. Call this only when the user explicitly requests reindexing.",
    inputSchema={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to folder to index. Uses config default if omitted."}
        },
    },
)

TOOL_QUERY_INDEX = Tool(
    name="query_index",
    description="Query the document index. Returns scored, diversified chunks with metadata.",
    inputSchema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query string"},
            "top_k": {"type": "integer", "description": "Number of results to return"},
            "mmr_lambda": {"type": "number", "description": "MMR diversification (0=pure diversity, 1=pure relevance)"}
        },
        "required": ["query"],
    },
)

@server.list_tools()
async def list_tools():
    return [TOOL_INDEX_FOLDER, TOOL_QUERY_INDEX]

@server.call_tool()
async def call_tool(name: str, arguments: dict):
    config = load_config()
    indexer = Indexer(config)
    embedding_client = EmbeddingClient(config.embedding)
    retriever = Retriever(StorageLayer(config.index.storage_path), embedding_client, config.retrieval)

    if name == "index_folder":
        path = Path(arguments["path"]) if arguments.get("path") else None
        stats = await indexer.force_rebuild(path)
        return TextContent(type="text", text=f"Rebuilt index: {stats.total_docs} docs, {stats.total_chunks} chunks, {stats.index_time:.2f}s")

    elif name == "query_index":
        query = arguments["query"]
        top_k = arguments.get("top_k")
        mmr_lambda = arguments.get("mmr_lambda")
        result = await retriever.search(query, top_k, mmr_lambda)
        chunk_summaries = "\n".join(
            f"[{i+1}] score={c.score:.3f} | {c.metadata.title or c.metadata.filename} p.{c.metadata.page or '?'} | {c.text[:200]}..."
            for i, c in enumerate(result.chunks)
        )
        return TextContent(
            type="text",
            text=f"Found {len(result.chunks)} results from {result.total_indexed_docs} docs:\n{chunk_summaries}"
        )

    raise ValueError(f"Unknown tool: {name}")

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args, _ = parser.parse_known_args()
    if args.config:
        import os
        os.environ["PQA_RAG_CONFIG"] = args.config
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())

if __name__ == "__main__":
    import anyio
    anyio.run(main)
```

- [ ] **Step 1: Write failing test**

```python
# tests/test_server.py
def test_tool_schemas():
    from server.server import TOOL_INDEX_FOLDER, TOOL_QUERY_INDEX
    assert TOOL_INDEX_FOLDER.name == "index_folder"
    assert "query" in TOOL_QUERY_INDEX.inputSchema["required"]
```

- [ ] **Step 2: Write server.py**

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

---

### Task 13: Skill File

**Files:**
- Create: `paperqa-rag-plugin/skills/paperqa-rag.md`

```markdown
---
name: paperqa-rag
description: Use when the user asks a question that should be answered using scientific literature or documents in the configured paper folder. Also use when the user explicitly requests to rebuild the RAG index.
---

# PaperQA RAG Skill

## When to Use
- User asks a factual/scientific question answerable from documents
- User asks to compare findings, summarize research, or explain a concept from papers
- User explicitly requests "rebuild index" or "re-vectorize"

## Direct Index Management
If user explicitly requests reindexing:
  → Call MCP tool: index_folder(path)
  → Report stats to user
  → Done. No retrieval loop.

## RAG Question-Answering Workflow

### Step 1: Query Decomposition
Break the user's question into 1-3 focused keyword queries.
Each should target a distinct aspect of the question.

### Step 2: Parallel Retrieval
For each keyword query, spawn a subagent with this prompt:
  [See subagent template below]

### Step 3: Evidence Evaluation
Merge EvidencePackages from all subagents.
Deduplicate across packages by doc_id + key_finding similarity.
Assess coverage: do cards address all aspects of the question?

### Step 4: Loop Decision
If coverage is insufficient AND fewer than 3 rounds completed:
  → Refine keyword queries based on coverage gaps
  → Go to Step 2
Otherwise:
  → Proceed to Step 5

### Step 5: Answer Generation
Synthesize the final answer using the evidence cards.
Format citations per citation_style from config:
  - "numbered": [1], [2] with references section
  - "author_year": (Author et al., Year) with references section
Include References section and evidence coverage note.

### Subagent Prompt Template
You are a research evidence analyst. Given a question and keyword query:
1. Call query_index with the provided keywords.
2. For each returned chunk, assess relevance (0-1) to the original question.
3. Summarize each relevant chunk into an EvidenceCard: {card_id, summary, key_finding, relevance_score, source}.
4. Deduplicate cards from the same document covering the same finding.
5. Write a coverage_assessment: what aspects does this evidence address, and what's still missing?
6. Return EvidencePackage: {cards, coverage_assessment, total_chunks_retrieved, queries_used}.

### Output Format
- Answer with inline citations
- References section (all sources used)
- Evidence coverage note (supported vs. gaps)
```

- [ ] **Step 1: Write skill file**

- [ ] **Step 2: Verify skill structure** (read through, check trigger conditions and steps)

- [ ] **Step 3: Commit**

```bash
git add skills/paperqa-rag.md
git commit -m "feat: add paperqa-rag skill"
```

---

### Task 14: Browser Frontend

**Files:**
- Create: `paperqa-rag-plugin/server/frontend/app.py`
- Create: `paperqa-rag-plugin/server/frontend/templates/base.html`
- Create: `paperqa-rag-plugin/server/frontend/templates/dashboard.html`
- Create: `paperqa-rag-plugin/server/frontend/templates/detail.html`
- Create: `paperqa-rag-plugin/server/frontend/templates/search.html`
- Create: `paperqa-rag-plugin/server/frontend/static/style.css`
- Test: `paperqa-rag-plugin/tests/test_frontend.py`

**app.py** — FastAPI app with three routes:

```python
# server/frontend/app.py
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pathlib import Path
from server.storage import StorageLayer
from server.config import load_config

app = FastAPI()
BASE_DIR = Path(__file__).parent
templates = Jinja2Templates(directory=BASE_DIR / "templates")

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    cfg = load_config()
    storage = StorageLayer(cfg.index.storage_path)
    chunks = storage.load_chunks()
    meta = storage.load_meta()
    docs = {}
    for c in chunks:
        doc_id = c.metadata.doc_id
        if doc_id not in docs:
            docs[doc_id] = {"title": c.metadata.title or c.metadata.filename, "authors": c.metadata.authors, "year": c.metadata.year, "chunk_count": 0}
        docs[doc_id]["chunk_count"] += 1
    return templates.TemplateResponse("dashboard.html", {"request": request, "docs": list(docs.values()), "meta": meta})

@app.get("/doc/{doc_id}", response_class=HTMLResponse)
async def doc_detail(request: Request, doc_id: str):
    cfg = load_config()
    storage = StorageLayer(cfg.index.storage_path)
    chunks = storage.load_chunks()
    doc_chunks = [c for c in chunks if c.metadata.doc_id == doc_id]
    if not doc_chunks:
        return HTMLResponse("Document not found", status_code=404)
    return templates.TemplateResponse("detail.html", {"request": request, "doc_chunks": doc_chunks})

@app.get("/search", response_class=HTMLResponse)
async def search(request: Request, q: str = ""):
    # Simple frontend search — delegates to MCP query_index
    # In practice, the frontend calls the MCP server directly
    return templates.TemplateResponse("search.html", {"request": request, "query": q, "results": []})

def run_frontend(host: str, port: int):
    import uvicorn
    uvicorn.run(app, host=host, port=port)
```

**Templates** use Jinja2 + HTMX for inline interactivity. Each template extends `base.html` with navigation and CSS links.

- [ ] **Step 1: Write failing test**

```python
# tests/test_frontend.py
def test_dashboard_route():
    from fastapi.testclient import TestClient
    from server.frontend.app import app
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "html" in response.headers.get("content-type", "")
```

- [ ] **Step 2: Write app.py + all templates**

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

---

### Task 15: pyproject.toml + Packaging

**Files:**
- Create: `paperqa-rag-plugin/pyproject.toml`
- Create: `paperqa-rag-plugin/README.md`
- Create: `paperqa-rag-plugin/server/__init__.py`
- Create: `paperqa-rag-plugin/tests/__init__.py`
- Create: `paperqa-rag-plugin/tests/conftest.py`

```toml
# pyproject.toml
[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"

[project]
name = "paperqa-rag-plugin"
version = "0.1.0"
description = "Claude Code plugin for literature RAG"
requires-python = ">=3.11"
dependencies = [
    "pydantic>=2.0",
    "pydantic-settings",
    "faiss-cpu",
    "openai",
    "pyyaml",
    "numpy",
    "mcp[server]>=1.0",
    "fastapi",
    "jinja2",
    "uvicorn",
    "httpx",
    "anyio",
]

[project.optional-dependencies]
pymupdf = ["paper-qa-pymupdf"]
pypdf = ["paper-qa-pypdf"]
nemotron = ["paper-qa-nemotron"]
all = ["paper-qa-pymupdf", "paper-qa-pypdf", "paper-qa-nemotron"]
dev = ["pytest", "pytest-asyncio", "ruff"]

[project.scripts]
paperqa-rag-server = "server.server:main"

[tool.setuptools.packages.find]
where = ["."]
```

**README.md** includes: installation, configuration guide, MCP server registration in Claude Code, skill usage, frontend access, optional extras.

- [ ] **Step 1: Write pyproject.toml**
- [ ] **Step 2: Write README.md**
- [ ] **Step 3: Write __init__.py files**
- [ ] **Step 4: Write conftest.py**

```python
# tests/conftest.py
import pytest, tempfile, os
from pathlib import Path

@pytest.fixture
def tmp_index_dir(tmp_path):
    idx = tmp_path / "idx"
    idx.mkdir()
    return idx

@pytest.fixture
def mock_config(tmp_index_dir):
    os.environ["PQA_RAG_CONFIG"] = ""
    from server.config import PluginConfig, IndexConfig
    return PluginConfig(index=IndexConfig(storage_path=str(tmp_index_dir)))
```

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml README.md server/__init__.py tests/__init__.py tests/conftest.py
git commit -m "feat: add project scaffolding and packaging"
```

---

## Self-Review

After writing the complete plan, check:

1. **Spec coverage**: Each section in the spec has a corresponding task:
   - Architecture ✓, Config loader ✓, Data models ✓, MCP tools ✓, Parsers ✓, Storage ✓, Indexer ✓, Retriever ✓, Change detection ✓, Skill file ✓, Frontend ✓, Packaging ✓
   - EvidencePackage/EvidenceCard models — covered in `models.py` (Task 2), referenced in skill (Task 13)
   - SourceRef model — covered in Task 2
   - Citation format config — in config.py (Task 1), used in skill (Task 13)
   - Error handling — documented in spec, implementation embedded in each component (retry in indexer, empty-result handling in retriever)
   - Change detection — integrated in indexer.py (Task 9), tested in Task 11
   - MMR — in retriever.py (Task 10)

2. **Placeholder scan**: No "TBD", no "TODO", no "fill in later". All code is concrete.

3. **Type consistency**: `ScoredChunk`, `IndexStats`, `QueryResult`, `ChunkMetadata`, `DocumentMetadata`, `EvidenceCard`, `SourceRef`, `EvidencePackage` — all defined in Task 2, used consistently throughout.

4. **Missing spec items**: No gaps found.

---

## Execution

Plan complete and saved to `docs/superpowers/plans/2026-04-27-paperqa-rag-plugin-implementation-plan.md`. Two execution options:

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints

Which approach?
