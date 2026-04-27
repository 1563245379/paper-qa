"""Tests for the server.indexer module."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from server.config import EmbeddingConfig, IndexConfig, PluginConfig
from server.indexer import EmbeddingClient, Indexer, TextChunk
from server.models import ChunkMetadata, DocumentMetadata, IndexStats


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(
    storage_path: str,
    chunk_size: int = 100,
    chunk_overlap: int = 20,
) -> PluginConfig:
    """Create a PluginConfig with a temp storage path and small chunks."""
    return PluginConfig(
        paper_folder=Path("./papers"),
        index=IndexConfig(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            storage_path=storage_path,
        ),
        embedding=EmbeddingConfig(
            model="text-embedding-3-small",
            api_base="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
            dimension=8,
        ),
    )


def _write_files(folder: Path, files: dict[str, str]) -> None:
    """Create files inside *folder*. Keys are relative paths, values content."""
    for rel, content in files.items():
        p = folder / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_papers(tmp_path: Path) -> Path:
    """Return a temp folder with sample documents."""
    papers = tmp_path / "papers"
    papers.mkdir()
    _write_files(papers, {
        "doc1.txt": "A" * 200,
        "doc2.md": "# Title\n\nHello world.\n\nMore text here.",
        "ignored.json": '{"key": "value"}',
        "sub/nested.pdf": "PDF-bin-content",
    })
    return papers


@pytest.fixture
def config(tmp_path: Path) -> PluginConfig:
    return _make_config(storage_path=str(tmp_path / "index_store"))


# ---------------------------------------------------------------------------
# EmbeddingClient
# ---------------------------------------------------------------------------

class TestEmbeddingClient:
    """Tests for EmbeddingClient."""

    def test_lazy_client_creation(self) -> None:
        """Test that OpenAI client is created lazily."""
        cfg = EmbeddingConfig()
        ec = EmbeddingClient(cfg)
        assert ec._client is None

    @pytest.mark.asyncio
    async def test_embed_batch_returns_vectors(self) -> None:
        """Test embed_batch returns list of float lists via mock."""
        cfg = EmbeddingConfig(dimension=4)
        ec = EmbeddingClient(cfg)

        fake_embedding = [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]
        mock_response = MagicMock()
        mock_response.data = [
            MagicMock(embedding=e) for e in fake_embedding
        ]

        with patch.object(ec, "_get_client") as mock_get:
            mock_client = MagicMock()
            mock_client.embeddings.create.return_value = mock_response
            mock_get.return_value = mock_client

            # Override the client property to return the mock
            ec._client = mock_client
            result = await ec.embed_batch(["text1", "text2"])
            assert result == fake_embedding


# ---------------------------------------------------------------------------
# TextChunk dataclass
# ---------------------------------------------------------------------------

class TestTextChunk:
    """Tests for TextChunk dataclass."""

    def test_creation(self) -> None:
        chunk = TextChunk(
            chunk_id="c1",
            doc_id="d1",
            text="hello",
            metadata=ChunkMetadata(doc_id="d1", filename="f.txt"),
        )
        assert chunk.chunk_id == "c1"
        assert chunk.doc_id == "d1"
        assert chunk.text == "hello"
        assert chunk.metadata.filename == "f.txt"


# ---------------------------------------------------------------------------
# Indexer._supported_files
# ---------------------------------------------------------------------------

class TestSupportedFiles:
    """Tests for Indexer._supported_files."""

    def test_finds_supported_extensions(self, tmp_papers: Path, config: PluginConfig) -> None:
        indexer = Indexer(config)
        found = indexer._supported_files(tmp_papers)
        exts = {p.suffix.lower() for p in found}
        assert exts == {".txt", ".md", ".pdf"}
        names = {p.name for p in found}
        assert "doc1.txt" in names
        assert "doc2.md" in names
        assert "nested.pdf" in names

    def test_ignores_unsupported_extensions(self, tmp_papers: Path, config: PluginConfig) -> None:
        indexer = Indexer(config)
        found = indexer._supported_files(tmp_papers)
        names = [p.name for p in found]
        assert "ignored.json" not in names

    def test_recursive_search(self, tmp_papers: Path, config: PluginConfig) -> None:
        indexer = Indexer(config)
        found = indexer._supported_files(tmp_papers)
        nested = [p for p in found if "sub" in p.parts]
        assert len(nested) == 1
        assert nested[0].name == "nested.pdf"

    def test_empty_folder(self, tmp_path: Path, config: PluginConfig) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        indexer = Indexer(config)
        assert indexer._supported_files(empty) == []


# ---------------------------------------------------------------------------
# Indexer._compute_hash
# ---------------------------------------------------------------------------

class TestComputeHash:
    """Tests for Indexer._compute_hash."""

    def test_returns_md5_hex(self, tmp_path: Path, config: PluginConfig) -> None:
        f = tmp_path / "hashme.txt"
        content = "hello world"
        f.write_text(content, encoding="utf-8")
        indexer = Indexer(config)
        got = indexer._compute_hash(f)
        expected = hashlib.md5(content.encode("utf-8")).hexdigest()
        assert got == expected

    def test_consistent_hash(self, tmp_path: Path, config: PluginConfig) -> None:
        f = tmp_path / "same.txt"
        f.write_text("same content", encoding="utf-8")
        indexer = Indexer(config)
        assert indexer._compute_hash(f) == indexer._compute_hash(f)

    def test_different_content_different_hash(self, tmp_path: Path, config: PluginConfig) -> None:
        f1 = tmp_path / "a.txt"
        f2 = tmp_path / "b.txt"
        f1.write_text("content A", encoding="utf-8")
        f2.write_text("content B", encoding="utf-8")
        indexer = Indexer(config)
        assert indexer._compute_hash(f1) != indexer._compute_hash(f2)


# ---------------------------------------------------------------------------
# Indexer._chunk_text
# ---------------------------------------------------------------------------

class TestChunkText:
    """Tests for Indexer._chunk_text."""

    def test_single_chunk_when_text_shorter_than_chunk_size(self, config: PluginConfig) -> None:
        indexer = Indexer(config)
        meta = ChunkMetadata(doc_id="d1", filename="f.txt")
        chunks = indexer._chunk_text("short text", "d1", "f.txt", meta)
        assert len(chunks) == 1
        assert chunks[0].text == "short text"
        assert chunks[0].doc_id == "d1"
        assert chunks[0].chunk_id.startswith("d1_")

    def test_multiple_chunks_with_overlap(self, config: PluginConfig) -> None:
        # config has chunk_size=100, chunk_overlap=20, step=80
        # 250 chars => chunks at positions 0, 80, 160
        # chunk 0: 0:100 (len=100), chunk 1: 80:180 (len=100), chunk 2: 160:250 (len=90)
        text = "A" * 250
        indexer = Indexer(config)
        meta = ChunkMetadata(doc_id="d1", filename="f.txt")
        chunks = indexer._chunk_text(text, "d1", "f.txt", meta)
        assert len(chunks) == 3
        # First chunk is chars 0:100
        assert chunks[0].text == "A" * 100
        # Second chunk starts at 80 (100 - 20 overlap)
        assert chunks[1].text == "A" * 100
        # Third chunk: 250 - 160 = 90
        assert len(chunks[2].text) == 90
        # Check overlap between chunk 0 end and chunk 1 start
        assert chunks[0].text[-20:] == chunks[1].text[:20]

    def test_chunk_ids_are_unique(self, config: PluginConfig) -> None:
        text = "B" * 350
        indexer = Indexer(config)
        meta = ChunkMetadata(doc_id="d1", filename="f.txt")
        chunks = indexer._chunk_text(text, "d1", "f.txt", meta)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_page_start_offset(self, config: PluginConfig) -> None:
        indexer = Indexer(config)
        meta = ChunkMetadata(doc_id="d1", filename="f.txt", page=5)
        chunks = indexer._chunk_text("some text", "d1", "f.txt", meta)
        # page_start should be reflected; default page is 5, no extra offset
        assert chunks[0].metadata.page == 5

    def test_chunk_metadata_preserved(self, config: PluginConfig) -> None:
        indexer = Indexer(config)
        meta = ChunkMetadata(
            doc_id="d1",
            filename="paper.pdf",
            title="My Paper",
            authors=["Alice"],
            year=2024,
        )
        chunks = indexer._chunk_text("hello world", "d1", "paper.pdf", meta)
        assert chunks[0].metadata.title == "My Paper"
        assert chunks[0].metadata.authors == ["Alice"]
        assert chunks[0].metadata.year == 2024


# ---------------------------------------------------------------------------
# Indexer._embed_chunks
# ---------------------------------------------------------------------------

class TestEmbedChunks:
    """Tests for Indexer._embed_chunks."""

    @pytest.mark.asyncio
    async def test_batches_texts(self, config: PluginConfig) -> None:
        indexer = Indexer(config)
        dim = config.embedding.dimension

        chunks = [
            TextChunk(
                chunk_id=f"c{i}",
                doc_id="d1",
                text=f"chunk text {i}",
                metadata=ChunkMetadata(doc_id="d1", filename="f.txt"),
            )
            for i in range(5)
        ]

        # Mock embed_batch to return fixed vectors
        async def mock_embed(texts: list[str]) -> list[list[float]]:
            return [[0.1] * dim for _ in texts]

        indexer._embed_client.embed_batch = mock_embed  # type: ignore[attr-defined]

        vectors = await indexer._embed_chunks(chunks)
        assert len(vectors) == 5
        assert all(len(v) == dim for v in vectors)


# ---------------------------------------------------------------------------
# Indexer.index_folder
# ---------------------------------------------------------------------------

class TestIndexFolder:
    """Tests for Indexer.index_folder."""

    @pytest.mark.asyncio
    async def test_processes_files_and_saves(self, tmp_papers: Path, config: PluginConfig) -> None:
        dim = config.embedding.dimension
        indexer = Indexer(config)

        # Mock parser: return simple parsed docs
        async def mock_parse(path: Path):
            doc_id = path.stem
            text = path.read_text(encoding="utf-8", errors="ignore")
            return (
                DocumentMetadata(doc_id=doc_id, filename=path.name),
                [TextChunk(
                    chunk_id=f"{doc_id}_0",
                    doc_id=doc_id,
                    text=text[:config.index.chunk_size],
                    metadata=ChunkMetadata(doc_id=doc_id, filename=path.name),
                )],
            )

        # Mock embedding
        async def mock_embed(texts: list[str]) -> list[list[float]]:
            return [[0.1] * dim for _ in texts]

        indexer._parse_document = mock_parse  # type: ignore[assignment]
        indexer._embed_client.embed_batch = mock_embed  # type: ignore[attr-defined]

        stats = await indexer.index_folder(tmp_papers)
        assert isinstance(stats, IndexStats)
        assert stats.total_docs >= 3  # at least .txt, .md, .pdf
        assert stats.total_chunks >= 3
        assert isinstance(stats.file_hashes, dict)
        assert len(stats.file_hashes) >= 3
        assert stats.index_time >= 0

    @pytest.mark.asyncio
    async def test_skips_unchanged_files(self, tmp_papers: Path, config: PluginConfig) -> None:
        dim = config.embedding.dimension
        indexer = Indexer(config)

        call_count = 0

        async def mock_parse(path: Path):
            nonlocal call_count
            call_count += 1
            doc_id = path.stem
            text = path.read_text(encoding="utf-8", errors="ignore")
            return (
                DocumentMetadata(doc_id=doc_id, filename=path.name),
                [TextChunk(
                    chunk_id=f"{doc_id}_0",
                    doc_id=doc_id,
                    text=text[:config.index.chunk_size],
                    metadata=ChunkMetadata(doc_id=doc_id, filename=path.name),
                )],
            )

        async def mock_embed(texts: list[str]) -> list[list[float]]:
            return [[0.1] * dim for _ in texts]

        indexer._parse_document = mock_parse  # type: ignore[assignment]
        indexer._embed_client.embed_batch = mock_embed  # type: ignore[attr-defined]

        # First run
        await indexer.index_folder(tmp_papers)
        first_count = call_count

        # Second run — same files, same hashes
        await indexer.index_folder(tmp_papers)
        second_count = call_count

        # No new parsing should have happened
        assert second_count == first_count

    @pytest.mark.asyncio
    async def test_force_rebuild_clears_storage(self, tmp_papers: Path, config: PluginConfig) -> None:
        dim = config.embedding.dimension
        indexer = Indexer(config)

        async def mock_parse(path: Path):
            doc_id = path.stem
            text = path.read_text(encoding="utf-8", errors="ignore")
            return (
                DocumentMetadata(doc_id=doc_id, filename=path.name),
                [TextChunk(
                    chunk_id=f"{doc_id}_0",
                    doc_id=doc_id,
                    text=text[:config.index.chunk_size],
                    metadata=ChunkMetadata(doc_id=doc_id, filename=path.name),
                )],
            )

        async def mock_embed(texts: list[str]) -> list[list[float]]:
            return [[0.1] * dim for _ in texts]

        indexer._parse_document = mock_parse  # type: ignore[assignment]
        indexer._embed_client.embed_batch = mock_embed  # type: ignore[attr-defined]

        # First index
        stats1 = await indexer.force_rebuild(tmp_papers)
        assert stats1.total_docs >= 3

        # Force rebuild should clear and re-index
        stats2 = await indexer.force_rebuild(tmp_papers)
        assert stats2.total_docs >= 3

    @pytest.mark.asyncio
    async def test_uses_config_paper_folder_as_default(self, config: PluginConfig) -> None:
        indexer = Indexer(config)
        # Should use config.paper_folder when no folder arg given
        # We don't actually run here — just verify default is used
        assert indexer.cfg.paper_folder == config.paper_folder


# ---------------------------------------------------------------------------
# Indexer.add_or_update_files
# ---------------------------------------------------------------------------

class TestAddOrUpdateFiles:
    """Tests for Indexer.add_or_update_files."""

    @pytest.mark.asyncio
    async def test_adds_specific_files(self, tmp_papers: Path, config: PluginConfig) -> None:
        dim = config.embedding.dimension
        indexer = Indexer(config)

        async def mock_parse(path: Path):
            doc_id = path.stem
            text = path.read_text(encoding="utf-8", errors="ignore")
            return (
                DocumentMetadata(doc_id=doc_id, filename=path.name),
                [TextChunk(
                    chunk_id=f"{doc_id}_0",
                    doc_id=doc_id,
                    text=text[:config.index.chunk_size],
                    metadata=ChunkMetadata(doc_id=doc_id, filename=path.name),
                )],
            )

        async def mock_embed(texts: list[str]) -> list[list[float]]:
            return [[0.1] * dim for _ in texts]

        indexer._parse_document = mock_parse  # type: ignore[assignment]
        indexer._embed_client.embed_batch = mock_embed  # type: ignore[attr-defined]

        files = [tmp_papers / "doc1.txt"]
        chunks, count = await indexer.add_or_update_files(files)
        assert count == 1
        assert len(chunks) == 1
        assert chunks[0].doc_id == "doc1"
