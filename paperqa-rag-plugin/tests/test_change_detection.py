"""Integration tests for incremental reindexing via change detection.

Scenarios:
1. Initial index: index 2 files, verify both processed and hashes stored
2. No changes: reindex same folder, verify no new parsing/embedding
3. Modified file: change one file's content, reindex, verify only that file reprocessed
4. New file added: add a third file, reindex, verify only the new file processed
5. File deleted: delete a file, reindex, verify index reflects the deletion state

All tests mock EmbeddingClient.embed_batch to return fake 1536-dim vectors.
They use tmp_path for both the paper folder and index storage.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from server.config import EmbeddingConfig, IndexConfig, PluginConfig
from server.indexer import Indexer, TextChunk
from server.models import ChunkMetadata, DocumentMetadata, IndexStats


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DIM = 1536  # standard OpenAI embedding dimension


def _make_config(paper_folder: Path, storage_path: Path) -> PluginConfig:
    """Create a PluginConfig pointing at the given paper folder and storage."""
    return PluginConfig(
        paper_folder=paper_folder,
        index=IndexConfig(
            chunk_size=500,
            chunk_overlap=50,
            storage_path=str(storage_path),
        ),
        embedding=EmbeddingConfig(
            model="text-embedding-3-small",
            api_base="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
            dimension=DIM,
        ),
    )


def _write_file(path: Path, content: str) -> None:
    """Write a text file, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _make_indexer(cfg: PluginConfig) -> Indexer:
    """Create an Indexer with mocked embed_batch returning fake vectors."""
    indexer = Indexer(cfg)

    async def _fake_embed(texts: list[str]) -> list[list[float]]:
        return [[0.01] * DIM for _ in texts]

    indexer._embed_client.embed_batch = AsyncMock(side_effect=_fake_embed)  # type: ignore[attr-defined]
    return indexer


def _simple_parse(path: Path, chunk_size: int) -> tuple[DocumentMetadata, list[TextChunk]]:
    """Parse a non-PDF file into a single chunk of up to chunk_size chars."""
    doc_id = path.stem
    text = path.read_text(encoding="utf-8", errors="ignore")
    meta = ChunkMetadata(doc_id=doc_id, filename=path.name)
    chunk = TextChunk(
        chunk_id=f"{doc_id}_0_{id(path) & 0xFFFF:04x}",
        doc_id=doc_id,
        text=text[:chunk_size],
        metadata=meta,
    )
    return DocumentMetadata(doc_id=doc_id, filename=path.name), [chunk]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def paper_folder(tmp_path: Path) -> Path:
    """Create a temp paper folder with two .txt files."""
    folder = tmp_path / "papers"
    folder.mkdir()
    _write_file(folder / "alpha.txt", "Alpha file content " * 30)
    _write_file(folder / "beta.txt", "Beta file content " * 30)
    return folder


@pytest.fixture
def storage_dir(tmp_path: Path) -> Path:
    """Return a temp directory for index storage."""
    return tmp_path / "index_store"


@pytest.fixture
def make_config(paper_folder: Path, storage_dir: Path):
    """Return a factory that builds a PluginConfig for the test."""
    def _factory() -> PluginConfig:
        return _make_config(paper_folder, storage_dir)
    return _factory


# ---------------------------------------------------------------------------
# Test 1: Initial index
# ---------------------------------------------------------------------------

class TestInitialIndex:
    """Scenario: index a folder with 2 files, verify both processed."""

    @pytest.mark.asyncio
    async def test_both_files_processed(
        self, paper_folder: Path, make_config,
    ) -> None:
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        parse_calls: list[Path] = []

        async def tracking_parse(path: Path):
            parse_calls.append(path)
            return _simple_parse(path, chunk_size)

        indexer._parse_document = tracking_parse  # type: ignore[assignment]

        stats = await indexer.index_folder(paper_folder)

        # Both files should have been parsed
        assert len(parse_calls) == 2
        parsed_names = {p.name for p in parse_calls}
        assert parsed_names == {"alpha.txt", "beta.txt"}

    @pytest.mark.asyncio
    async def test_hashes_stored(
        self, paper_folder: Path, make_config,
    ) -> None:
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        async def simple_parse(path: Path):
            return _simple_parse(path, chunk_size)

        indexer._parse_document = simple_parse  # type: ignore[assignment]

        stats = await indexer.index_folder(paper_folder)

        assert isinstance(stats, IndexStats)
        assert isinstance(stats.file_hashes, dict)
        assert len(stats.file_hashes) == 2

        # Verify hash keys correspond to the actual file paths
        hash_keys = set(stats.file_hashes.keys())
        expected_keys = {str(paper_folder / "alpha.txt"), str(paper_folder / "beta.txt")}
        assert hash_keys == expected_keys

    @pytest.mark.asyncio
    async def test_total_docs_and_chunks(
        self, paper_folder: Path, make_config,
    ) -> None:
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        async def simple_parse(path: Path):
            return _simple_parse(path, chunk_size)

        indexer._parse_document = simple_parse  # type: ignore[assignment]

        stats = await indexer.index_folder(paper_folder)

        assert stats.total_docs == 2
        assert stats.total_chunks == 2
        assert stats.skipped_files == 0


# ---------------------------------------------------------------------------
# Test 2: No changes — reindex same folder
# ---------------------------------------------------------------------------

class TestNoChanges:
    """Scenario: call index_folder again with no file changes."""

    @pytest.mark.asyncio
    async def test_no_new_parsing_on_unchanged_folder(
        self, paper_folder: Path, make_config,
    ) -> None:
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        parse_count = 0

        async def counting_parse(path: Path):
            nonlocal parse_count
            parse_count += 1
            return _simple_parse(path, chunk_size)

        indexer._parse_document = counting_parse  # type: ignore[assignment]

        # First run
        stats1 = await indexer.index_folder(paper_folder)
        assert parse_count == 2
        assert stats1.skipped_files == 0

        # Second run — same files, same hashes
        stats2 = await indexer.index_folder(paper_folder)
        assert parse_count == 2, "No additional parse calls should happen"
        assert stats2.skipped_files == 2

    @pytest.mark.asyncio
    async def test_no_new_chunks_on_unchanged_folder(
        self, paper_folder: Path, make_config,
    ) -> None:
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        async def simple_parse(path: Path):
            return _simple_parse(path, chunk_size)

        indexer._parse_document = simple_parse  # type: ignore[assignment]

        stats1 = await indexer.index_folder(paper_folder)
        stats2 = await indexer.index_folder(paper_folder)

        # Chunk count should remain the same
        assert stats2.total_chunks == stats1.total_chunks
        assert stats2.total_docs == stats1.total_docs

    @pytest.mark.asyncio
    async def test_embed_not_called_on_second_run(
        self, paper_folder: Path, make_config,
    ) -> None:
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        async def simple_parse(path: Path):
            return _simple_parse(path, chunk_size)

        indexer._parse_document = simple_parse  # type: ignore[assignment]

        await indexer.index_folder(paper_folder)

        # Reset the mock call tracker
        indexer._embed_client.embed_batch.reset_mock()  # type: ignore[attr-defined]

        # Second run
        await indexer.index_folder(paper_folder)

        # embed_batch should NOT have been called since nothing changed
        indexer._embed_client.embed_batch.assert_not_called()  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Test 3: Modified file
# ---------------------------------------------------------------------------

class TestModifiedFile:
    """Scenario: modify one file's content, reindex, verify only that file reprocessed."""

    @pytest.mark.asyncio
    async def test_only_modified_file_reprocessed(
        self, paper_folder: Path, make_config,
    ) -> None:
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        parsed_files: list[str] = []

        async def tracking_parse(path: Path):
            parsed_files.append(path.name)
            return _simple_parse(path, chunk_size)

        indexer._parse_document = tracking_parse  # type: ignore[assignment]

        # Initial index
        await indexer.index_folder(paper_folder)
        assert set(parsed_files) == {"alpha.txt", "beta.txt"}

        # Modify alpha.txt
        _write_file(paper_folder / "alpha.txt", "MODIFIED alpha content " * 40)

        # Reset tracker
        parsed_files.clear()

        # Reindex
        stats = await indexer.index_folder(paper_folder)

        # Only alpha.txt should have been re-parsed
        assert parsed_files == ["alpha.txt"]
        assert stats.skipped_files == 1  # beta.txt was skipped

    @pytest.mark.asyncio
    async def test_modified_file_hash_updates(
        self, paper_folder: Path, make_config,
    ) -> None:
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        async def simple_parse(path: Path):
            return _simple_parse(path, chunk_size)

        indexer._parse_document = simple_parse  # type: ignore[assignment]

        stats1 = await indexer.index_folder(paper_folder)
        alpha_hash_before = stats1.file_hashes[str(paper_folder / "alpha.txt")]

        # Modify alpha.txt
        _write_file(paper_folder / "alpha.txt", "NEW CONTENT FOR ALPHA " * 50)

        stats2 = await indexer.index_folder(paper_folder)
        alpha_hash_after = stats2.file_hashes[str(paper_folder / "alpha.txt")]

        # Hash should have changed
        assert alpha_hash_after != alpha_hash_before
        # Beta hash should be unchanged
        beta_hash_before = stats1.file_hashes[str(paper_folder / "beta.txt")]
        beta_hash_after = stats2.file_hashes[str(paper_folder / "beta.txt")]
        assert beta_hash_before == beta_hash_after


# ---------------------------------------------------------------------------
# Test 4: New file added
# ---------------------------------------------------------------------------

class TestNewFileAdded:
    """Scenario: add a new file, reindex, verify only the new file processed."""

    @pytest.mark.asyncio
    async def test_only_new_file_processed(
        self, paper_folder: Path, make_config,
    ) -> None:
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        parsed_files: list[str] = []

        async def tracking_parse(path: Path):
            parsed_files.append(path.name)
            return _simple_parse(path, chunk_size)

        indexer._parse_document = tracking_parse  # type: ignore[assignment]

        # Initial index
        await indexer.index_folder(paper_folder)
        assert set(parsed_files) == {"alpha.txt", "beta.txt"}

        # Add a new file
        _write_file(paper_folder / "gamma.txt", "Gamma file content " * 30)

        # Reset tracker
        parsed_files.clear()

        # Reindex
        stats = await indexer.index_folder(paper_folder)

        # Only gamma.txt should have been parsed
        assert parsed_files == ["gamma.txt"]
        assert stats.skipped_files == 2  # alpha and beta skipped

    @pytest.mark.asyncio
    async def test_total_chunks_increases(
        self, paper_folder: Path, make_config,
    ) -> None:
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        async def simple_parse(path: Path):
            return _simple_parse(path, chunk_size)

        indexer._parse_document = simple_parse  # type: ignore[assignment]

        stats1 = await indexer.index_folder(paper_folder)
        initial_chunks = stats1.total_chunks

        # Add a new file
        _write_file(paper_folder / "gamma.txt", "Gamma file content " * 30)

        stats2 = await indexer.index_folder(paper_folder)

        assert stats2.total_chunks == initial_chunks + 1
        assert stats2.total_docs == 3

    @pytest.mark.asyncio
    async def test_new_file_hash_stored(
        self, paper_folder: Path, make_config,
    ) -> None:
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        async def simple_parse(path: Path):
            return _simple_parse(path, chunk_size)

        indexer._parse_document = simple_parse  # type: ignore[assignment]

        await indexer.index_folder(paper_folder)

        # Add a new file
        _write_file(paper_folder / "gamma.txt", "Gamma file content " * 30)

        stats = await indexer.index_folder(paper_folder)
        gamma_key = str(paper_folder / "gamma.txt")
        assert gamma_key in stats.file_hashes
        assert len(stats.file_hashes) == 3


# ---------------------------------------------------------------------------
# Test 5: File deleted
# ---------------------------------------------------------------------------

class TestFileDeleted:
    """Scenario: delete a file, reindex, verify index state reflects deletion.

    Note: the current indexer implementation preserves old hashes and chunks
    for deleted files (they are not cleaned up). The tests verify actual behavior.
    """

    @pytest.mark.asyncio
    async def test_deleted_file_not_reparsed(
        self, paper_folder: Path, make_config,
    ) -> None:
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        parsed_files: list[str] = []

        async def tracking_parse(path: Path):
            parsed_files.append(path.name)
            return _simple_parse(path, chunk_size)

        indexer._parse_document = tracking_parse  # type: ignore[assignment]

        # Initial index
        await indexer.index_folder(paper_folder)
        assert set(parsed_files) == {"alpha.txt", "beta.txt"}

        # Delete beta.txt
        (paper_folder / "beta.txt").unlink()

        # Reset tracker
        parsed_files.clear()

        # Reindex
        stats = await indexer.index_folder(paper_folder)

        # Only alpha should appear in the file scan; beta is gone
        # Since alpha's hash is unchanged, it should be skipped too
        assert parsed_files == []
        assert stats.skipped_files == 1  # alpha.txt still present and unchanged

    @pytest.mark.asyncio
    async def test_deleted_file_hash_persists_in_current_state(
        self, paper_folder: Path, make_config,
    ) -> None:
        """Verify that the deleted file's hash persists (current behavior).

        The indexer copies previous_hashes into current_hashes before scanning,
        and since the deleted file is never visited, its hash survives.
        """
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        async def simple_parse(path: Path):
            return _simple_parse(path, chunk_size)

        indexer._parse_document = simple_parse  # type: ignore[assignment]

        stats1 = await indexer.index_folder(paper_folder)
        beta_key = str(paper_folder / "beta.txt")
        assert beta_key in stats1.file_hashes

        # Delete beta.txt
        (paper_folder / "beta.txt").unlink()

        stats2 = await indexer.index_folder(paper_folder)

        # The old hash for beta.txt persists in the stored hashes
        assert beta_key in stats2.file_hashes
        assert stats2.file_hashes[beta_key] == stats1.file_hashes[beta_key]

    @pytest.mark.asyncio
    async def test_force_rebuild_after_deletion(
        self, paper_folder: Path, make_config,
    ) -> None:
        """Force rebuild should only index files currently on disk."""
        cfg = make_config()
        indexer = _make_indexer(cfg)
        chunk_size = cfg.index.chunk_size

        async def simple_parse(path: Path):
            return _simple_parse(path, chunk_size)

        indexer._parse_document = simple_parse  # type: ignore[assignment]

        # Initial index
        stats1 = await indexer.index_folder(paper_folder)
        assert stats1.total_docs == 2

        # Delete beta.txt
        (paper_folder / "beta.txt").unlink()

        # Force rebuild clears everything and re-scans
        stats2 = await indexer.force_rebuild(paper_folder)
        assert stats2.total_docs == 1
        assert stats2.total_chunks == 1

        beta_key = str(paper_folder / "beta.txt")
        assert beta_key not in stats2.file_hashes
