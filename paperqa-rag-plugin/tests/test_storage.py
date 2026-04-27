"""Tests for the server.storage module."""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pytest

from server.models import ChunkMetadata, ScoredChunk
from server.storage import StorageLayer


@pytest.fixture
def storage_dir(tmp_path: Path) -> Path:
    """Return a temporary directory for storage tests."""
    return tmp_path / "test_storage"


@pytest.fixture
def storage(storage_dir: Path) -> StorageLayer:
    """Return a StorageLayer backed by a temporary directory."""
    return StorageLayer(storage_dir)


@pytest.fixture
def sample_chunks() -> list[ScoredChunk]:
    """Return a list of sample ScoredChunk objects."""
    return [
        ScoredChunk(
            chunk_id="chunk-1",
            text="First chunk text.",
            score=0.95,
            metadata=ChunkMetadata(
                doc_id="doc-1",
                filename="paper1.pdf",
                title="Paper One",
                authors=["Alice"],
                year=2024,
                page=1,
            ),
        ),
        ScoredChunk(
            chunk_id="chunk-2",
            text="Second chunk text.",
            score=0.85,
            metadata=ChunkMetadata(
                doc_id="doc-2",
                filename="paper2.pdf",
                title="Paper Two",
                authors=["Bob", "Carol"],
                year=2023,
                page=5,
            ),
        ),
    ]


class TestStorageInit:
    """Tests for StorageLayer initialization."""

    def test_creates_storage_directory(self, storage_dir: Path) -> None:
        """Test that __init__ creates the storage directory if missing."""
        assert not storage_dir.exists()
        StorageLayer(storage_dir)
        assert storage_dir.exists()

    def test_idempotent_directory_creation(self, storage_dir: Path) -> None:
        """Test that creating StorageLayer twice on same path is safe."""
        StorageLayer(storage_dir)
        StorageLayer(storage_dir)  # should not raise
        assert storage_dir.exists()

    def test_sets_file_paths(self, storage: StorageLayer) -> None:
        """Test that internal file paths are correctly set."""
        assert storage.index_path.name == "faiss.index"
        assert storage.chunks_path.name == "chunks.pkl"
        assert storage.hashes_path.name == "doc_hashes.json"
        assert storage.meta_path.name == "index_meta.json"
        assert storage.index is None


class TestHashes:
    """Tests for document hash save/load."""

    def test_save_and_load_hashes(self, storage: StorageLayer) -> None:
        """Test roundtrip save/load of document hashes."""
        hashes = {"paper1.pdf": "abc123", "paper2.pdf": "def456"}
        storage.save_hashes(hashes)
        loaded = storage.load_hashes()
        assert loaded == hashes

    def test_load_hashes_empty_when_no_file(self, storage: StorageLayer) -> None:
        """Test load_hashes returns empty dict when file does not exist."""
        assert storage.load_hashes() == {}

    def test_overwrite_hashes(self, storage: StorageLayer) -> None:
        """Test that saving hashes overwrites previous data."""
        storage.save_hashes({"a.pdf": "hash1"})
        storage.save_hashes({"b.pdf": "hash2"})
        assert storage.load_hashes() == {"b.pdf": "hash2"}

    def test_hashes_file_is_valid_json(self, storage: StorageLayer) -> None:
        """Test that the hashes file is valid JSON."""
        storage.save_hashes({"doc.pdf": "sha256abc"})
        raw = json.loads(storage.hashes_path.read_text())
        assert raw == {"doc.pdf": "sha256abc"}


class TestFAISSIndex:
    """Tests for FAISS index creation, save, and load."""

    def test_create_index_correct_dimension(self, storage: StorageLayer) -> None:
        """Test that create_index produces an index with the right dimension."""
        dim = 64
        idx = storage.create_index(dim)
        assert isinstance(idx, faiss.IndexFlatIP)
        # faiss stores dimension as a property
        assert idx.d == dim

    def test_create_index_sets_internal_ref(self, storage: StorageLayer) -> None:
        """Test that create_index sets self.index."""
        idx = storage.create_index(32)
        assert storage.index is idx

    def test_save_and_load_index_roundtrip(self, storage: StorageLayer) -> None:
        """Test that an index can be saved and loaded back correctly."""
        dim = 8
        idx = storage.create_index(dim)
        vectors = np.random.randn(5, dim).astype("float32")
        # Normalize for meaningful inner product
        faiss.normalize_L2(vectors)
        idx.add(vectors)
        assert idx.ntotal == 5

        storage.save_index()
        loaded = storage.load_index(dim)
        assert loaded.ntotal == 5
        # Verify loaded index produces same search results
        query = vectors[0:1]
        _, orig_ids = idx.search(query, 3)
        _, loaded_ids = loaded.search(query, 3)
        np.testing.assert_array_equal(orig_ids, loaded_ids)

    def test_load_index_creates_new_if_missing(self, storage: StorageLayer) -> None:
        """Test that load_index creates a new index when no file exists."""
        dim = 16
        idx = storage.load_index(dim)
        assert isinstance(idx, faiss.IndexFlatIP)
        assert idx.d == dim
        assert idx.ntotal == 0

    def test_save_index_noop_when_none(self, storage: StorageLayer) -> None:
        """Test that save_index does nothing when index is None."""
        storage.save_index()  # should not raise
        assert not storage.index_path.exists()

    def test_index_persists_vectors(self, storage: StorageLayer) -> None:
        """Test that vectors survive save/load cycle."""
        dim = 4
        idx = storage.create_index(dim)
        vecs = np.array([[1.0, 0.0, 0.0, 0.0],
                         [0.0, 1.0, 0.0, 0.0]], dtype="float32")
        faiss.normalize_L2(vecs)
        idx.add(vecs)
        storage.save_index()

        loaded = storage.load_index(dim)
        query = np.array([[1.0, 0.0, 0.0, 0.0]], dtype="float32")
        faiss.normalize_L2(query)
        scores, ids = loaded.search(query, 2)
        # The first vector should be the closest match
        assert ids[0][0] == 0


class TestChunks:
    """Tests for chunk metadata save/load."""

    def test_save_and_load_chunks(self, storage: StorageLayer, sample_chunks: list[ScoredChunk]) -> None:
        """Test roundtrip save/load of ScoredChunk list."""
        storage.save_chunks(sample_chunks)
        loaded = storage.load_chunks()
        assert len(loaded) == 2
        assert loaded[0].chunk_id == "chunk-1"
        assert loaded[0].text == "First chunk text."
        assert loaded[0].score == 0.95
        assert loaded[0].metadata.doc_id == "doc-1"
        assert loaded[0].metadata.title == "Paper One"
        assert loaded[1].chunk_id == "chunk-2"
        assert loaded[1].metadata.authors == ["Bob", "Carol"]

    def test_load_chunks_empty_when_no_file(self, storage: StorageLayer) -> None:
        """Test load_chunks returns empty list when file does not exist."""
        assert storage.load_chunks() == []

    def test_save_empty_chunks_list(self, storage: StorageLayer) -> None:
        """Test saving an empty list and loading it back."""
        storage.save_chunks([])
        loaded = storage.load_chunks()
        assert loaded == []

    def test_chunk_metadata_preserved(self, storage: StorageLayer) -> None:
        """Test all ChunkMetadata fields survive serialization."""
        chunk = ScoredChunk(
            chunk_id="c1",
            text="Full metadata test.",
            score=0.77,
            metadata=ChunkMetadata(
                doc_id="d1",
                filename="f.pdf",
                title="Title",
                authors=["A", "B"],
                year=2022,
                page=42,
                section="Results",
            ),
        )
        storage.save_chunks([chunk])
        loaded = storage.load_chunks()
        m = loaded[0].metadata
        assert m.doc_id == "d1"
        assert m.filename == "f.pdf"
        assert m.title == "Title"
        assert m.authors == ["A", "B"]
        assert m.year == 2022
        assert m.page == 42
        assert m.section == "Results"


class TestMetadata:
    """Tests for index metadata save/load."""

    def test_save_and_load_meta(self, storage: StorageLayer) -> None:
        """Test roundtrip save/load of metadata dict."""
        meta = {"dimension": 1536, "total_docs": 10, "total_chunks": 100}
        storage.save_meta(meta)
        loaded = storage.load_meta()
        assert loaded == meta

    def test_load_meta_empty_when_no_file(self, storage: StorageLayer) -> None:
        """Test load_meta returns empty dict when file does not exist."""
        assert storage.load_meta() == {}

    def test_overwrite_meta(self, storage: StorageLayer) -> None:
        """Test that saving meta overwrites previous data."""
        storage.save_meta({"version": 1})
        storage.save_meta({"version": 2, "extra": True})
        loaded = storage.load_meta()
        assert loaded == {"version": 2, "extra": True}

    def test_meta_file_is_valid_json(self, storage: StorageLayer) -> None:
        """Test that the meta file is valid JSON."""
        storage.save_meta({"key": "value", "number": 42})
        raw = json.loads(storage.meta_path.read_text())
        assert raw["key"] == "value"
        assert raw["number"] == 42


class TestEmptyStorage:
    """Tests for default behavior with empty/uninitialized storage."""

    def test_all_loads_return_defaults(self, storage: StorageLayer) -> None:
        """Test that all load methods return empty defaults on fresh storage."""
        assert storage.load_hashes() == {}
        assert storage.load_chunks() == []
        assert storage.load_meta() == {}
        # load_index creates a new index, so test that separately
        idx = storage.load_index(32)
        assert idx.ntotal == 0
        assert idx.d == 32

    def test_fresh_storage_index_is_none(self, storage: StorageLayer) -> None:
        """Test that index attribute is None before create/load."""
        assert storage.index is None
