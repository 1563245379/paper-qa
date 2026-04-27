"""Storage layer for the PaperQA RAG Plugin.

Handles persistence of:
- FAISS index (binary file for vector similarity search)
- Chunk metadata (pickle-serialized ScoredChunk list)
- Document hashes (JSON file for change detection)
- Index metadata (JSON file for index configuration/stats)
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import faiss

from server.models import ScoredChunk


class StorageLayer:
    """Manages on-disk persistence for the RAG index.

    Storage layout within the storage directory:
        faiss.index       - FAISS binary index file
        chunks.pkl        - Pickled list of ScoredChunk objects
        doc_hashes.json   - JSON mapping filename -> content hash
        index_meta.json   - JSON with index dimension, counts, etc.
    """

    def __init__(self, storage_path: str | Path) -> None:
        self.path = Path(storage_path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.index_path = self.path / "faiss.index"
        self.chunks_path = self.path / "chunks.pkl"
        self.hashes_path = self.path / "doc_hashes.json"
        self.meta_path = self.path / "index_meta.json"
        self.index: faiss.Index | None = None

    def create_index(self, dimension: int) -> faiss.Index:
        """Create a new FAISS IndexFlatIP with the given dimension.

        Args:
            dimension: Vector dimensionality for the index.

        Returns:
            The newly created FAISS index (also stored as self.index).
        """
        self.index = faiss.IndexFlatIP(dimension)
        return self.index

    def load_index(self, dimension: int) -> faiss.Index:
        """Load the FAISS index from disk, or create a new one if absent.

        Args:
            dimension: Vector dimensionality (used when creating a new index).

        Returns:
            The loaded or newly created FAISS index (also stored as self.index).
        """
        if not self.index_path.exists():
            return self.create_index(dimension)
        self.index = faiss.read_index(str(self.index_path))
        return self.index

    def save_index(self) -> None:
        """Persist the FAISS index to disk.

        No-op if self.index is None.
        """
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))

    def save_chunks(self, chunks: list[ScoredChunk]) -> None:
        """Serialize chunk metadata to disk via pickle.

        Args:
            chunks: List of ScoredChunk objects to persist.
        """
        with open(self.chunks_path, "wb") as f:
            pickle.dump(chunks, f)

    def load_chunks(self) -> list[ScoredChunk]:
        """Load chunk metadata from disk.

        Returns:
            List of ScoredChunk objects, or an empty list if no file exists.
        """
        if not self.chunks_path.exists():
            return []
        with open(self.chunks_path, "rb") as f:
            return pickle.load(f)  # noqa: S301

    def load_hashes(self) -> dict[str, str]:
        """Load document hashes from disk.

        Returns:
            Mapping of filename to content hash, or empty dict if no file exists.
        """
        if not self.hashes_path.exists():
            return {}
        return json.loads(self.hashes_path.read_text())

    def save_hashes(self, hashes: dict[str, str]) -> None:
        """Persist document hashes to disk as JSON.

        Args:
            hashes: Mapping of filename to content hash.
        """
        self.hashes_path.write_text(json.dumps(hashes))

    def save_meta(self, meta: dict) -> None:
        """Persist index metadata to disk as JSON.

        Args:
            meta: Arbitrary metadata dictionary.
        """
        self.meta_path.write_text(json.dumps(meta))

    def load_meta(self) -> dict:
        """Load index metadata from disk.

        Returns:
            Metadata dictionary, or empty dict if no file exists.
        """
        if not self.meta_path.exists():
            return {}
        return json.loads(self.meta_path.read_text())
