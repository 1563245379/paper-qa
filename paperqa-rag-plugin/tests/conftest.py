"""Shared pytest fixtures for PaperQA RAG Plugin tests."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from server.config import EmbeddingConfig, IndexConfig, PluginConfig


@pytest.fixture
def tmp_index_dir(tmp_path: Path) -> Path:
    """Create and return a temporary directory for index storage."""
    idx = tmp_path / "idx"
    idx.mkdir()
    return idx


@pytest.fixture
def mock_config(tmp_index_dir: Path) -> PluginConfig:
    """Provide a PluginConfig with a temporary index directory.

    Cleans up the PQA_RAG_CONFIG env var so tests don't inherit
    a stale config path from the outer environment.
    """
    os.environ.pop("PQA_RAG_CONFIG", None)
    return PluginConfig(
        index=IndexConfig(storage_path=str(tmp_index_dir)),
        embedding=EmbeddingConfig(dimension=1536),
    )
