"""Tests for the server.frontend.app module."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from server.models import ChunkMetadata, ScoredChunk

# We must import after the app module exists; these tests will fail until
# server.frontend.app is implemented.


@pytest.fixture
def sample_chunks() -> list[ScoredChunk]:
    """Return sample ScoredChunk objects for two documents."""
    return [
        ScoredChunk(
            chunk_id="chunk-1",
            text="First chunk text about quantum computing.",
            score=0.95,
            metadata=ChunkMetadata(
                doc_id="doc-1",
                filename="paper1.pdf",
                title="Paper One",
                authors=["Alice Smith"],
                year=2024,
                page=1,
            ),
        ),
        ScoredChunk(
            chunk_id="chunk-2",
            text="Second chunk text about machine learning.",
            score=0.85,
            metadata=ChunkMetadata(
                doc_id="doc-1",
                filename="paper1.pdf",
                title="Paper One",
                authors=["Alice Smith"],
                year=2024,
                page=3,
            ),
        ),
        ScoredChunk(
            chunk_id="chunk-3",
            text="Third chunk text about neural networks.",
            score=0.80,
            metadata=ChunkMetadata(
                doc_id="doc-2",
                filename="paper2.pdf",
                title="Paper Two",
                authors=["Bob Jones", "Carol Lee"],
                year=2023,
                page=5,
            ),
        ),
    ]


@pytest.fixture
def sample_meta() -> dict:
    """Return sample index metadata."""
    return {
        "total_docs": 2,
        "total_chunks": 3,
        "index_time": 1234567890.0,
    }


@pytest.fixture
def storage_with_data(tmp_path: Path, sample_chunks: list[ScoredChunk], sample_meta: dict):
    """Create a StorageLayer populated with sample data and return the path."""
    from server.storage import StorageLayer

    storage_path = tmp_path / "test_index"
    storage = StorageLayer(storage_path)
    storage.save_chunks(sample_chunks)
    storage.save_meta(sample_meta)
    return storage_path


@pytest.fixture
def client(storage_with_data: Path):
    """Return a FastAPI TestClient configured with test storage."""
    # Patch load_config to return a config pointing at our temp storage
    from server.config import PluginConfig, IndexConfig

    test_config = PluginConfig(
        index=IndexConfig(storage_path=str(storage_with_data)),
    )
    with patch("server.frontend.app.load_config", return_value=test_config):
        from server.frontend.app import app

        with TestClient(app) as c:
            yield c


class TestDashboard:
    """Tests for the dashboard (GET /)."""

    def test_dashboard_returns_200(self, client: TestClient):
        """Dashboard route returns HTTP 200."""
        response = client.get("/")
        assert response.status_code == 200

    def test_dashboard_returns_html(self, client: TestClient):
        """Dashboard route returns HTML content type."""
        response = client.get("/")
        assert "text/html" in response.headers["content-type"]

    def test_dashboard_shows_title(self, client: TestClient):
        """Dashboard page contains 'PaperQA RAG' heading."""
        response = client.get("/")
        assert "PaperQA RAG" in response.text

    def test_dashboard_shows_document_titles(self, client: TestClient):
        """Dashboard page lists document titles."""
        response = client.get("/")
        assert "Paper One" in response.text
        assert "Paper Two" in response.text

    def test_dashboard_shows_chunk_counts(self, client: TestClient):
        """Dashboard page shows chunk counts per document."""
        response = client.get("/")
        # doc-1 has 2 chunks, doc-2 has 1 chunk
        assert "2" in response.text

    def test_dashboard_shows_authors(self, client: TestClient):
        """Dashboard page shows authors."""
        response = client.get("/")
        assert "Alice Smith" in response.text
        assert "Bob Jones" in response.text

    def test_dashboard_shows_index_stats(self, client: TestClient):
        """Dashboard page shows index statistics."""
        response = client.get("/")
        assert "2" in response.text  # total_docs


class TestDocDetail:
    """Tests for the document detail page (GET /doc/{doc_id})."""

    def test_existing_doc_returns_200(self, client: TestClient):
        """Detail route returns 200 for an existing document."""
        response = client.get("/doc/doc-1")
        assert response.status_code == 200

    def test_existing_doc_returns_html(self, client: TestClient):
        """Detail route returns HTML content type."""
        response = client.get("/doc/doc-1")
        assert "text/html" in response.headers["content-type"]

    def test_doc_detail_shows_title(self, client: TestClient):
        """Detail page shows the document title."""
        response = client.get("/doc/doc-1")
        assert "Paper One" in response.text

    def test_doc_detail_shows_chunks(self, client: TestClient):
        """Detail page lists chunks for the document."""
        response = client.get("/doc/doc-1")
        assert "quantum computing" in response.text
        assert "machine learning" in response.text

    def test_doc_detail_shows_page_numbers(self, client: TestClient):
        """Detail page shows page numbers for chunks."""
        response = client.get("/doc/doc-1")
        # Chunk pages are 1 and 3
        assert "1" in response.text
        assert "3" in response.text

    def test_missing_doc_returns_404(self, client: TestClient):
        """Detail route returns 404 for a non-existent document."""
        response = client.get("/doc/nonexistent-doc")
        assert response.status_code == 404

    def test_missing_doc_returns_html(self, client: TestClient):
        """Detail route returns HTML even for 404."""
        response = client.get("/doc/nonexistent-doc")
        assert "text/html" in response.headers["content-type"]


class TestSearchPage:
    """Tests for the search page (GET /search)."""

    def test_search_returns_200(self, client: TestClient):
        """Search route returns HTTP 200."""
        response = client.get("/search")
        assert response.status_code == 200

    def test_search_returns_html(self, client: TestClient):
        """Search route returns HTML content type."""
        response = client.get("/search")
        assert "text/html" in response.headers["content-type"]

    def test_search_with_query_param(self, client: TestClient):
        """Search route echoes the query parameter."""
        response = client.get("/search?q=quantum")
        assert response.status_code == 200
        assert "quantum" in response.text

    def test_search_form_present(self, client: TestClient):
        """Search page has a search form."""
        response = client.get("/search")
        assert "form" in response.text.lower()
        assert "search" in response.text.lower()

    def test_empty_query_shows_search(self, client: TestClient):
        """Search page with no query still shows the form."""
        response = client.get("/search")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]


class TestStaticAssets:
    """Tests for static file serving."""

    def test_css_file_served(self, client: TestClient):
        """CSS file is accessible via /static/style.css."""
        response = client.get("/static/style.css")
        assert response.status_code == 200
