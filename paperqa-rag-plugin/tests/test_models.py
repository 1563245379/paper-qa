"""Tests for the server.models module."""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from server.models import (
    ChunkMetadata,
    DocumentMetadata,
    EvidenceCard,
    EvidencePackage,
    IndexStats,
    QueryResult,
    ScoredChunk,
    SourceRef,
)


class TestChunkMetadata:
    """Tests for ChunkMetadata model."""

    def test_required_fields(self):
        """Test model can be instantiated with required fields only."""
        metadata = ChunkMetadata(doc_id="doc-1", filename="paper.pdf")
        assert metadata.doc_id == "doc-1"
        assert metadata.filename == "paper.pdf"

    def test_optional_fields_default_to_none(self):
        """Test optional fields default to None."""
        metadata = ChunkMetadata(doc_id="doc-1", filename="paper.pdf")
        assert metadata.title is None
        assert metadata.authors == []
        assert metadata.year is None
        assert metadata.page is None
        assert metadata.section is None

    def test_all_fields(self):
        """Test model with all fields populated."""
        metadata = ChunkMetadata(
            doc_id="doc-1",
            filename="paper.pdf",
            title="Test Paper",
            authors=["John Doe", "Jane Smith"],
            year=2024,
            page=5,
            section="Introduction",
        )
        assert metadata.doc_id == "doc-1"
        assert metadata.filename == "paper.pdf"
        assert metadata.title == "Test Paper"
        assert metadata.authors == ["John Doe", "Jane Smith"]
        assert metadata.year == 2024
        assert metadata.page == 5
        assert metadata.section == "Introduction"

    def test_empty_authors_list(self):
        """Test authors defaults to empty list, not None."""
        metadata = ChunkMetadata(doc_id="doc-1", filename="paper.pdf")
        assert metadata.authors == []

    def test_serialization(self):
        """Test model serializes to dict/JSON correctly."""
        metadata = ChunkMetadata(
            doc_id="doc-1",
            filename="paper.pdf",
            title="Test",
            authors=["Author 1"],
            year=2024,
            page=1,
            section="Abstract",
        )
        data = metadata.model_dump()
        assert data["doc_id"] == "doc-1"
        assert data["filename"] == "paper.pdf"
        assert data["title"] == "Test"
        assert data["authors"] == ["Author 1"]
        assert data["year"] == 2024
        assert data["page"] == 1
        assert data["section"] == "Abstract"

    def test_deserialization(self):
        """Test model can be deserialized from dict."""
        data = {
            "doc_id": "doc-1",
            "filename": "paper.pdf",
            "title": "Test Paper",
            "authors": ["John Doe"],
            "year": 2024,
            "page": 10,
            "section": "Conclusion",
        }
        metadata = ChunkMetadata(**data)
        assert metadata.doc_id == "doc-1"
        assert metadata.title == "Test Paper"


class TestDocumentMetadata:
    """Tests for DocumentMetadata model."""

    def test_required_fields(self):
        """Test model can be instantiated with required fields only."""
        metadata = DocumentMetadata(doc_id="doc-1")
        assert metadata.doc_id == "doc-1"

    def test_optional_fields_default(self):
        """Test optional fields default to None."""
        metadata = DocumentMetadata(doc_id="doc-1")
        assert metadata.title is None
        assert metadata.authors == []
        assert metadata.year is None
        assert metadata.doi is None
        assert metadata.venue is None
        assert metadata.bibtex is None

    def test_all_fields(self):
        """Test model with all fields populated."""
        metadata = DocumentMetadata(
            doc_id="doc-1",
            title="Research Paper",
            authors=["Alice", "Bob"],
            year=2023,
            doi="10.1234/example",
            venue="Nature",
            bibtex="@article{key, title={Title}}",
        )
        assert metadata.doc_id == "doc-1"
        assert metadata.title == "Research Paper"
        assert metadata.authors == ["Alice", "Bob"]
        assert metadata.year == 2023
        assert metadata.doi == "10.1234/example"
        assert metadata.venue == "Nature"
        assert metadata.bibtex == "@article{key, title={Title}}"

    def test_serialization(self):
        """Test model serializes to dict/JSON correctly."""
        metadata = DocumentMetadata(
            doc_id="doc-1",
            title="Paper",
            authors=["Author"],
            year=2022,
            doi="10.1000/test",
        )
        data = metadata.model_dump()
        assert data["doc_id"] == "doc-1"
        assert data["title"] == "Paper"
        assert data["doi"] == "10.1000/test"

    def test_deserialization(self):
        """Test model can be deserialized from dict."""
        data = {
            "doc_id": "doc-2",
            "title": "Another Paper",
            "authors": ["C. D. Author"],
            "year": 2021,
            "doi": "10.5678/xyz",
            "venue": "Science",
        }
        metadata = DocumentMetadata(**data)
        assert metadata.doc_id == "doc-2"
        assert metadata.doi == "10.5678/xyz"


class TestScoredChunk:
    """Tests for ScoredChunk model."""

    def test_required_fields(self):
        """Test model can be instantiated with required fields."""
        metadata = ChunkMetadata(doc_id="doc-1", filename="paper.pdf")
        chunk = ScoredChunk(
            chunk_id="chunk-1",
            text="This is the chunk text.",
            score=0.95,
            metadata=metadata,
        )
        assert chunk.chunk_id == "chunk-1"
        assert chunk.text == "This is the chunk text."
        assert chunk.score == 0.95
        assert isinstance(chunk.metadata, ChunkMetadata)

    def test_serialization(self):
        """Test model serializes to dict correctly."""
        metadata = ChunkMetadata(doc_id="doc-1", filename="paper.pdf")
        chunk = ScoredChunk(
            chunk_id="chunk-1",
            text="Sample text",
            score=0.85,
            metadata=metadata,
        )
        data = chunk.model_dump()
        assert data["chunk_id"] == "chunk-1"
        assert data["score"] == 0.85
        assert "metadata" in data

    def test_deserialization(self):
        """Test model can be deserialized from dict."""
        data = {
            "chunk_id": "chunk-2",
            "text": "Retrieved text content",
            "score": 0.75,
            "metadata": {"doc_id": "doc-1", "filename": "test.pdf"},
        }
        chunk = ScoredChunk(**data)
        assert chunk.chunk_id == "chunk-2"
        assert chunk.text == "Retrieved text content"
        assert chunk.metadata.doc_id == "doc-1"


class TestQueryResult:
    """Tests for QueryResult model."""

    def test_required_fields(self):
        """Test model can be instantiated with required fields."""
        result = QueryResult(
            query="What is machine learning?",
            chunks=[],
            total_indexed_docs=0,
            total_indexed_chunks=0,
        )
        assert result.query == "What is machine learning?"
        assert result.chunks == []
        assert result.total_indexed_docs == 0
        assert result.total_indexed_chunks == 0

    def test_with_chunks(self):
        """Test model with multiple chunks."""
        metadata = ChunkMetadata(doc_id="doc-1", filename="paper.pdf")
        chunk = ScoredChunk(
            chunk_id="chunk-1",
            text="AI is great.",
            score=0.9,
            metadata=metadata,
        )
        result = QueryResult(
            query="What is AI?",
            chunks=[chunk],
            total_indexed_docs=1,
            total_indexed_chunks=5,
        )
        assert len(result.chunks) == 1
        assert result.total_indexed_docs == 1
        assert result.total_indexed_chunks == 5

    def test_serialization(self):
        """Test model serializes to dict/JSON correctly."""
        result = QueryResult(
            query="Test query",
            chunks=[],
            total_indexed_docs=10,
            total_indexed_chunks=100,
        )
        data = result.model_dump()
        assert data["query"] == "Test query"
        assert data["total_indexed_docs"] == 10
        assert data["total_indexed_chunks"] == 100

    def test_deserialization(self):
        """Test model can be deserialized from dict."""
        data = {
            "query": "Search query",
            "chunks": [],
            "total_indexed_docs": 5,
            "total_indexed_chunks": 50,
        }
        result = QueryResult(**data)
        assert result.query == "Search query"
        assert result.total_indexed_docs == 5


class TestIndexStats:
    """Tests for IndexStats model."""

    def test_required_fields(self):
        """Test model can be instantiated with required fields."""
        stats = IndexStats(
            total_docs=10,
            total_chunks=100,
            index_time=1.5,
            file_hashes={},
        )
        assert stats.total_docs == 10
        assert stats.total_chunks == 100
        assert stats.index_time == 1.5
        assert stats.file_hashes == {}

    def test_skipped_files_defaults_to_zero(self):
        """Test skipped_files defaults to 0."""
        stats = IndexStats(
            total_docs=10,
            total_chunks=100,
            index_time=1.5,
            file_hashes={},
        )
        assert stats.skipped_files == 0

    def test_all_fields(self):
        """Test model with all fields populated."""
        stats = IndexStats(
            total_docs=10,
            total_chunks=100,
            skipped_files=2,
            index_time=1.5,
            file_hashes={"file1.pdf": "abc123", "file2.pdf": "def456"},
        )
        assert stats.total_docs == 10
        assert stats.total_chunks == 100
        assert stats.skipped_files == 2
        assert stats.file_hashes == {"file1.pdf": "abc123", "file2.pdf": "def456"}

    def test_serialization(self):
        """Test model serializes to dict/JSON correctly."""
        stats = IndexStats(
            total_docs=5,
            total_chunks=50,
            skipped_files=1,
            index_time=2.0,
            file_hashes={"a.pdf": "hash1"},
        )
        data = stats.model_dump()
        assert data["total_docs"] == 5
        assert data["skipped_files"] == 1
        assert data["file_hashes"]["a.pdf"] == "hash1"

    def test_deserialization(self):
        """Test model can be deserialized from dict."""
        data = {
            "total_docs": 3,
            "total_chunks": 30,
            "skipped_files": 0,
            "index_time": 0.5,
            "file_hashes": {},
        }
        stats = IndexStats(**data)
        assert stats.total_docs == 3
        assert stats.index_time == 0.5


class TestSourceRef:
    """Tests for SourceRef model."""

    def test_required_fields(self):
        """Test model can be instantiated with required fields."""
        ref = SourceRef(
            doc_id="doc-1",
            title="Test Paper",
            authors=["John Doe"],
        )
        assert ref.doc_id == "doc-1"
        assert ref.title == "Test Paper"
        assert ref.authors == ["John Doe"]

    def test_optional_fields_default(self):
        """Test optional fields default to None."""
        ref = SourceRef(doc_id="doc-1", title="Test", authors=[])
        assert ref.year is None
        assert ref.page is None
        assert ref.bibtex is None

    def test_all_fields(self):
        """Test model with all fields populated."""
        ref = SourceRef(
            doc_id="doc-1",
            title="Research",
            authors=["Alice", "Bob"],
            year=2024,
            page=42,
            bibtex="@article{key, title={Research}}",
        )
        assert ref.doc_id == "doc-1"
        assert ref.year == 2024
        assert ref.page == 42
        assert ref.bibtex == "@article{key, title={Research}}"

    def test_serialization(self):
        """Test model serializes to dict/JSON correctly."""
        ref = SourceRef(
            doc_id="doc-1",
            title="Paper",
            authors=["Author"],
            year=2023,
        )
        data = ref.model_dump()
        assert data["doc_id"] == "doc-1"
        assert data["year"] == 2023

    def test_deserialization(self):
        """Test model can be deserialized from dict."""
        data = {
            "doc_id": "doc-2",
            "title": "Source",
            "authors": ["C. Author"],
            "year": 2020,
            "page": 10,
        }
        ref = SourceRef(**data)
        assert ref.doc_id == "doc-2"
        assert ref.page == 10


class TestEvidenceCard:
    """Tests for EvidenceCard model."""

    def test_required_fields(self):
        """Test model can be instantiated with required fields."""
        source = SourceRef(doc_id="doc-1", title="Paper", authors=[])
        card = EvidenceCard(
            card_id=1,
            summary="This paper shows...",
            key_finding="Main result",
            relevance_score=0.9,
            source=source,
        )
        assert card.card_id == 1
        assert card.summary == "This paper shows..."
        assert card.key_finding == "Main result"
        assert card.relevance_score == 0.9
        assert isinstance(card.source, SourceRef)

    def test_nested_source_ref(self):
        """Test EvidenceCard properly nests SourceRef."""
        card = EvidenceCard(
            card_id=1,
            summary="Summary",
            key_finding="Finding",
            relevance_score=0.8,
            source=SourceRef(
                doc_id="doc-1",
                title="Nested Source",
                authors=["Author"],
                year=2024,
            ),
        )
        assert card.source.doc_id == "doc-1"
        assert card.source.year == 2024

    def test_serialization(self):
        """Test model serializes to dict correctly with nested SourceRef."""
        card = EvidenceCard(
            card_id=1,
            summary="Sum",
            key_finding="Find",
            relevance_score=0.7,
            source=SourceRef(doc_id="doc-1", title="T", authors=[]),
        )
        data = card.model_dump()
        assert data["card_id"] == 1
        assert data["source"]["doc_id"] == "doc-1"

    def test_deserialization(self):
        """Test model can be deserialized from dict with nested SourceRef."""
        data = {
            "card_id": 2,
            "summary": "Deserialized summary",
            "key_finding": "Key finding",
            "relevance_score": 0.85,
            "source": {
                "doc_id": "doc-3",
                "title": "Source Paper",
                "authors": ["Author"],
                "year": 2021,
            },
        }
        card = EvidenceCard(**data)
        assert card.card_id == 2
        assert card.source.doc_id == "doc-3"


class TestEvidencePackage:
    """Tests for EvidencePackage model."""

    def test_required_fields(self):
        """Test model can be instantiated with required fields."""
        pkg = EvidencePackage(
            cards=[],
            coverage_assessment="Good coverage",
            total_chunks_retrieved=10,
            queries_used=["query1"],
        )
        assert pkg.cards == []
        assert pkg.coverage_assessment == "Good coverage"
        assert pkg.total_chunks_retrieved == 10
        assert pkg.queries_used == ["query1"]

    def test_with_multiple_cards(self):
        """Test model with multiple EvidenceCards."""
        cards = [
            EvidenceCard(
                card_id=i,
                summary=f"Summary {i}",
                key_finding=f"Finding {i}",
                relevance_score=0.8 - i * 0.1,
                source=SourceRef(
                    doc_id=f"doc-{i}",
                    title=f"Paper {i}",
                    authors=["Author"],
                ),
            )
            for i in range(3)
        ]
        pkg = EvidencePackage(
            cards=cards,
            coverage_assessment="Comprehensive",
            total_chunks_retrieved=15,
            queries_used=["Q1", "Q2"],
        )
        assert len(pkg.cards) == 3
        assert pkg.total_chunks_retrieved == 15
        assert pkg.queries_used == ["Q1", "Q2"]

    def test_full_nesting_chain(self):
        """Test EvidencePackage -> EvidenceCard -> SourceRef nesting."""
        pkg = EvidencePackage(
            cards=[
                EvidenceCard(
                    card_id=1,
                    summary="Deep summary",
                    key_finding="Key",
                    relevance_score=0.95,
                    source=SourceRef(
                        doc_id="doc-deep",
                        title="Deeply Nested Paper",
                        authors=["Deep Author"],
                        year=2023,
                        page=10,
                    ),
                ),
            ],
            coverage_assessment="Thorough",
            total_chunks_retrieved=5,
            queries_used=["deep query"],
        )
        # Verify full chain works
        assert pkg.cards[0].source.doc_id == "doc-deep"
        assert pkg.cards[0].source.year == 2023
        assert pkg.cards[0].source.page == 10

    def test_serialization(self):
        """Test model serializes to dict correctly."""
        pkg = EvidencePackage(
            cards=[],
            coverage_assessment="Coverage",
            total_chunks_retrieved=5,
            queries_used=["q"],
        )
        data = pkg.model_dump()
        assert data["coverage_assessment"] == "Coverage"
        assert data["total_chunks_retrieved"] == 5
        assert data["cards"] == []

    def test_json_roundtrip(self):
        """Test full JSON serialization/deserialization roundtrip."""
        original = EvidencePackage(
            cards=[
                EvidenceCard(
                    card_id=1,
                    summary="Summary",
                    key_finding="Finding",
                    relevance_score=0.9,
                    source=SourceRef(
                        doc_id="doc-1",
                        title="Paper",
                        authors=["Author1", "Author2"],
                        year=2024,
                        page=5,
                        bibtex="@article{key}",
                    ),
                ),
            ],
            coverage_assessment="Good",
            total_chunks_retrieved=10,
            queries_used=["query1", "query2"],
        )
        json_str = json.dumps(original.model_dump(), indent=2)
        restored = EvidencePackage(**json.loads(json_str))
        assert restored.cards[0].card_id == 1
        assert restored.cards[0].source.authors == ["Author1", "Author2"]
        assert restored.queries_used == ["query1", "query2"]

    def test_deserialization(self):
        """Test model can be deserialized from dict."""
        data = {
            "cards": [],
            "coverage_assessment": "Partial",
            "total_chunks_retrieved": 3,
            "queries_used": ["test"],
        }
        pkg = EvidencePackage(**data)
        assert pkg.coverage_assessment == "Partial"
        assert pkg.total_chunks_retrieved == 3
