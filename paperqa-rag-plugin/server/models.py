"""Data models for the PaperQA RAG Plugin.

Defines all Pydantic data models used across the server layer:
- ChunkMetadata: metadata attached to a single text chunk
- DocumentMetadata: metadata for a full document
- ScoredChunk: a chunk with a similarity score
- QueryResult: result of a retrieval query
- IndexStats: statistics from an indexing run
- SourceRef: reference to a source document
- EvidenceCard: a single piece of evidence with source
- EvidencePackage: collection of evidence cards with coverage assessment
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    """Metadata attached to a single text chunk."""

    doc_id: str
    filename: str
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    page: int | None = None
    section: str | None = None


class DocumentMetadata(BaseModel):
    """Metadata for a full document."""

    doc_id: str
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    venue: str | None = None
    bibtex: str | None = None


class ScoredChunk(BaseModel):
    """A text chunk with a similarity score and its metadata."""

    chunk_id: str
    text: str
    score: float
    metadata: ChunkMetadata


class QueryResult(BaseModel):
    """Result of a retrieval query."""

    query: str
    chunks: list[ScoredChunk]
    total_indexed_docs: int
    total_indexed_chunks: int


class IndexStats(BaseModel):
    """Statistics from an indexing run."""

    total_docs: int
    total_chunks: int
    skipped_files: int = 0
    index_time: float
    file_hashes: dict[str, str]


class SourceRef(BaseModel):
    """Reference to a source document."""

    doc_id: str
    title: str
    authors: list[str]
    year: int | None = None
    page: int | None = None
    bibtex: str | None = None


class EvidenceCard(BaseModel):
    """A single piece of evidence with a source reference."""

    card_id: int
    summary: str
    key_finding: str
    relevance_score: float
    source: SourceRef


class EvidencePackage(BaseModel):
    """Collection of evidence cards with a coverage assessment."""

    cards: list[EvidenceCard]
    coverage_assessment: str
    total_chunks_retrieved: int
    queries_used: list[str]
