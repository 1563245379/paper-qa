"""Tests for PyMuPDF parser."""
from __future__ import annotations

from pathlib import Path

import pytest

from server.models import DocumentMetadata
from server.parsers.base import ParserConfig

pymupdf = pytest.importorskip("paperqa_pymupdf", reason="paperqa_pymupdf not installed")
from server.parsers.pymupdf_parser import PyMuPDFParser

# Path to test PDF files
REPO_ROOT = Path(__file__).parents[2]
STUB_DATA_DIR = REPO_ROOT / "tests" / "stub_data"
# paper.pdf has 41 pages with all pages under 3000 chars (safe for default config)
# pasa.pdf first page is 4859 chars (exceeds default 3000 limit)
TEST_PDF = STUB_DATA_DIR / "paper.pdf"


class TestPyMuPDFParser:
    """Tests for PyMuPDFParser."""

    def test_supports_pdf_lowercase(self):
        """Test supports() returns True for .pdf extension."""
        parser = PyMuPDFParser()
        assert parser.supports(Path("paper.pdf")) is True

    def test_supports_pdf_uppercase(self):
        """Test supports() returns True for .PDF extension."""
        parser = PyMuPDFParser()
        assert parser.supports(Path("PAPER.PDF")) is True

    def test_does_not_support_txt(self):
        """Test supports() returns False for .txt extension."""
        parser = PyMuPDFParser()
        assert parser.supports(Path("notes.txt")) is False

    def test_does_not_support_docx(self):
        """Test supports() returns False for .docx extension."""
        parser = PyMuPDFParser()
        assert parser.supports(Path("document.docx")) is False

    @pytest.mark.asyncio
    async def test_parse_returns_parsed_document(self, tmp_path):
        """Test parse() returns a ParsedDocument with populated fields."""
        parser = PyMuPDFParser()
        config = ParserConfig()

        result = await parser.parse(TEST_PDF, config)

        # Check required fields
        assert result.doc_id is not None
        assert len(result.doc_id) == 32  # MD5 hex digest

        # Check text is populated
        assert isinstance(result.text, str)
        assert len(result.text) > 0

        # Check pages is populated
        assert isinstance(result.pages, list)
        assert len(result.pages) > 0
        assert all(isinstance(p, str) for p in result.pages)

        # Check metadata is populated
        assert isinstance(result.metadata, DocumentMetadata)
        assert result.metadata.doc_id == result.doc_id

    @pytest.mark.asyncio
    async def test_parse_returns_pages(self, tmp_path):
        """Test parse() returns pages list from parsed PDF."""
        parser = PyMuPDFParser()
        config = ParserConfig()

        result = await parser.parse(TEST_PDF, config)

        # Check pages from paper.pdf (41 pages)
        assert len(result.pages) == 41

        # Check text is joined with double newlines
        assert "\n\n".join(result.pages) == result.text

    @pytest.mark.asyncio
    async def test_parse_with_page_size_limit(self, tmp_path):
        """Test parse() works with a larger page_size_limit for big pages."""
        parser = PyMuPDFParser()
        # pasa.pdf has pages exceeding 3000 chars, needs a larger limit
        config = ParserConfig(page_size_limit=10000)
        pasa_path = STUB_DATA_DIR / "pasa.pdf"

        result = await parser.parse(pasa_path, config)

        # Should successfully parse with large enough limit
        assert isinstance(result.text, str)
        assert len(result.text) > 0
        assert len(result.pages) == 15

    @pytest.mark.asyncio
    async def test_parse_md5_doc_id(self, tmp_path):
        """Test parse() generates consistent MD5 doc_id from file content."""
        parser = PyMuPDFParser()
        config = ParserConfig()

        result1 = await parser.parse(TEST_PDF, config)
        result2 = await parser.parse(TEST_PDF, config)

        # Same file should produce same doc_id
        assert result1.doc_id == result2.doc_id

    @pytest.mark.asyncio
    async def test_parse_different_files_different_ids(self, tmp_path):
        """Test parse() generates different doc_ids for different files."""
        parser = PyMuPDFParser()
        config = ParserConfig()

        paper_result = await parser.parse(TEST_PDF, config)
        # pasa.pdf and influence.pdf have pages exceeding 3000 chars
        pasa_path = STUB_DATA_DIR / "pasa.pdf"
        pasa_config = ParserConfig(page_size_limit=10000)
        pasa_result = await parser.parse(pasa_path, pasa_config)
        influence_path = STUB_DATA_DIR / "influence.pdf"
        influence_config = ParserConfig(page_size_limit=10000)
        influence_result = await parser.parse(influence_path, influence_config)

        # Different files should have different doc_ids
        assert paper_result.doc_id != pasa_result.doc_id
        assert paper_result.doc_id != influence_result.doc_id
        assert pasa_result.doc_id != influence_result.doc_id