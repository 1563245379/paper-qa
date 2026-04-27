"""Tests for the PyPDF parser implementation."""
from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from server.parsers.base import ParserConfig, ParsedDocument
from server.models import DocumentMetadata


# Use the stub PDF from the main paper-qa test suite
STUB_PDF = Path(__file__).resolve().parent.parent.parent / "tests" / "stub_data" / "paper.pdf"


@pytest.fixture()
def pypdf_parser():
    """Return a PyPDFParser instance."""
    from server.parsers.pypdf_parser import PyPDFParser

    return PyPDFParser()


class TestPyPDFParserSupports:
    """Tests for PyPDFParser.supports()."""

    def test_supports_pdf(self, pypdf_parser):
        """Test supports() returns True for .pdf extension."""
        assert pypdf_parser.supports(Path("document.pdf")) is True

    def test_supports_uppercase_pdf(self, pypdf_parser):
        """Test supports() returns True for .PDF extension."""
        assert pypdf_parser.supports(Path("DOCUMENT.PDF")) is True

    def test_supports_mixed_case_pdf(self, pypdf_parser):
        """Test supports() returns True for .Pdf extension."""
        assert pypdf_parser.supports(Path("file.Pdf")) is True

    def test_does_not_support_txt(self, pypdf_parser):
        """Test supports() returns False for .txt extension."""
        assert pypdf_parser.supports(Path("notes.txt")) is False

    def test_does_not_support_docx(self, pypdf_parser):
        """Test supports() returns False for .docx extension."""
        assert pypdf_parser.supports(Path("document.docx")) is False

    def test_does_not_support_html(self, pypdf_parser):
        """Test supports() returns False for .html extension."""
        assert pypdf_parser.supports(Path("page.html")) is False


class TestPyPDFParserParse:
    """Tests for PyPDFParser.parse() with mocked parse_pdf_to_pages."""

    @pytest.mark.asyncio()
    async def test_parse_returns_parsed_document(self, pypdf_parser, tmp_path):
        """Test parse() returns a ParsedDocument with all fields populated."""
        # Create a dummy PDF file to hash
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 dummy content")

        # Mock the underlying parse_pdf_to_pages
        mock_result = MagicMock()
        mock_result.content = {
            "1": "First page text.",
            "2": "Second page text.",
        }
        mock_result.metadata = MagicMock()

        expected_doc_id = hashlib.md5(pdf_path.read_bytes()).hexdigest()

        with patch(
            "server.parsers.pypdf_parser._parse_pypdf", return_value=mock_result
        ) as mock_parse:
            config = ParserConfig(page_size_limit=3000)
            result = await pypdf_parser.parse(pdf_path, config)

        # Verify the underlying function was called correctly
        mock_parse.assert_called_once_with(
            pdf_path, page_size_limit=3000
        )

        # Verify result structure
        assert isinstance(result, ParsedDocument)
        assert result.doc_id == expected_doc_id
        assert "First page text." in result.text
        assert "Second page text." in result.text
        assert result.pages == ["First page text.", "Second page text."]
        assert isinstance(result.metadata, DocumentMetadata)
        assert result.metadata.doc_id == expected_doc_id

    @pytest.mark.asyncio()
    async def test_parse_extracts_pages_from_tuple_content(self, pypdf_parser, tmp_path):
        """Test parse() handles content with (text, media) tuples correctly."""
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 dummy")

        # When media is parsed, content values are (text, [ParsedMedia]) tuples
        mock_media = MagicMock()
        mock_result = MagicMock()
        mock_result.content = {
            "1": ("Page 1 text with media", [mock_media]),
            "2": ("Page 2 text", []),
        }
        mock_result.metadata = MagicMock()

        with patch(
            "server.parsers.pypdf_parser._parse_pypdf", return_value=mock_result
        ):
            config = ParserConfig()
            result = await pypdf_parser.parse(pdf_path, config)

        assert result.pages == ["Page 1 text with media", "Page 2 text"]
        assert "Page 1 text with media" in result.text
        assert "Page 2 text" in result.text

    @pytest.mark.asyncio()
    async def test_parse_passes_extra_params(self, pypdf_parser, tmp_path):
        """Test parse() passes extra_params to the underlying parser."""
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 dummy")

        mock_result = MagicMock()
        mock_result.content = {"1": "Text"}
        mock_result.metadata = MagicMock()

        with patch(
            "server.parsers.pypdf_parser._parse_pypdf", return_value=mock_result
        ) as mock_parse:
            config = ParserConfig(
                page_size_limit=5000,
                extra_params={"page_range": (1, 3)},
            )
            await pypdf_parser.parse(pdf_path, config)

        mock_parse.assert_called_once_with(
            pdf_path,
            page_size_limit=5000,
            page_range=(1, 3),
        )

    @pytest.mark.asyncio()
    async def test_parse_doc_id_is_md5_of_file_bytes(self, pypdf_parser, tmp_path):
        """Test doc_id is the MD5 hash of the file bytes."""
        pdf_path = tmp_path / "test.pdf"
        file_content = b"%PDF-1.4 specific content for hash"
        pdf_path.write_bytes(file_content)

        mock_result = MagicMock()
        mock_result.content = {"1": "Text"}
        mock_result.metadata = MagicMock()

        expected_hash = hashlib.md5(file_content).hexdigest()

        with patch(
            "server.parsers.pypdf_parser._parse_pypdf", return_value=mock_result
        ):
            result = await pypdf_parser.parse(pdf_path, ParserConfig())

        assert result.doc_id == expected_hash
        assert result.metadata.doc_id == expected_hash

    @pytest.mark.asyncio()
    async def test_parse_empty_pdf(self, pypdf_parser, tmp_path):
        """Test parse() handles an empty PDF (no pages) gracefully."""
        pdf_path = tmp_path / "empty.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 empty")

        mock_result = MagicMock()
        mock_result.content = {}
        mock_result.metadata = MagicMock()

        with patch(
            "server.parsers.pypdf_parser._parse_pypdf", return_value=mock_result
        ):
            result = await pypdf_parser.parse(pdf_path, ParserConfig())

        assert result.pages == []
        assert result.text == ""

    @pytest.mark.asyncio()
    async def test_parse_bibtex_defaults_to_none(self, pypdf_parser, tmp_path):
        """Test bibtex defaults to None when not available."""
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 dummy")

        mock_result = MagicMock()
        mock_result.content = {"1": "Text"}
        mock_result.metadata = MagicMock()

        with patch(
            "server.parsers.pypdf_parser._parse_pypdf", return_value=mock_result
        ):
            result = await pypdf_parser.parse(pdf_path, ParserConfig())

        assert result.bibtex is None


@pytest.mark.skipif(
    not STUB_PDF.exists(),
    reason="Stub PDF not found at paper-qa/tests/stub_data/paper.pdf",
)
class TestPyPDFParserIntegration:
    """Integration tests using the real parse_pdf_to_pages function."""

    @pytest.mark.asyncio()
    async def test_parse_real_pdf(self, pypdf_parser):
        """Test parsing a real PDF file end-to-end."""
        config = ParserConfig(page_size_limit=3000)
        result = await pypdf_parser.parse(STUB_PDF, config)

        assert isinstance(result, ParsedDocument)
        assert result.doc_id  # non-empty hash
        assert len(result.pages) > 0
        assert result.text  # non-empty text
        assert all(isinstance(p, str) for p in result.pages)
        assert isinstance(result.metadata, DocumentMetadata)
        assert result.metadata.doc_id == result.doc_id

    @pytest.mark.asyncio()
    async def test_parse_real_pdf_consistent_doc_id(self, pypdf_parser):
        """Test doc_id is consistent across multiple parses of the same file."""
        config = ParserConfig(page_size_limit=3000)
        result1 = await pypdf_parser.parse(STUB_PDF, config)
        result2 = await pypdf_parser.parse(STUB_PDF, config)
        assert result1.doc_id == result2.doc_id
