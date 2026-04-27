"""Tests for the Nemotron parser."""
from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from server.models import DocumentMetadata
from server.parsers.base import ParsedDocument, ParserConfig
from server.parsers.nemotron_parser import NemotronParser


class TestNemotronParserSupports:
    """Tests for NemotronParser.supports() method."""

    def test_supports_pdf_lowercase(self):
        """Test supports() returns True for .pdf extension."""
        parser = NemotronParser()
        assert parser.supports(Path("paper.pdf")) is True

    def test_supports_pdf_uppercase(self):
        """Test supports() returns True for .PDF extension."""
        parser = NemotronParser()
        assert parser.supports(Path("PAPER.PDF")) is True

    def test_does_not_support_txt(self):
        """Test supports() returns False for .txt extension."""
        parser = NemotronParser()
        assert parser.supports(Path("notes.txt")) is False

    def test_does_not_support_docx(self):
        """Test supports() returns False for .docx extension."""
        parser = NemotronParser()
        assert parser.supports(Path("document.docx")) is False


class TestNemotronParserValidation:
    """Tests for NemotronParser validation logic."""

    def test_raises_value_error_when_api_key_not_set(self, monkeypatch: pytest.MonkeyPatch):
        """Test parse() raises ValueError when NVIDIA_API_KEY is not set."""
        # Ensure the API key is not in environment
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

        parser = NemotronParser()
        config = ParserConfig()

        # Create a minimal temp PDF for the test
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(b"%PDF-1.4 test content")

        try:
            with pytest.raises(ValueError, match="NVIDIA_API_KEY"):
                asyncio.run(parser.parse(tmp_path, config))
        finally:
            tmp_path.unlink(missing_ok=True)


class TestNemotronParserParse:
    """Tests for NemotronParser.parse() method."""

    @pytest.fixture
    def temp_pdf_path(self, tmp_path: Path) -> Path:
        """Create a temporary PDF file for testing."""
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4\ntest content")
        return pdf_path

    @pytest.fixture
    def mock_parsed_text(self) -> MagicMock:
        """Create a mock ParsedText object."""
        from paperqa.types import ParsedMetadata

        mock = MagicMock()
        mock.content = {
            "1": "Page 1 content",
            "2": "Page 2 content",
        }
        mock.metadata = ParsedMetadata(
            parsing_libraries=["pypdfium2", "nemotron-parse"],
            total_parsed_text_length=30,
            count_parsed_media=0,
        )
        return mock

    def test_parse_returns_parsed_document(
        self,
        temp_pdf_path: Path,
        mock_parsed_text: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Test parse() returns a valid ParsedDocument."""
        monkeypatch.setenv("NVIDIA_API_KEY", "test-api-key-12345")

        parser = NemotronParser()
        config = ParserConfig()

        with patch(
            "server.parsers.nemotron_parser._parse_nemotron",
            new_callable=AsyncMock,
            return_value=mock_parsed_text,
        ) as mock_parse:
            result = asyncio.run(parser.parse(temp_pdf_path, config))

        assert isinstance(result, ParsedDocument)
        assert result.doc_id is not None
        assert len(result.doc_id) == 32  # MD5 hex digest length
        assert result.text == "Page 1 content\n\nPage 2 content"
        assert result.pages == ["Page 1 content", "Page 2 content"]
        assert isinstance(result.metadata, DocumentMetadata)

    def test_parse_uses_config_page_size_limit(
        self,
        temp_pdf_path: Path,
        mock_parsed_text: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Test parse() passes page_size_limit to the nemotron parser."""
        monkeypatch.setenv("NVIDIA_API_KEY", "test-api-key-12345")

        parser = NemotronParser()
        config = ParserConfig(page_size_limit=5000)

        with patch(
            "server.parsers.nemotron_parser._parse_nemotron",
            new_callable=AsyncMock,
            return_value=mock_parsed_text,
        ) as mock_parse:
            asyncio.run(parser.parse(temp_pdf_path, config))

        mock_parse.assert_called_once()
        call_kwargs = mock_parse.call_args
        # Check that page_size_limit was passed correctly
        assert call_kwargs.kwargs.get("page_size_limit") == 5000

    def test_parse_uses_config_extra_params(
        self,
        temp_pdf_path: Path,
        mock_parsed_text: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Test parse() merges extra_params into api_params."""
        monkeypatch.setenv("NVIDIA_API_KEY", "test-api-key-12345")

        parser = NemotronParser()
        config = ParserConfig(
            page_size_limit=3000,
            extra_params={"temperature": 0.5, "custom_param": "value"},
        )

        with patch(
            "server.parsers.nemotron_parser._parse_nemotron",
            new_callable=AsyncMock,
            return_value=mock_parsed_text,
        ) as mock_parse:
            asyncio.run(parser.parse(temp_pdf_path, config))

        mock_parse.assert_called_once()
        call_kwargs = mock_parse.call_args
        api_params = call_kwargs.kwargs.get("api_params", {})
        # Check that API key is present
        assert api_params["api_key"] == "test-api-key-12345"
        # Check that extra params are merged
        assert api_params["temperature"] == 0.5
        assert api_params["custom_param"] == "value"

    def test_parse_uses_env_var_api_key(
        self,
        temp_pdf_path: Path,
        mock_parsed_text: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Test parse() reads API key from NVIDIA_API_KEY env var."""
        monkeypatch.setenv("NVIDIA_API_KEY", "my-secret-nvidia-key")

        parser = NemotronParser()
        config = ParserConfig()

        with patch(
            "server.parsers.nemotron_parser._parse_nemotron",
            new_callable=AsyncMock,
            return_value=mock_parsed_text,
        ) as mock_parse:
            asyncio.run(parser.parse(temp_pdf_path, config))

        mock_parse.assert_called_once()
        call_kwargs = mock_parse.call_args
        api_params = call_kwargs.kwargs.get("api_params", {})
        assert api_params["api_key"] == "my-secret-nvidia-key"

    def test_parse_doc_id_consistency(
        self,
        temp_pdf_path: Path,
        mock_parsed_text: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Test that doc_id is consistent for the same file content."""
        monkeypatch.setenv("NVIDIA_API_KEY", "test-api-key")

        parser = NemotronParser()
        config = ParserConfig()

        # Calculate expected doc_id
        expected_doc_id = hashlib.md5(temp_pdf_path.read_bytes()).hexdigest()

        with patch(
            "server.parsers.nemotron_parser._parse_nemotron",
            new_callable=AsyncMock,
            return_value=mock_parsed_text,
        ):
            result = asyncio.run(parser.parse(temp_pdf_path, config))

        assert result.doc_id == expected_doc_id
        assert result.metadata.doc_id == expected_doc_id

    def test_parse_with_page_content_as_tuple(
        self,
        temp_pdf_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Test parse() handles content with (text, media) tuples per page."""
        from paperqa.types import ParsedMetadata, ParsedMedia

        monkeypatch.setenv("NVIDIA_API_KEY", "test-api-key")

        # Mock content where each page has (text, media) tuple
        mock_parsed_text = MagicMock()
        mock_parsed_text.content = {
            "1": ("Page 1 text", [ParsedMedia(index=0, data=b"fake", info={"type": "picture"})]),
            "2": ("Page 2 text", []),
        }
        mock_parsed_text.metadata = ParsedMetadata(
            parsing_libraries=["pypdfium2", "nemotron-parse"],
            total_parsed_text_length=20,
        )

        parser = NemotronParser()
        config = ParserConfig()

        with patch(
            "server.parsers.nemotron_parser._parse_nemotron",
            new_callable=AsyncMock,
            return_value=mock_parsed_text,
        ):
            result = asyncio.run(parser.parse(temp_pdf_path, config))

        # When content is tuple (text, media), we extract just the text
        assert result.text == "Page 1 text\n\nPage 2 text"
        assert result.pages == ["Page 1 text", "Page 2 text"]

    def test_parse_calls_nemotron_awaited(
        self,
        temp_pdf_path: Path,
        mock_parsed_text: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Test parse() properly awaits the async nemotron parser."""
        monkeypatch.setenv("NVIDIA_API_KEY", "test-api-key")

        parser = NemotronParser()
        config = ParserConfig()

        # Use AsyncMock to verify the function is properly awaited
        mock_async_fn = AsyncMock(return_value=mock_parsed_text)

        with patch(
            "server.parsers.nemotron_parser._parse_nemotron",
            mock_async_fn,
        ):
            result = asyncio.run(parser.parse(temp_pdf_path, config))

        # Verify the mock was called (awaited)
        mock_async_fn.assert_called_once()
        assert isinstance(result, ParsedDocument)


class TestNemotronParserEdgeCases:
    """Edge case tests for NemotronParser."""

    def test_parse_handles_empty_extra_params(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """Test parse() handles empty extra_params gracefully."""
        from paperqa.types import ParsedMetadata

        monkeypatch.setenv("NVIDIA_API_KEY", "test-api-key")

        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4")

        mock_parsed_text = MagicMock()
        mock_parsed_text.content = {"1": "Text"}
        mock_parsed_text.metadata = ParsedMetadata(
            parsing_libraries=["pypdfium2", "nemotron-parse"],
            total_parsed_text_length=4,
        )

        parser = NemotronParser()
        # Test with empty config (extra_params defaults to {})
        config = ParserConfig()

        with patch(
            "server.parsers.nemotron_parser._parse_nemotron",
            new_callable=AsyncMock,
            return_value=mock_parsed_text,
        ):
            result = asyncio.run(parser.parse(pdf_path, config))
            assert result.doc_id is not None
            assert result.text == "Text"
