"""Tests for the server.parsers.base module."""
from __future__ import annotations

from pathlib import Path

import pytest

from server.models import DocumentMetadata
from server.parsers.base import (
    BaseParser,
    ParsedDocument,
    ParserConfig,
    PDFParserFn,
)


class TestParserConfig:
    """Tests for ParserConfig model."""

    def test_defaults(self):
        """Test ParserConfig has correct default values."""
        config = ParserConfig()
        assert config.page_size_limit == 3000
        assert config.extra_params == {}

    def test_custom_values(self):
        """Test ParserConfig with custom values."""
        config = ParserConfig(
            page_size_limit=5000,
            extra_params={"ocr": True},
        )
        assert config.page_size_limit == 5000
        assert config.extra_params == {"ocr": True}

    def test_defaults_are_independent(self):
        """Test that extra_params defaults are independent across instances."""
        config1 = ParserConfig()
        config2 = ParserConfig()
        config1.extra_params["key"] = "value"
        assert "key" not in config2.extra_params


class TestParsedDocument:
    """Tests for ParsedDocument model."""

    def test_required_fields(self):
        """Test ParsedDocument can be instantiated with required fields."""
        metadata = DocumentMetadata(doc_id="doc-1")
        doc = ParsedDocument(
            doc_id="doc-1",
            text="Full document text.",
            pages=["Page 1 text", "Page 2 text"],
            metadata=metadata,
        )
        assert doc.doc_id == "doc-1"
        assert doc.text == "Full document text."
        assert doc.pages == ["Page 1 text", "Page 2 text"]
        assert isinstance(doc.metadata, DocumentMetadata)

    def test_bibtex_defaults_to_none(self):
        """Test bibtex field defaults to None."""
        metadata = DocumentMetadata(doc_id="doc-1")
        doc = ParsedDocument(
            doc_id="doc-1",
            text="text",
            pages=[],
            metadata=metadata,
        )
        assert doc.bibtex is None

    def test_with_bibtex(self):
        """Test ParsedDocument with bibtex populated."""
        metadata = DocumentMetadata(doc_id="doc-1")
        bibtex_str = "@article{key, title={Title}}"
        doc = ParsedDocument(
            doc_id="doc-1",
            text="text",
            pages=["page 1"],
            metadata=metadata,
            bibtex=bibtex_str,
        )
        assert doc.bibtex == bibtex_str

    def test_serialization(self):
        """Test ParsedDocument serializes to dict correctly."""
        metadata = DocumentMetadata(doc_id="doc-1", title="Paper")
        doc = ParsedDocument(
            doc_id="doc-1",
            text="content",
            pages=["p1"],
            metadata=metadata,
        )
        data = doc.model_dump()
        assert data["doc_id"] == "doc-1"
        assert data["text"] == "content"
        assert data["pages"] == ["p1"]
        assert data["metadata"]["title"] == "Paper"
        assert data["bibtex"] is None


class TestPDFParserFnProtocol:
    """Tests for PDFParserFn runtime-checkable protocol."""

    def test_protocol_is_runtime_checkable(self):
        """Test PDFParserFn is a runtime-checkable protocol."""
        assert isinstance(PDFParserFn, type)

    def test_conforming_async_function(self):
        """Test an async function with the right signature satisfies the protocol."""

        async def my_parser(path: Path, config: ParserConfig) -> ParsedDocument:
            metadata = DocumentMetadata(doc_id="test")
            return ParsedDocument(
                doc_id="test",
                text="",
                pages=[],
                metadata=metadata,
            )

        assert isinstance(my_parser, PDFParserFn)

    def test_protocol_runtime_checkable_decorator(self):
        """Test that PDFParserFn has the runtime_checkable marker."""
        # runtime_checkable protocols set _is_protocol = True and
        # have the __instancehook__ for isinstance checks
        assert hasattr(PDFParserFn, "_is_protocol")
        assert PDFParserFn._is_protocol is True

    def test_class_without_call_not_matched(self):
        """Test a class without __call__ does not match."""

        class NotAParser:
            pass

        assert not isinstance(NotAParser(), PDFParserFn)


class TestBaseParser:
    """Tests for BaseParser abstract class."""

    def test_cannot_instantiate_directly(self):
        """Test BaseParser cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseParser()  # type: ignore[abstract]

    def test_supports_pdf(self):
        """Test supports() returns True for .pdf extension."""

        class ConcreteParser(BaseParser):
            async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
                metadata = DocumentMetadata(doc_id="test")
                return ParsedDocument(
                    doc_id="test", text="", pages=[], metadata=metadata
                )

        parser = ConcreteParser()
        assert parser.supports(Path("paper.pdf")) is True

    def test_supports_uppercase_pdf(self):
        """Test supports() returns True for .PDF extension."""

        class ConcreteParser(BaseParser):
            async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
                metadata = DocumentMetadata(doc_id="test")
                return ParsedDocument(
                    doc_id="test", text="", pages=[], metadata=metadata
                )

        parser = ConcreteParser()
        assert parser.supports(Path("PAPER.PDF")) is True

    def test_does_not_support_txt(self):
        """Test supports() returns False for .txt extension."""

        class ConcreteParser(BaseParser):
            async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
                metadata = DocumentMetadata(doc_id="test")
                return ParsedDocument(
                    doc_id="test", text="", pages=[], metadata=metadata
                )

        parser = ConcreteParser()
        assert parser.supports(Path("notes.txt")) is False

    def test_does_not_support_docx(self):
        """Test supports() returns False for .docx extension."""

        class ConcreteParser(BaseParser):
            async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
                metadata = DocumentMetadata(doc_id="test")
                return ParsedDocument(
                    doc_id="test", text="", pages=[], metadata=metadata
                )

        parser = ConcreteParser()
        assert parser.supports(Path("document.docx")) is False

    def test_concrete_parse_method(self):
        """Test a concrete subclass parse method returns ParsedDocument."""

        class ConcreteParser(BaseParser):
            async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
                metadata = DocumentMetadata(doc_id="test", title="Test Paper")
                return ParsedDocument(
                    doc_id="test",
                    text="Full text",
                    pages=["Page 1"],
                    metadata=metadata,
                    bibtex="@article{key}",
                )

        import asyncio

        parser = ConcreteParser()
        result = asyncio.run(parser.parse(Path("test.pdf"), ParserConfig()))
        assert result.doc_id == "test"
        assert result.text == "Full text"
        assert result.metadata.title == "Test Paper"
        assert result.bibtex == "@article{key}"
