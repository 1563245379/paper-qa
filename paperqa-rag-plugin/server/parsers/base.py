"""Parser protocol and base class for PDF parsing.

Defines the abstractions that all parser implementations follow:
- ParserConfig: configuration for parsing operations
- ParsedDocument: the result of parsing a document
- PDFParserFn: runtime-checkable protocol for parser callables
- BaseParser: abstract base class for parser implementations
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from server.models import DocumentMetadata


class ParserConfig(BaseModel):
    """Configuration for a parsing operation."""

    page_size_limit: int = 3000
    extra_params: dict = {}


class ParsedDocument(BaseModel):
    """The result of parsing a single document."""

    doc_id: str
    text: str
    pages: list[str]
    metadata: DocumentMetadata
    bibtex: str | None = None


@runtime_checkable
class PDFParserFn(Protocol):
    """Protocol for parser callables used by the parser dispatcher."""

    async def __call__(
        self, path: Path, config: ParserConfig
    ) -> ParsedDocument: ...


class BaseParser(ABC):
    """Abstract base class for PDF parser implementations.

    Concrete parsers (PyMuPDF, PyPDF, Nemotron) must subclass this
    and implement the ``parse`` method.
    """

    @abstractmethod
    async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
        raise NotImplementedError

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in {".pdf"}
