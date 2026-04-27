"""PyMuPDF parser wrapping paperqa_pymupdf.parse_pdf_to_pages."""
from __future__ import annotations

import hashlib
from pathlib import Path

import anyio
from paperqa_pymupdf import parse_pdf_to_pages as _parse_pymupdf

from server.models import DocumentMetadata
from server.parsers.base import BaseParser, ParsedDocument, ParserConfig


class PyMuPDFParser(BaseParser):
    """PDF parser using PyMuPDF via the paperqa-pymupdf package."""

    def supports(self, path: Path) -> bool:
        """Check if this parser supports the given file."""
        return path.suffix.lower() == ".pdf"

    async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
        """Parse a PDF using PyMuPDF.

        Runs the synchronous parse_pdf_to_pages in a thread via anyio
        to avoid blocking the event loop.
        """

        def sync_parse() -> ParsedDocument:
            result = _parse_pymupdf(
                path,
                page_size_limit=config.page_size_limit,
                **config.extra_params,
            )

            # Extract page texts from ParsedText.content.
            # content is a dict mapping page number (str) to either:
            #   - str (text only) when parse_media=False
            #   - tuple[str, list[ParsedMedia]] when parse_media=True
            pages: list[str] = []
            for key in sorted(result.content, key=lambda k: int(k)):
                value = result.content[key]
                if isinstance(value, tuple):
                    pages.append(value[0])  # text is the first element
                else:
                    pages.append(value)

            text = "\n\n".join(pages)
            doc_id = hashlib.md5(path.read_bytes()).hexdigest()

            return ParsedDocument(
                doc_id=doc_id,
                text=text,
                pages=pages,
                metadata=DocumentMetadata(doc_id=doc_id),
            )

        return await anyio.to_thread.run_sync(sync_parse)
