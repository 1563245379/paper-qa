"""PyPDF-based PDF parser for the RAG plugin.

Wraps ``paperqa_pypdf.parse_pdf_to_pages`` (a synchronous function)
using ``anyio.to_thread.run_sync`` so it can be used in async contexts.

The underlying parser returns a ``ParsedText`` whose ``.content`` is a dict
mapping page-number strings to either plain text strings or tuples of
``(text, list[ParsedMedia])`` when media extraction is active.  We extract
just the text portion for each page and assemble it into a
:class:`ParsedDocument`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import anyio
from paperqa_pypdf import parse_pdf_to_pages as _parse_pypdf

from server.models import DocumentMetadata
from server.parsers.base import BaseParser, ParsedDocument, ParserConfig


def _extract_page_text(value: object) -> str:
    """Return the text string from a content value.

    Content values are either a plain ``str`` or a ``(str, list)`` tuple
    (when media parsing is enabled).
    """
    if isinstance(value, str):
        return value
    if isinstance(value, tuple):
        return value[0]
    # Fallback for unexpected types
    return str(value)


class PyPDFParser(BaseParser):
    """PDF parser backed by the ``paperqa-pypdf`` package."""

    def supports(self, path: Path) -> bool:
        """Return True only for ``.pdf`` files."""
        return path.suffix.lower() == ".pdf"

    async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
        """Parse a PDF file and return a :class:`ParsedDocument`.

        The synchronous ``parse_pdf_to_pages`` call is offloaded to a
        thread so the surrounding async event loop is not blocked.
        """

        def _sync_parse() -> ParsedDocument:
            result = _parse_pypdf(
                path,
                page_size_limit=config.page_size_limit,
                **config.extra_params,
            )
            # result.content is dict[str, str | tuple[str, list[ParsedMedia]]]
            pages = [_extract_page_text(v) for v in result.content.values()]
            text = "\n\n".join(pages)
            doc_id = hashlib.md5(path.read_bytes()).hexdigest()
            return ParsedDocument(
                doc_id=doc_id,
                text=text,
                pages=pages,
                metadata=DocumentMetadata(doc_id=doc_id),
                bibtex=None,
            )

        return await anyio.to_thread.run_sync(_sync_parse)
