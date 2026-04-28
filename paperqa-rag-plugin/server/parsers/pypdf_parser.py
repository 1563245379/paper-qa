"""PyPDF-based PDF parser for the RAG plugin.

Wraps ``paperqa_pypdf.parse_pdf_to_pages`` (a synchronous function)
using ``anyio.to_thread.run_sync`` so it can be used in async contexts.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import anyio
from paperqa_pypdf import parse_pdf_to_pages as _parse_pypdf

from server.models import DocumentMetadata
from server.parsers.base import BaseParser, ParsedDocument, ParserConfig

logger = logging.getLogger(__name__)


def _extract_page_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, tuple):
        return value[0]
    return str(value)


class PyPDFParser(BaseParser):
    """PDF parser backed by the ``paperqa-pypdf`` package."""

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
        def _sync_parse() -> ParsedDocument:
            try:
                result = _parse_pypdf(
                    path,
                    page_size_limit=config.page_size_limit,
                    **config.extra_params,
                )
            except Exception:
                # Retry without page_size_limit if pages exceed it
                logger.debug("Retrying %s without page_size_limit", path)
                result = _parse_pypdf(path, **config.extra_params)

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
