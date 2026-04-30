"""Nemotron parser for the PaperQA RAG Plugin.

Wraps paperqa_nemotron.parse_pdf_to_pages which uses NVIDIA's nemotron-parse VLM
for PDF parsing with vision capabilities.

Requires NVIDIA_API_KEY environment variable to be set.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from paperqa_nemotron import parse_pdf_to_pages as _parse_nemotron

from server.models import DocumentMetadata
from server.parsers.base import BaseParser, ParsedDocument, ParserConfig


class NemotronParser(BaseParser):
    """PDF parser using NVIDIA's nemotron-parse VLM.

    This parser uses the Nemotron VLM API for intelligent PDF parsing that can
    handle complex layouts, tables, figures, and equations.

    Requires the NVIDIA_API_KEY environment variable to be set.

    Example:
        >>> parser = NemotronParser()
        >>> config = ParserConfig(page_size_limit=3000)
        >>> doc = await parser.parse(Path("paper.pdf"), config)
        >>> print(doc.text[:100])
    """

    def supports(self, path: Path) -> bool:
        """Check if this parser supports the given file.

        Args:
            path: Path to the file to check.

        Returns:
            True if the file is a PDF, False otherwise.
        """
        return path.suffix.lower() == ".pdf"

    async def parse(self, path: Path, config: ParserConfig) -> ParsedDocument:
        """Parse a PDF file using the Nemotron VLM.

        Args:
            path: Path to the PDF file to parse.
            config: Parser configuration with page_size_limit and extra_params.

        Returns:
            A ParsedDocument containing the parsed text, pages, and metadata.

        Raises:
            ValueError: If NVIDIA_API_KEY environment variable is not set.
        """
        api_key = os.environ.get("NVIDIA_API_KEY")
        if not api_key:
            raise ValueError("NVIDIA_API_KEY environment variable not set")

        result = await _parse_nemotron(
            path,
            page_size_limit=config.page_size_limit,
            api_params={
                "api_key": api_key,
                "model_name": config.extra_params.get("model_name", "nvidia/nemotron-parse"),
                **{k: v for k, v in config.extra_params.items() if k != "model_name"},
            },
        )

        # Extract pages from the content dict
        # Content can be: dict[str, str] or dict[str, tuple[str, list[ParsedMedia]]]
        pages: list[str] = []
        for page_num, page_content in sorted(
            result.content.items(), key=lambda x: int(x[0])
        ):
            if isinstance(page_content, tuple):
                # (text, media) tuple format
                page_text = page_content[0]
            else:
                # String format
                page_text = page_content
            pages.append(page_text)

        # Join pages with double newline separator
        text = "\n\n".join(pages)

        # Compute document ID from file content hash
        doc_id = hashlib.md5(path.read_bytes()).hexdigest()

        # Extract metadata from ParsedMetadata object
        # The nemotron parser's metadata contains parsing_libraries and other info,
        # but we use the DocumentMetadata model for standardized output
        metadata = DocumentMetadata(
            doc_id=doc_id,
            title=None,  # Nemotron doesn't extract title by default
            authors=[],  # Nemotron doesn't extract authors by default
            year=None,
            doi=None,
            venue=None,
        )

        return ParsedDocument(
            doc_id=doc_id,
            text=text,
            pages=pages,
            metadata=metadata,
            bibtex=None,
        )
