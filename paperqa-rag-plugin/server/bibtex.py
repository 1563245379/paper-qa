"""BibTeX parsing utility for the PaperQA RAG Plugin.

Parses BibTeX entries from .bib files or raw strings and extracts
structured metadata (title, authors, year) into DocumentMetadata.
"""
from __future__ import annotations

import re
from pathlib import Path


def _extract_field(entry: str, field: str) -> str | None:
    """Extract a single field value from a BibTeX entry string."""
    pattern = re.compile(
        rf"{field}\s*=\s*(?:\"([^\"]*)\"|\{{([^}}]*)}})", re.IGNORECASE
    )
    m = pattern.search(entry)
    if not m:
        return None
    return m.group(1) or m.group(2)


def _parse_bibtex_authors(author_str: str) -> list[str]:
    """Parse a BibTeX author string into a list of 'Last, First' names."""
    authors = []
    for part in re.split(r"\s+and\s+", author_str):
        name = part.strip().rstrip(",")
        if not name or name.lower() in ("others", "et al"):
            continue
        # Convert "Last, First" or "First Last" to normalized form
        if "," in name:
            authors.append(name.strip())
        else:
            parts = name.split()
            if len(parts) > 1:
                authors.append(f"{parts[-1]}, {' '.join(parts[:-1])}")
            else:
                authors.append(name)
    return authors


def parse_bibtex(bibtex_text: str) -> dict:
    """Parse a BibTeX entry and return a metadata dict.

    Returns:
        Dict with keys: title, authors, year, bibtex (raw text).
    """
    title = _extract_field(bibtex_text, "title")
    year_str = _extract_field(bibtex_text, "year")
    author_str = _extract_field(bibtex_text, "author")

    return {
        "title": title.strip("{}") if title else None,
        "authors": _parse_bibtex_authors(author_str) if author_str else [],
        "year": int(year_str) if year_str and year_str.isdigit() else None,
        "bibtex": bibtex_text.strip(),
    }


def load_bibtex_sidecar(pdf_path: Path) -> dict | None:
    """Load BibTeX metadata from a .bib sidecar file next to a PDF.

    Looks for `<stem>.bib` next to `<stem>.pdf`.
    """
    bib_path = pdf_path.with_suffix(".bib")
    if not bib_path.exists():
        return None
    text = bib_path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        return None
    return parse_bibtex(text)
