"""BibTeX parsing utility for the PaperQA RAG Plugin.

Parses BibTeX entries from .bib files or raw strings and extracts
structured metadata (title, authors, year) into DocumentMetadata.
Also generates BibTeX entries from structured metadata.
"""
from __future__ import annotations

import re
from pathlib import Path


def _extract_field(entry: str, field: str) -> str | None:
    pattern = re.compile(
        rf"{field}\s*=\s*(?:\"([^\"]*)\"|\{{([^}}]*)}})", re.IGNORECASE
    )
    m = pattern.search(entry)
    if not m:
        return None
    return m.group(1) or m.group(2)


def _extract_field_raw(entry: str, field: str) -> str | None:
    """Extract a field value preserving braces for DOI etc."""
    return _extract_field(entry, field)


def _parse_bibtex_authors(author_str: str) -> list[str]:
    authors = []
    for part in re.split(r"\s+and\s+", author_str):
        name = part.strip().rstrip(",")
        if not name or name.lower() in ("others", "et al"):
            continue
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
    """Parse a BibTeX entry and return a metadata dict."""
    title = _extract_field(bibtex_text, "title")
    year_str = _extract_field(bibtex_text, "year")
    author_str = _extract_field(bibtex_text, "author")
    doi = _extract_field_raw(bibtex_text, "doi")
    journal = _extract_field_raw(bibtex_text, "journal") or _extract_field_raw(bibtex_text, "booktitle")

    return {
        "title": title.strip("{}") if title else None,
        "authors": _parse_bibtex_authors(author_str) if author_str else [],
        "year": int(year_str) if year_str and year_str.isdigit() else None,
        "doi": doi.strip("{}") if doi else None,
        "venue": journal.strip("{}") if journal else None,
        "bibtex": bibtex_text.strip(),
    }


def generate_bibtex(
    doc_id: str,
    title: str | None = None,
    authors: list[str] | None = None,
    year: int | None = None,
    doi: str | None = None,
    venue: str | None = None,
) -> str:
    """Generate a BibTeX entry string from structured metadata."""
    # Build citation key from doc_id
    key = re.sub(r"[^a-zA-Z0-9]", "", doc_id)[:40] or "untitled"
    if year:
        key = f"{key}{year}"

    lines = [f"@article{{{key},"]
    if title:
        lines.append(f"  title = {{{title}}},")
    if authors:
        # Convert "Last, First" back to "First Last" for BibTeX
        bib_authors = []
        for a in authors:
            if "," in a:
                parts = a.split(",", 1)
                bib_authors.append(f"{parts[1].strip()} {parts[0].strip()}")
            else:
                bib_authors.append(a)
        lines.append(f"  author = {{{' and '.join(bib_authors)}}},")
    if year:
        lines.append(f"  year = {{{year}}},")
    if doi:
        lines.append(f"  doi = {{{doi}}},")
    if venue:
        lines.append(f"  journal = {{{venue}}},")
    lines.append("}")
    return "\n".join(lines)


def load_bibtex_sidecar(pdf_path: Path) -> dict | None:
    """Load BibTeX metadata from a .bib sidecar file next to a document."""
    bib_path = pdf_path.with_suffix(".bib")
    if not bib_path.exists():
        return None
    text = bib_path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        return None
    return parse_bibtex(text)


def find_sidecar_path(paper_folder: Path, doc_id: str) -> Path | None:
    """Find the .bib sidecar path for a doc_id, checking multiple extensions."""
    for ext in (".pdf", ".txt", ".md"):
        source = paper_folder / f"{doc_id}{ext}"
        if source.exists():
            return source.with_suffix(".bib")
    # Return default even if source doesn't exist
    return paper_folder / f"{doc_id}.bib"
