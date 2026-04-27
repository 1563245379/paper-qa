"""Tests for the ParserDispatcher."""
from __future__ import annotations

from pathlib import Path

import pytest

from server.parsers import ParserDispatcher
from server.parsers.base import BaseParser

# Map engine names to (module_path, class_name) for lazy imports.
_MODULE_MAP: dict[str, tuple[str, str]] = {
    "pymupdf": ("server.parsers.pymupdf_parser", "PyMuPDFParser"),
    "pypdf": ("server.parsers.pypdf_parser", "PyPDFParser"),
    "nemotron": ("server.parsers.nemotron_parser", "NemotronParser"),
}


def _import_parser_cls(engine: str):
    """Import and return a parser class, skipping the test if unavailable."""
    module_path, class_name = _MODULE_MAP[engine]
    try:
        module = __import__(module_path, fromlist=[class_name])
    except ImportError as exc:
        pytest.skip(f"Cannot import {module_path}: {exc}")
    return getattr(module, class_name)


class TestParserDispatcher:
    """Tests for ParserDispatcher engine selection and delegation."""

    def test_returns_pymupdf_parser(self):
        """Test dispatcher returns PyMuPDFParser for 'pymupdf' engine."""
        PyMuPDFParser = _import_parser_cls("pymupdf")
        dispatcher = ParserDispatcher(engine="pymupdf")
        parser = dispatcher.get_parser()
        assert isinstance(parser, PyMuPDFParser)

    def test_returns_pypdf_parser(self):
        """Test dispatcher returns PyPDFParser for 'pypdf' engine."""
        PyPDFParser = _import_parser_cls("pypdf")
        dispatcher = ParserDispatcher(engine="pypdf")
        parser = dispatcher.get_parser()
        assert isinstance(parser, PyPDFParser)

    def test_returns_nemotron_parser(self):
        """Test dispatcher returns NemotronParser for 'nemotron' engine."""
        NemotronParser = _import_parser_cls("nemotron")
        dispatcher = ParserDispatcher(engine="nemotron")
        parser = dispatcher.get_parser()
        assert isinstance(parser, NemotronParser)

    def test_get_parser_returns_base_parser(self):
        """Test all registered parsers are BaseParser instances."""
        for engine in ("pymupdf", "pypdf", "nemotron"):
            _import_parser_cls(engine)  # skip if backend not installed
            dispatcher = ParserDispatcher(engine=engine)
            assert isinstance(dispatcher.get_parser(), BaseParser)

    def test_unknown_engine_raises_value_error(self):
        """Test dispatcher raises ValueError for an unknown engine."""
        dispatcher = ParserDispatcher(engine="unknown")
        with pytest.raises(ValueError, match="Unknown parser engine: unknown"):
            dispatcher.get_parser()

    def test_supports_delegates_to_pymupdf(self):
        """Test supports() delegates to the PyMuPDF parser."""
        _import_parser_cls("pymupdf")
        dispatcher = ParserDispatcher(engine="pymupdf")
        assert dispatcher.supports(Path("paper.pdf")) is True
        assert dispatcher.supports(Path("notes.txt")) is False

    def test_supports_delegates_to_pypdf(self):
        """Test supports() delegates to the PyPDF parser."""
        _import_parser_cls("pypdf")
        dispatcher = ParserDispatcher(engine="pypdf")
        assert dispatcher.supports(Path("paper.pdf")) is True
        assert dispatcher.supports(Path("notes.txt")) is False

    def test_supports_delegates_to_nemotron(self):
        """Test supports() delegates to the Nemotron parser."""
        _import_parser_cls("nemotron")
        dispatcher = ParserDispatcher(engine="nemotron")
        assert dispatcher.supports(Path("paper.pdf")) is True
        assert dispatcher.supports(Path("notes.txt")) is False

    def test_supports_raises_for_unknown_engine(self):
        """Test supports() raises ValueError for an unknown engine."""
        dispatcher = ParserDispatcher(engine="nonexistent")
        with pytest.raises(ValueError, match="Unknown parser engine: nonexistent"):
            dispatcher.supports(Path("paper.pdf"))

    def test_same_parser_returned_on_repeated_calls(self):
        """Test get_parser() returns the same cached instance each time."""
        _import_parser_cls("pymupdf")
        dispatcher = ParserDispatcher(engine="pymupdf")
        first = dispatcher.get_parser()
        second = dispatcher.get_parser()
        assert first is second
