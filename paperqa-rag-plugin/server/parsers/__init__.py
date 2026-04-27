"""Parser dispatcher that selects the right parser based on engine name."""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

from server.parsers.base import BaseParser

if TYPE_CHECKING:
    from server.parsers.nemotron_parser import NemotronParser
    from server.parsers.pymupdf_parser import PyMuPDFParser
    from server.parsers.pypdf_parser import PyPDFParser

__all__ = ["ParserDispatcher"]

# Mapping from engine name to (module path, class name) for lazy loading.
_ENGINE_REGISTRY: dict[str, tuple[str, str]] = {
    "pymupdf": ("server.parsers.pymupdf_parser", "PyMuPDFParser"),
    "pypdf": ("server.parsers.pypdf_parser", "PyPDFParser"),
    "nemotron": ("server.parsers.nemotron_parser", "NemotronParser"),
}


class ParserDispatcher:
    """Selects and delegates to the correct PDF parser implementation.

    Parsers are loaded lazily so that importing this module does not require
    all parser backends (e.g. ``paperqa_pymupdf``) to be installed.

    Args:
        engine: Name of the parser engine to use.  Must be one of
            ``"pymupdf"``, ``"pypdf"``, or ``"nemotron"``.
    """

    def __init__(self, engine: str) -> None:
        self._engine = engine
        self._cached_parser: BaseParser | None = None

    def get_parser(self) -> BaseParser:
        """Return the parser instance for the configured engine.

        The parser class is imported on first access and cached.

        Raises:
            ValueError: If the engine name is not recognized.
        """
        if self._cached_parser is not None:
            return self._cached_parser

        if self._engine not in _ENGINE_REGISTRY:
            raise ValueError(f"Unknown parser engine: {self._engine}")

        module_path, class_name = _ENGINE_REGISTRY[self._engine]
        module = import_module(module_path)
        parser_cls = getattr(module, class_name)
        self._cached_parser = parser_cls()
        return self._cached_parser

    def supports(self, path: Path) -> bool:
        """Delegate ``supports()`` to the selected parser.

        Raises:
            ValueError: If the engine name is not recognized.
        """
        return self.get_parser().supports(path)
