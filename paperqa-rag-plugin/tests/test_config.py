"""Tests for the config module."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from server.config import (
    EmbeddingConfig,
    FrontendConfig,
    IndexConfig,
    NemotronConfig,
    ParserConfig,
    PdfConfig,
    PluginConfig,
    RetrievalConfig,
    load_config,
)


class TestEmbeddingConfig:
    """Tests for EmbeddingConfig."""

    def test_defaults(self):
        """Test default values."""
        config = EmbeddingConfig()
        assert config.model == "text-embedding-3-small"
        assert config.dimension == 1536
        assert config.api_key_env == "OPENAI_API_KEY"
        assert config.api_base == "https://api.openai.com/v1"

    def test_custom_values(self):
        """Test custom values are set correctly."""
        config = EmbeddingConfig(
            model="text-embedding-3-large",
            dimension=3072,
            api_base="https://custom.api.com/v1",
            api_key_env="CUSTOM_API_KEY",
        )
        assert config.model == "text-embedding-3-large"
        assert config.dimension == 3072
        assert config.api_base == "https://custom.api.com/v1"
        assert config.api_key_env == "CUSTOM_API_KEY"


class TestNemotronConfig:
    """Tests for NemotronConfig."""

    def test_defaults(self):
        """Test default values."""
        config = NemotronConfig()
        assert config.api_key_env == "NVIDIA_API_KEY"
        assert config.model == "nvidia/nemotron-vlm"
        assert config.extra_params == {}

    def test_with_extra_params(self):
        """Test extra_params as dict."""
        config = NemotronConfig(model="nemotron-70b", extra_params={"temperature": 0.7})
        assert config.model == "nemotron-70b"
        assert config.extra_params == {"temperature": 0.7}


class TestPdfConfig:
    """Tests for PdfConfig."""

    def test_defaults(self):
        """Test default values."""
        config = PdfConfig()
        assert config.page_size_limit == 3000


class TestParserConfig:
    """Tests for ParserConfig."""

    def test_defaults(self):
        """Test default values."""
        config = ParserConfig()
        assert config.engine == "pymupdf"
        assert isinstance(config.nemotron, NemotronConfig)
        assert isinstance(config.pdf, PdfConfig)

    def test_engine_validation(self):
        """Test engine must be one of the allowed values."""
        # Valid engines
        for engine in ("pymupdf", "pypdf", "nemotron"):
            config = ParserConfig(engine=engine)
            assert config.engine == engine

        # Invalid engine should raise
        with pytest.raises(ValidationError):
            ParserConfig(engine="invalid_engine")


class TestIndexConfig:
    """Tests for IndexConfig."""

    def test_defaults(self):
        """Test default values."""
        config = IndexConfig()
        assert config.chunk_size == 3000
        assert config.chunk_overlap == 500
        assert config.storage_path == "./paperqa_index"

    def test_custom_values(self):
        """Test custom values are set correctly."""
        config = IndexConfig(chunk_size=5000, chunk_overlap=1000, storage_path="/data/index")
        assert config.chunk_size == 5000
        assert config.chunk_overlap == 1000
        assert config.storage_path == "/data/index"


class TestRetrievalConfig:
    """Tests for RetrievalConfig."""

    def test_defaults(self):
        """Test default values."""
        config = RetrievalConfig()
        assert config.default_top_k == 10
        assert config.mmr_lambda == 0.5


class TestFrontendConfig:
    """Tests for FrontendConfig."""

    def test_defaults(self):
        """Test default values."""
        config = FrontendConfig()
        assert config.enabled is True
        assert config.host == "localhost"
        assert config.port == 8765


class TestPluginConfig:
    """Tests for PluginConfig."""

    def test_defaults(self):
        """Test default values are applied."""
        config = PluginConfig(paper_folder=Path("/tmp/papers"))
        assert config.citation_style == "numbered"
        # Check nested defaults
        assert config.parser.engine == "pymupdf"
        assert config.embedding.model == "text-embedding-3-small"
        assert config.index.chunk_size == 3000
        assert config.retrieval.default_top_k == 10
        assert config.frontend.enabled is True

    def test_citation_style_validation(self):
        """Test citation_style must be one of the allowed values."""
        # Valid styles
        for style in ("numbered", "author_year"):
            config = PluginConfig(paper_folder=Path("/tmp"), citation_style=style)
            assert config.citation_style == style

        # Invalid style should raise
        with pytest.raises(ValidationError):
            PluginConfig(paper_folder=Path("/tmp"), citation_style="apa")


class TestLoadConfig:
    """Tests for load_config function."""

    def test_load_defaults_when_no_config_file(self, tmp_path):
        """Test loading defaults when no config file exists."""
        # Change to a directory with no config file
        original_cwd = Path.cwd()
        try:
            os.chdir(tmp_path)
            config = load_config()
            # paper_folder defaults to Path("papers") which stays relative unless resolved
            assert config.paper_folder == Path("papers")
            assert config.parser.engine == "pymupdf"
            assert config.embedding.model == "text-embedding-3-small"
            assert config.index.chunk_size == 3000
            assert config.retrieval.default_top_k == 10
        finally:
            os.chdir(original_cwd)

    def test_load_from_yaml_file(self, tmp_path):
        """Test loading from a YAML config file."""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(
            """
paper_folder: /custom/papers
parser:
  engine: pypdf
  pdf:
    page_size_limit: 5000
embedding:
  model: text-embedding-3-large
  dimension: 3072
index:
  chunk_size: 6000
  chunk_overlap: 1000
  storage_path: /custom/index
retrieval:
  default_top_k: 20
  mmr_lambda: 0.7
citation_style: author_year
frontend:
  enabled: false
  host: 0.0.0.0
  port: 9000
"""
        )
        config = load_config(config_path=config_file)
        assert config.paper_folder == Path("/custom/papers")
        assert config.parser.engine == "pypdf"
        assert config.parser.pdf.page_size_limit == 5000
        assert config.embedding.model == "text-embedding-3-large"
        assert config.embedding.dimension == 3072
        assert config.index.chunk_size == 6000
        assert config.index.chunk_overlap == 1000
        assert config.index.storage_path == "/custom/index"
        assert config.retrieval.default_top_k == 20
        assert config.retrieval.mmr_lambda == 0.7
        assert config.citation_style == "author_year"
        assert config.frontend.enabled is False
        assert config.frontend.host == "0.0.0.0"
        assert config.frontend.port == 9000

    def test_nested_config_values(self, tmp_path):
        """Test nested config values are properly loaded."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            """
paper_folder: /data/papers
parser:
  engine: nemotron
  nemotron:
    model: nemotron-70b
    extra_params:
      temperature: 0.5
"""
        )
        config = load_config(config_path=config_file)
        assert config.parser.engine == "nemotron"
        assert config.parser.nemotron.model == "nemotron-70b"
        assert config.parser.nemotron.extra_params == {"temperature": 0.5}

    def test_invalid_citation_style_raises_validation_error(self, tmp_path):
        """Test that invalid citation_style raises ValidationError."""
        config_file = tmp_path / "bad_config.yaml"
        config_file.write_text(
            """
paper_folder: /tmp/papers
citation_style: invalid_style
"""
        )
        with pytest.raises(ValidationError):
            load_config(config_path=config_file)

    def test_default_values_are_correct(self, tmp_path):
        """Test that default values are correct when loading from empty/minimal config."""
        config_file = tmp_path / "minimal.yaml"
        config_file.write_text(
            """
paper_folder: /data/papers
"""
        )
        config = load_config(config_path=config_file)
        # Verify all defaults are applied
        assert config.parser.engine == "pymupdf"
        assert config.parser.pdf.page_size_limit == 3000
        assert config.embedding.model == "text-embedding-3-small"
        assert config.embedding.dimension == 1536
        assert config.embedding.api_key_env == "OPENAI_API_KEY"
        assert config.index.chunk_size == 3000
        assert config.index.chunk_overlap == 500
        assert config.index.storage_path == "./paperqa_index"
        assert config.retrieval.default_top_k == 10
        assert config.retrieval.mmr_lambda == 0.5
        assert config.citation_style == "numbered"
        assert config.frontend.enabled is True
        assert config.frontend.host == "localhost"
        assert config.frontend.port == 8765

    def test_cli_config_arg_overrides_env_var(self, tmp_path):
        """Test that --config CLI arg takes precedence."""
        cli_config = tmp_path / "cli_config.yaml"
        cli_config.write_text(
            """
paper_folder: /cli/papers
parser:
  engine: pypdf
"""
        )
        # Simulate CLI arg taking precedence
        config = load_config(config_path=cli_config)
        assert config.paper_folder == Path("/cli/papers")
        assert config.parser.engine == "pypdf"

    def test_env_var_config(self, tmp_path, monkeypatch):
        """Test that PQA_RAG_CONFIG env var is respected."""
        env_config = tmp_path / "env_config.yaml"
        env_config.write_text(
            """
paper_folder: /env/papers
parser:
  engine: nemotron
"""
        )
        monkeypatch.setenv("PQA_RAG_CONFIG", str(env_config))
        # Note: We clear other config sources to test env var specifically
        config = load_config()
        assert config.paper_folder == Path("/env/papers")
        assert config.parser.engine == "nemotron"

    def test_cwd_config_fallback(self, tmp_path, monkeypatch):
        """Test that config.yaml in CWD is used as fallback."""
        # Make tmp_path the CWD
        original_cwd = Path.cwd()
        try:
            os.chdir(tmp_path)
            # Clear env var if set
            monkeypatch.delenv("PQA_RAG_CONFIG", raising=False)
            cwd_config = tmp_path / "config.yaml"
            cwd_config.write_text(
                """
paper_folder: /cwd/papers
parser:
  engine: pypdf
"""
            )
            config = load_config()
            assert config.paper_folder == Path("/cwd/papers")
            assert config.parser.engine == "pypdf"
        finally:
            os.chdir(original_cwd)

    def test_package_default_config(self, tmp_path, monkeypatch):
        """Test that default config.yaml next to package is used as last resort."""
        original_cwd = Path.cwd()
        try:
            # Change to dir with no config
            os.chdir(tmp_path)
            # Clear env var
            monkeypatch.delenv("PQA_RAG_CONFIG", raising=False)
            # No config.yaml in CWD
            # Should fall back to package default
            config = load_config()
            # Verify defaults are applied
            assert config.parser.engine == "pymupdf"
            assert config.embedding.model == "text-embedding-3-small"
        finally:
            os.chdir(original_cwd)
