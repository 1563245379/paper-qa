"""Configuration module for the PaperQA RAG Plugin.

Defines a Pydantic settings hierarchy for all plugin components:
- EmbeddingConfig: embedding model settings
- NemotronConfig: Nemotron VLM parser settings
- PdfConfig: PDF parser settings
- ParserConfig: parser selection and nested settings
- IndexConfig: chunking and storage settings
- RetrievalConfig: retrieval strategy settings
- FrontendConfig: web UI settings
- PluginConfig: top-level settings with env var support

Config file search order:
1. Explicit config_path argument (e.g. --config CLI arg)
2. PQA_RAG_CONFIG environment variable
3. config.yaml in current working directory
4. Default config.yaml next to the server package
5. Built-in defaults (no file needed)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Literal, Optional

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class EmbeddingConfig(BaseModel):
    """Configuration for the embedding model."""

    model: str = "text-embedding-3-small"
    api_base: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    dimension: int = 1536


class NemotronConfig(BaseModel):
    """Configuration for the Nemotron VLM parser."""

    api_key_env: str = "NVIDIA_API_KEY"
    model: str = "nvidia/nemotron-parse"
    extra_params: Dict[str, object] = Field(default_factory=dict)


class PdfConfig(BaseModel):
    """Configuration for PDF parsing."""

    page_size_limit: int = 3000


class ParserConfig(BaseModel):
    """Configuration for document parsing."""

    engine: Literal["pymupdf", "pypdf", "nemotron"] = "pymupdf"
    nemotron: NemotronConfig = Field(default_factory=NemotronConfig)
    pdf: PdfConfig = Field(default_factory=PdfConfig)


class IndexConfig(BaseModel):
    """Configuration for indexing and chunking."""

    chunk_size: int = 3000
    chunk_overlap: int = 500
    storage_path: str = "./paperqa_index"


class RetrievalConfig(BaseModel):
    """Configuration for retrieval strategy."""

    default_top_k: int = 10
    mmr_lambda: float = 0.5


class FrontendConfig(BaseModel):
    """Configuration for the web frontend."""

    enabled: bool = True
    host: str = "localhost"
    port: int = 8765


class PluginConfig(BaseSettings):
    """Top-level plugin configuration.

    Supports loading from environment variables with prefix PQA_RAG_.
    For example, PQA_RAG_PAPER_FOLDER sets paper_folder.
    """

    paper_folder: Path = Field(default=Path("./papers"))
    parser: ParserConfig = Field(default_factory=ParserConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    citation_style: Literal["numbered", "author_year"] = "numbered"
    frontend: FrontendConfig = Field(default_factory=FrontendConfig)

    model_config = {"env_prefix": "PQA_RAG_"}


def _resolve_config_path(
    config_path: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve the config file path using the search order.

    Search order:
    1. Explicit config_path argument
    2. PQA_RAG_CONFIG environment variable
    3. config.yaml in current working directory
    4. config.yaml next to the server package (server/ directory)

    Returns None if no config file is found.
    """
    # 1. Explicit path
    if config_path is not None:
        if config_path.is_file():
            return config_path
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # 2. PQA_RAG_CONFIG env var
    env_config = os.environ.get("PQA_RAG_CONFIG")
    if env_config is not None:
        env_path = Path(env_config)
        if env_path.is_file():
            return env_path
        raise FileNotFoundError(
            f"Config file from PQA_RAG_CONFIG not found: {env_path}"
        )

    # 3. config.yaml in CWD
    cwd_config = Path.cwd() / "config.yaml"
    if cwd_config.is_file():
        return cwd_config

    # 4. config.yaml next to the server package
    server_dir = Path(__file__).parent
    pkg_config = server_dir / "config.yaml"
    if pkg_config.is_file():
        return pkg_config

    # No config file found; use defaults
    return None


def load_config(
    config_path: Optional[Path] = None,
) -> PluginConfig:
    """Load plugin configuration from a YAML file or defaults.

    Args:
        config_path: Optional explicit path to a config file. If provided,
            this takes priority over all other resolution methods.

    Returns:
        A fully populated PluginConfig instance.
    """
    resolved = _resolve_config_path(config_path)

    if resolved is not None:
        with open(resolved, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return PluginConfig(**data)

    # No config file found; use defaults
    return PluginConfig()
