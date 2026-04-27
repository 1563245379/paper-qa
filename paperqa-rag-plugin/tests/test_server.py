"""Tests for the server.server module - MCP Server entry point.

Validates:
- Tool schemas are correct (name, description, inputSchema)
- list_tools returns exactly 2 tools
- call_tool raises ValueError for unknown tool
- Tool names are exactly "index_folder" and "query_index"
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from mcp.types import Tool


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _get_list_tools_result():
    """Call list_tools on the actual server and return the result."""
    from server.server import list_tools

    return await list_tools()


async def _get_call_tool_result(name: str, arguments: dict):
    """Call call_tool on the actual server (with heavy mocking) and return result."""
    from server.server import call_tool

    return await call_tool(name, arguments)


# ---------------------------------------------------------------------------
# Test: list_tools returns 2 tools
# ---------------------------------------------------------------------------


class TestListToolsCount:
    """list_tools must return exactly two tools."""

    @pytest.mark.asyncio
    async def test_returns_two_tools(self) -> None:
        result = await _get_list_tools_result()
        assert isinstance(result, list)
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_all_items_are_tool_instances(self) -> None:
        result = await _get_list_tools_result()
        for item in result:
            assert isinstance(item, Tool)


# ---------------------------------------------------------------------------
# Test: tool names are exactly "index_folder" and "query_index"
# ---------------------------------------------------------------------------


class TestToolNames:
    """Tool names must be exactly the two expected strings."""

    @pytest.mark.asyncio
    async def test_index_folder_present(self) -> None:
        result = await _get_list_tools_result()
        names = [t.name for t in result]
        assert "index_folder" in names

    @pytest.mark.asyncio
    async def test_query_index_present(self) -> None:
        result = await _get_list_tools_result()
        names = [t.name for t in result]
        assert "query_index" in names

    @pytest.mark.asyncio
    async def test_no_extra_tools(self) -> None:
        result = await _get_list_tools_result()
        names = sorted(t.name for t in result)
        assert names == ["index_folder", "query_index"]


# ---------------------------------------------------------------------------
# Test: tool schemas are correct
# ---------------------------------------------------------------------------


class TestToolSchemas:
    """Validate name, description, and inputSchema for each tool."""

    @pytest.mark.asyncio
    async def test_index_folder_has_description(self) -> None:
        result = await _get_list_tools_result()
        tool = next(t for t in result if t.name == "index_folder")
        assert tool.description is not None
        assert isinstance(tool.description, str)
        assert len(tool.description) > 0

    @pytest.mark.asyncio
    async def test_index_folder_input_schema(self) -> None:
        result = await _get_list_tools_result()
        tool = next(t for t in result if t.name == "index_folder")
        schema = tool.inputSchema
        assert schema["type"] == "object"
        assert "path" in schema["properties"]
        assert schema["properties"]["path"]["type"] == "string"
        assert "required" not in schema or "path" not in schema.get("required", [])

    @pytest.mark.asyncio
    async def test_query_index_has_description(self) -> None:
        result = await _get_list_tools_result()
        tool = next(t for t in result if t.name == "query_index")
        assert tool.description is not None
        assert isinstance(tool.description, str)
        assert len(tool.description) > 0

    @pytest.mark.asyncio
    async def test_query_index_input_schema(self) -> None:
        result = await _get_list_tools_result()
        tool = next(t for t in result if t.name == "query_index")
        schema = tool.inputSchema
        assert schema["type"] == "object"
        assert "query" in schema["properties"]
        assert schema["properties"]["query"]["type"] == "string"
        assert "query" in schema.get("required", [])

    @pytest.mark.asyncio
    async def test_query_index_optional_params_in_schema(self) -> None:
        result = await _get_list_tools_result()
        tool = next(t for t in result if t.name == "query_index")
        schema = tool.inputSchema
        assert "top_k" in schema["properties"]
        assert schema["properties"]["top_k"]["type"] == "integer"
        assert "mmr_lambda" in schema["properties"]
        assert schema["properties"]["mmr_lambda"]["type"] == "number"


# ---------------------------------------------------------------------------
# Test: call_tool raises ValueError for unknown tool
# ---------------------------------------------------------------------------


class TestCallToolUnknownTool:
    """call_tool must raise ValueError for an unknown tool name."""

    @pytest.mark.asyncio
    async def test_raises_value_error_for_unknown_tool(self) -> None:
        with pytest.raises(ValueError, match="Unknown tool"):
            with patch("server.server.load_config"):
                await _get_call_tool_result("nonexistent_tool", {})

    @pytest.mark.asyncio
    async def test_raises_value_error_for_random_name(self) -> None:
        with pytest.raises(ValueError, match="Unknown tool"):
            with patch("server.server.load_config"):
                await _get_call_tool_result("ask_question", {"query": "test"})


# ---------------------------------------------------------------------------
# Test: call_tool dispatches correctly (mocked internals)
# ---------------------------------------------------------------------------


class TestCallToolDispatch:
    """Verify call_tool routes to the right handler."""

    @pytest.mark.asyncio
    async def test_index_folder_returns_text(self) -> None:
        from server.models import IndexStats

        mock_stats = IndexStats(
            total_docs=5,
            total_chunks=20,
            skipped_files=2,
            index_time=1.23,
            file_hashes={},
        )

        with (
            patch("server.server.load_config"),
            patch("server.server.StorageLayer"),
            patch("server.server.EmbeddingClient"),
            patch("server.server.Indexer") as mock_indexer_cls,
            patch("server.server.Retriever"),
        ):
            mock_indexer = AsyncMock()
            mock_indexer.force_rebuild = AsyncMock(return_value=mock_stats)
            mock_indexer_cls.return_value = mock_indexer

            result = await _get_call_tool_result("index_folder", {})

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["type"] == "text"
        assert "5 docs" in result[0]["text"]
        assert "20 chunks" in result[0]["text"]
        assert "2 skipped" in result[0]["text"]

    @pytest.mark.asyncio
    async def test_query_index_returns_text(self) -> None:
        from server.models import ChunkMetadata, QueryResult, ScoredChunk

        mock_result = QueryResult(
            query="test query",
            chunks=[
                ScoredChunk(
                    chunk_id="c0",
                    text="Some relevant text from a paper that is long enough to test truncation",
                    score=0.95,
                    metadata=ChunkMetadata(
                        doc_id="doc1",
                        filename="paper.pdf",
                        title="A Great Paper",
                        page=3,
                    ),
                ),
            ],
            total_indexed_docs=1,
            total_indexed_chunks=5,
        )

        with (
            patch("server.server.load_config"),
            patch("server.server.StorageLayer"),
            patch("server.server.EmbeddingClient"),
            patch("server.server.Indexer") as mock_indexer_cls,
            patch("server.server.Retriever") as mock_retriever_cls,
        ):
            mock_indexer = AsyncMock()
            mock_indexer.index_folder = AsyncMock()
            mock_indexer_cls.return_value = mock_indexer

            mock_retriever = AsyncMock()
            mock_retriever.search = AsyncMock(return_value=mock_result)
            mock_retriever_cls.return_value = mock_retriever

            result = await _get_call_tool_result(
                "query_index", {"query": "test query"}
            )

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["type"] == "text"
        assert "Found 1 results" in result[0]["text"]
        assert "score=0.950" in result[0]["text"]
        assert "A Great Paper" in result[0]["text"]

    @pytest.mark.asyncio
    async def test_index_folder_with_path_argument(self) -> None:
        from server.models import IndexStats

        mock_stats = IndexStats(
            total_docs=1,
            total_chunks=1,
            skipped_files=0,
            index_time=0.5,
            file_hashes={},
        )

        with (
            patch("server.server.load_config"),
            patch("server.server.StorageLayer"),
            patch("server.server.EmbeddingClient"),
            patch("server.server.Indexer") as mock_indexer_cls,
            patch("server.server.Retriever"),
        ):
            mock_indexer = AsyncMock()
            mock_indexer.force_rebuild = AsyncMock(return_value=mock_stats)
            mock_indexer_cls.return_value = mock_indexer

            result = await _get_call_tool_result(
                "index_folder", {"path": "/some/folder"}
            )

        mock_indexer.force_rebuild.assert_awaited_once_with(Path("/some/folder"))
        assert result[0]["type"] == "text"
