"""MCP Server entry point for the PaperQA RAG Plugin.

Exposes two tools over stdio transport:
- index_folder: Force rebuild the document index from a folder of papers.
- query_index: Query the document index with MMR-diversified retrieval.

Uses the ``mcp`` Python SDK (version 1.x) with stdio transport
for Claude Code communication.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import anyio
from mcp.server import Server
from mcp.server.stdio import stdio_server

from server.config import load_config
from server.indexer import EmbeddingClient, Indexer
from server.retriever import Retriever
from server.storage import StorageLayer

logger = logging.getLogger(__name__)

server = Server("paperqa-rag")


@server.list_tools()
async def list_tools():
    from mcp.types import Tool

    return [
        Tool(
            name="index_folder",
            description=(
                "Force rebuild the document index from a folder of papers. "
                "Call only when the user explicitly requests reindexing."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Path to folder to index. "
                            "Uses config default if omitted."
                        ),
                    },
                },
            },
        ),
        Tool(
            name="query_index",
            description=(
                "Query the document index. Returns scored, diversified text "
                "chunks with metadata. Automatically reindexes if files "
                "changed since last query."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query string",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return",
                    },
                    "mmr_lambda": {
                        "type": "number",
                        "description": (
                            "MMR diversification "
                            "(0=pure diversity, 1=pure relevance)"
                        ),
                    },
                },
                "required": ["query"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict):
    config = load_config()
    storage = StorageLayer(config.index.storage_path)
    embedding_client = EmbeddingClient(config.embedding)
    indexer = Indexer(config)
    retriever = Retriever(storage, embedding_client, config.retrieval)

    if name == "index_folder":
        path = Path(arguments["path"]) if arguments.get("path") else None
        stats = await indexer.force_rebuild(path)
        return [
            {
                "type": "text",
                "text": (
                    f"Rebuilt index: {stats.total_docs} docs, "
                    f"{stats.total_chunks} chunks, "
                    f"{stats.skipped_files} skipped, "
                    f"{stats.index_time:.2f}s"
                ),
            }
        ]

    elif name == "query_index":
        query = arguments["query"]
        top_k = arguments.get("top_k")
        mmr_lambda = arguments.get("mmr_lambda")
        # Lazy change detection: reindex if files changed
        await indexer.index_folder()
        result = await retriever.search(query, top_k, mmr_lambda)
        lines = [
            f"Found {len(result.chunks)} results from "
            f"{result.total_indexed_docs} docs "
            f"({result.total_indexed_chunks} chunks):"
        ]
        for i, c in enumerate(result.chunks):
            title = c.metadata.title or c.metadata.filename
            page = c.metadata.page or "?"
            lines.append(
                f"\n[{i + 1}] score={c.score:.3f} | {title} p.{page}\n"
                f"{c.text[:300]}..."
            )
        return [{"type": "text", "text": "\n".join(lines)}]

    raise ValueError(f"Unknown tool: {name}")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args, _ = parser.parse_known_args()

    import os

    if args.config:
        os.environ["PQA_RAG_CONFIG"] = args.config

    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    anyio.run(main)
