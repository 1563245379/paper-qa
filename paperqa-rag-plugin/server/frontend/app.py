"""FastAPI web application for the PaperQA RAG Plugin browser frontend.

Provides routes for:
- Dashboard: overview of indexed documents and index stats
- Document detail: view chunks for a specific document
- Search: query form for searching indexed content
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from server.config import load_config
from server.indexer import EmbeddingClient
from server.retriever import Retriever
from server.storage import StorageLayer

app = FastAPI(title="PaperQA RAG")

BASE_DIR = Path(__file__).parent
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# Mount static files
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request) -> HTMLResponse:
    """Render the dashboard with all indexed documents and stats."""
    config = load_config()
    storage = StorageLayer(config.index.storage_path)
    chunks = storage.load_chunks()
    meta = storage.load_meta()

    docs: dict[str, dict] = {}
    for c in chunks:
        doc_id = c.metadata.doc_id
        if doc_id not in docs:
            docs[doc_id] = {
                "doc_id": doc_id,
                "title": c.metadata.title or c.metadata.filename,
                "authors": c.metadata.authors,
                "year": c.metadata.year,
                "chunk_count": 0,
            }
        docs[doc_id]["chunk_count"] += 1

    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {"docs": list(docs.values()), "meta": meta},
    )


@app.get("/doc/{doc_id}", response_class=HTMLResponse)
async def doc_detail(request: Request, doc_id: str) -> HTMLResponse:
    """Render the detail page for a specific document."""
    config = load_config()
    storage = StorageLayer(config.index.storage_path)
    chunks = storage.load_chunks()
    doc_chunks = [c for c in chunks if c.metadata.doc_id == doc_id]

    if not doc_chunks:
        return HTMLResponse("Document not found", status_code=404)

    doc_info = {
        "doc_id": doc_id,
        "title": doc_chunks[0].metadata.title or doc_chunks[0].metadata.filename,
        "authors": doc_chunks[0].metadata.authors,
        "year": doc_chunks[0].metadata.year,
    }
    return templates.TemplateResponse(
        request,
        "detail.html",
        {"doc": doc_info, "chunks": doc_chunks},
    )


@app.get("/search", response_class=HTMLResponse)
async def search_page(request: Request, q: str = "") -> HTMLResponse:
    """Render the search page with query results."""
    results = []
    if q:
        config = load_config()
        storage = StorageLayer(config.index.storage_path)
        embedding_client = EmbeddingClient(config.embedding)
        retriever = Retriever(storage, embedding_client, config.retrieval)
        result = await retriever.search(q, top_k=10, mmr_lambda=config.retrieval.mmr_lambda)
        results = result.chunks

    return templates.TemplateResponse(
        request,
        "search.html",
        {"query": q, "results": results},
    )


def run_frontend(host: str = "localhost", port: int = 8765) -> None:
    """Start the frontend server using uvicorn.

    Args:
        host: Bind address (default: localhost).
        port: Bind port (default: 8765).
    """
    import uvicorn

    uvicorn.run(app, host=host, port=port)
