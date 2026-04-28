"""FastAPI web application for the PaperQA RAG Plugin browser frontend.

Provides routes for:
- Dashboard: overview of indexed documents and index stats
- Document detail: view chunks and metadata for a specific document
- Search: query form for searching indexed content
- Import: upload PDFs with optional BibTeX citations
- Reindex: trigger full re-vectorization
"""
from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from server.bibtex import parse_bibtex
from server.config import load_config
from server.indexer import EmbeddingClient, Indexer
from server.retriever import Retriever
from server.storage import StorageLayer

app = FastAPI(title="PaperQA RAG")

BASE_DIR = Path(__file__).parent
templates = Jinja2Templates(directory=BASE_DIR / "templates")

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request) -> HTMLResponse:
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

    # Check for BibTeX sidecar
    paper_folder = config.paper_folder
    bib_path = paper_folder / f"{doc_id}.bib"
    bibtex = ""
    if bib_path.exists():
        bibtex = bib_path.read_text(encoding="utf-8", errors="ignore")

    return templates.TemplateResponse(
        request,
        "detail.html",
        {"doc": doc_info, "chunks": doc_chunks, "bibtex": bibtex},
    )


@app.get("/search", response_class=HTMLResponse)
async def search_page(request: Request, q: str = "") -> HTMLResponse:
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


@app.get("/import", response_class=HTMLResponse)
async def import_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "import.html", {})


@app.post("/api/upload")
async def upload_papers(
    files: list[UploadFile] = File(...),
    bibtex: str = Form(""),
) -> JSONResponse:
    """Upload one or more PDF files with optional BibTeX to the paper folder."""
    config = load_config()
    paper_folder = config.paper_folder
    paper_folder.mkdir(parents=True, exist_ok=True)

    saved = []
    for f in files:
        if not f.filename:
            continue
        suffix = Path(f.filename).suffix.lower()
        if suffix not in (".pdf", ".txt", ".md"):
            continue
        dest = paper_folder / f.filename
        content = await f.read()
        dest.write_bytes(content)
        saved.append(f.filename)

    # Save BibTeX if provided — write to a sidecar .bib per uploaded file
    if bibtex.strip() and saved:
        # Parse the BibTeX to figure out associations
        bib_data = parse_bibtex(bibtex.strip())
        for fname in saved:
            stem = Path(fname).stem
            bib_path = paper_folder / f"{stem}.bib"
            bib_path.write_text(bibtex.strip(), encoding="utf-8")

    if not saved:
        return JSONResponse({"error": "No supported files uploaded"}, status_code=400)

    return JSONResponse({"saved": saved, "count": len(saved)})


@app.post("/api/reindex")
async def reindex() -> JSONResponse:
    """Trigger a full re-vectorization of the paper folder."""
    config = load_config()
    indexer = Indexer(config)
    stats = await indexer.force_rebuild()
    return JSONResponse({
        "total_docs": stats.total_docs,
        "total_chunks": stats.total_chunks,
        "skipped_files": stats.skipped_files,
        "index_time": round(stats.index_time, 2),
    })


@app.post("/api/doc/{doc_id}/delete")
async def delete_doc(doc_id: str) -> JSONResponse:
    """Delete a document's source file and sidecar, then reindex."""
    config = load_config()
    paper_folder = config.paper_folder

    # Find and delete source file + sidecar
    deleted = []
    for ext in (".pdf", ".txt", ".md", ".bib"):
        p = paper_folder / f"{doc_id}{ext}"
        if p.exists():
            p.unlink()
            deleted.append(p.name)

    if not deleted:
        return JSONResponse({"error": "Document not found"}, status_code=404)

    # Reindex after deletion
    indexer = Indexer(config)
    stats = await indexer.force_rebuild()
    return JSONResponse({
        "deleted": deleted,
        "total_docs": stats.total_docs,
        "total_chunks": stats.total_chunks,
    })


def run_frontend(host: str = "localhost", port: int = 8765) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)
