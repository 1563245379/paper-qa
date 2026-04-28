"""FastAPI web application for the PaperQA RAG Plugin browser frontend.

Provides routes for:
- Dashboard: overview of indexed documents and index stats
- Document detail: view chunks and metadata for a specific document
- Search: query form for searching indexed content
- Import: upload PDFs with optional BibTeX citations
- Reindex: trigger full re-vectorization
- Metadata: view, edit, and import BibTeX for documents
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from server.bibtex import find_sidecar_path, generate_bibtex, parse_bibtex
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
        "filename": doc_chunks[0].metadata.filename,
    }

    # Load BibTeX sidecar
    bib_path = find_sidecar_path(config.paper_folder, doc_id)
    bibtex = ""
    if bib_path and bib_path.exists():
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


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

@app.post("/api/upload")
async def upload_papers(
    files: list[UploadFile] = File(...),
    bibtex: str = Form(""),
) -> JSONResponse:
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

    if bibtex.strip() and saved:
        for fname in saved:
            stem = Path(fname).stem
            bib_path = paper_folder / f"{stem}.bib"
            bib_path.write_text(bibtex.strip(), encoding="utf-8")

    if not saved:
        return JSONResponse({"error": "No supported files uploaded"}, status_code=400)

    return JSONResponse({"saved": saved, "count": len(saved)})


@app.post("/api/reindex")
async def reindex() -> JSONResponse:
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
    config = load_config()
    paper_folder = config.paper_folder

    deleted = []
    for ext in (".pdf", ".txt", ".md", ".bib"):
        p = paper_folder / f"{doc_id}{ext}"
        if p.exists():
            p.unlink()
            deleted.append(p.name)

    if not deleted:
        return JSONResponse({"error": "Document not found"}, status_code=404)

    indexer = Indexer(config)
    stats = await indexer.force_rebuild()
    return JSONResponse({
        "deleted": deleted,
        "total_docs": stats.total_docs,
        "total_chunks": stats.total_chunks,
    })


@app.get("/api/doc/{doc_id}/metadata")
async def get_metadata(doc_id: str) -> JSONResponse:
    """Return current document metadata as JSON."""
    config = load_config()
    storage = StorageLayer(config.index.storage_path)
    chunks = storage.load_chunks()
    doc_chunks = [c for c in chunks if c.metadata.doc_id == doc_id]

    if not doc_chunks:
        return JSONResponse({"error": "Document not found"}, status_code=404)

    first = doc_chunks[0].metadata
    bib_path = find_sidecar_path(config.paper_folder, doc_id)
    bibtex = ""
    if bib_path and bib_path.exists():
        bibtex = bib_path.read_text(encoding="utf-8", errors="ignore")

    return JSONResponse({
        "doc_id": doc_id,
        "title": first.title or first.filename,
        "authors": ", ".join(first.authors) if first.authors else "",
        "year": first.year,
        "filename": first.filename,
        "bibtex": bibtex,
    })


@app.post("/api/doc/{doc_id}/metadata")
async def save_metadata(
    doc_id: str,
    title: str = Form(""),
    authors: str = Form(""),
    year: str = Form(""),
    bibtex: str = Form(""),
    reindex_flag: str = Form("true"),
) -> JSONResponse:
    """Save metadata for a document.

    If BibTeX text is provided, it takes priority and auto-fills
    title/authors/year. Otherwise, the manual fields are used to
    generate a BibTeX entry saved as a .bib sidecar.
    """
    config = load_config()
    paper_folder = config.paper_folder

    if bibtex.strip():
        # BibTeX provided — parse it and use its values
        parsed = parse_bibtex(bibtex.strip())
        final_title = parsed.get("title") or title.strip() or None
        final_authors = parsed.get("authors", [])
        if not final_authors and authors.strip():
            final_authors = [a.strip() for a in authors.split(",") if a.strip()]
        final_year = parsed.get("year")
        if not final_year and year.strip() and year.strip().isdigit():
            final_year = int(year.strip())
        bib_text = bibtex.strip()
    else:
        # Manual fields only
        final_title = title.strip() or None
        final_authors = [a.strip() for a in authors.split(",") if a.strip()]
        final_year = int(year.strip()) if year.strip() and year.strip().isdigit() else None
        bib_text = generate_bibtex(doc_id, final_title, final_authors, final_year)

    # Write .bib sidecar
    bib_path = find_sidecar_path(paper_folder, doc_id)
    if bib_path:
        bib_path.parent.mkdir(parents=True, exist_ok=True)
        bib_path.write_text(bib_text, encoding="utf-8")

    # Reindex to propagate metadata into chunks
    stats = {"total_docs": 0, "total_chunks": 0}
    if reindex_flag.lower() == "true":
        indexer = Indexer(config)
        result = await indexer.force_rebuild()
        stats = {
            "total_docs": result.total_docs,
            "total_chunks": result.total_chunks,
        }

    return JSONResponse({
        "saved": True,
        "title": final_title,
        "authors": final_authors,
        "year": final_year,
        "bibtex": bib_text,
        **stats,
    })


def run_frontend(host: str = "localhost", port: int = 8765) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)
