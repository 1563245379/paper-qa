"""Indexer module for the PaperQA RAG Plugin.

Orchestrates document parsing, text chunking, embedding generation,
and FAISS index updates.  Provides incremental indexing via content-hash
change detection so that only new or modified files are processed.

Key classes:
- EmbeddingClient: wraps the OpenAI-compatible embeddings API
- TextChunk: dataclass holding a chunk of parsed document text
- Indexer: main class that drives the indexing pipeline
"""
from __future__ import annotations

import hashlib
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import anyio
import faiss
import numpy as np

from server.bibtex import load_bibtex_sidecar
from server.config import EmbeddingConfig, PluginConfig
from server.models import ChunkMetadata, DocumentMetadata, IndexStats, ScoredChunk
from server.parsers import ParserDispatcher
from server.parsers.base import ParserConfig
from server.storage import StorageLayer


# ---------------------------------------------------------------------------
# Embedding client
# ---------------------------------------------------------------------------

class EmbeddingClient:
    """Wraps the OpenAI embeddings API (sync client in a thread).

    The underlying ``openai.OpenAI`` instance is created lazily so that
    importing this module does not require the key to be present.
    """

    def __init__(self, cfg: EmbeddingConfig) -> None:
        self.cfg = cfg
        self._client: object | None = None

    def _get_client(self):  # noqa: ANN202 – openai.OpenAI is dynamic
        """Return (and lazily create) the OpenAI client."""
        if self._client is None:
            import openai

            self._client = openai.OpenAI(
                api_key=os.environ.get(self.cfg.api_key_env),
                base_url=self.cfg.api_base,
            )
        return self._client

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, returning one vector per text.

        The synchronous OpenAI call is offloaded to a thread via
        ``anyio.to_thread.run_sync`` so it can be awaited from async
        code without blocking the event loop.
        """

        def _sync_call() -> list[list[float]]:
            response = self._get_client().embeddings.create(
                model=self.cfg.model,
                input=texts,
            )
            return [item.embedding for item in response.data]

        return await anyio.to_thread.run_sync(_sync_call)


# ---------------------------------------------------------------------------
# TextChunk dataclass
# ---------------------------------------------------------------------------

@dataclass
class TextChunk:
    """A chunk of parsed document text together with its metadata."""

    chunk_id: str
    doc_id: str
    text: str
    metadata: ChunkMetadata


# ---------------------------------------------------------------------------
# Indexer
# ---------------------------------------------------------------------------

_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".md", ".html"})
_EMBED_BATCH_SIZE: int = 100


class Indexer:
    """Main indexing pipeline.

    Parses supported documents, chunks their text, generates embeddings,
    and stores the results in a FAISS index via ``StorageLayer``.

    Args:
        cfg: Fully populated ``PluginConfig``.
    """

    def __init__(self, cfg: PluginConfig) -> None:
        self.cfg = cfg
        self._storage = StorageLayer(cfg.index.storage_path)
        self._parser = ParserDispatcher(engine=cfg.parser.engine)
        self._parser_config = ParserConfig(
            page_size_limit=cfg.parser.pdf.page_size_limit,
        )
        self._embed_client = EmbeddingClient(cfg.embedding)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def index_folder(
        self, folder: Path | None = None,
    ) -> IndexStats:
        """Incrementally index a folder of documents.

        Only files that are new or whose content hash has changed since
        the last indexing run will be processed.

        Args:
            folder: Directory to scan.  Defaults to ``cfg.paper_folder``.

        Returns:
            ``IndexStats`` summarising the run.
        """
        folder = folder or self.cfg.paper_folder
        t0 = time.monotonic()
        previous_hashes = self._storage.load_hashes()

        # Load existing chunks so we can append
        existing_chunks = self._storage.load_chunks()

        # Ensure FAISS index is loaded (or created)
        dimension = self.cfg.embedding.dimension
        index = self._storage.load_index(dimension)

        all_files = self._supported_files(folder)
        current_hashes: dict[str, str] = dict(previous_hashes)
        new_chunks: list[TextChunk] = []
        skipped = 0

        for fpath in all_files:
            key = str(fpath)
            file_hash = self._compute_hash(fpath)
            if previous_hashes.get(key) == file_hash:
                skipped += 1
                continue
            current_hashes[key] = file_hash

            doc_meta, chunks = await self._parse_document(fpath)
            new_chunks.extend(chunks)

        # Embed new chunks
        if new_chunks:
            vectors = await self._embed_chunks(new_chunks)
            self._build_faiss_index(vectors, new_chunks, dimension, index, existing_chunks)
        else:
            # Still persist the updated hashes even if nothing new
            self._storage.save_chunks(existing_chunks)

        self._storage.save_hashes(current_hashes)
        self._storage.save_index()

        # Count totals
        final_chunks = self._storage.load_chunks()
        total_time = time.monotonic() - t0

        # Derive doc count from unique doc_ids
        unique_docs: set[str] = {c.metadata.doc_id for c in final_chunks}

        stats = IndexStats(
            total_docs=len(unique_docs),
            total_chunks=len(final_chunks),
            skipped_files=skipped,
            index_time=total_time,
            file_hashes=current_hashes,
        )

        # Persist meta
        self._storage.save_meta({
            "dimension": dimension,
            "total_docs": len(unique_docs),
            "total_chunks": len(final_chunks),
        })

        return stats

    async def force_rebuild(
        self, folder: Path | None = None,
    ) -> IndexStats:
        """Clear all stored data and re-index from scratch.

        Args:
            folder: Directory to scan.  Defaults to ``cfg.paper_folder``.

        Returns:
            ``IndexStats`` summarising the run.
        """
        # Clear everything
        dimension = self.cfg.embedding.dimension
        self._storage.create_index(dimension)
        self._storage.save_chunks([])
        self._storage.save_hashes({})

        return await self.index_folder(folder)

    async def add_or_update_files(
        self, files: list[Path],
    ) -> tuple[list[TextChunk], int]:
        """Add or update specific files in the existing index.

        Args:
            files: Explicit list of file paths to process.

        Returns:
            Tuple of (new chunks, number of files processed).
        """
        previous_hashes = self._storage.load_hashes()
        existing_chunks = self._storage.load_chunks()
        dimension = self.cfg.embedding.dimension
        index = self._storage.load_index(dimension)

        new_chunks: list[TextChunk] = []
        processed = 0

        for fpath in files:
            key = str(fpath)
            file_hash = self._compute_hash(fpath)
            previous_hashes[key] = file_hash
            processed += 1

            doc_meta, chunks = await self._parse_document(fpath)
            new_chunks.extend(chunks)

        if new_chunks:
            vectors = await self._embed_chunks(new_chunks)
            self._build_faiss_index(
                vectors, new_chunks, dimension, index, existing_chunks,
            )

        self._storage.save_hashes(previous_hashes)
        self._storage.save_index()

        return new_chunks, processed

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _supported_files(folder: Path) -> list[Path]:
        """Recursively find files with supported extensions.

        Args:
            folder: Root directory to scan.

        Returns:
            Sorted list of ``Path`` objects for every supported file found.
        """
        result: list[Path] = []
        for root, _dirs, filenames in os.walk(folder):
            for fname in filenames:
                p = Path(root) / fname
                if p.suffix.lower() in _SUPPORTED_EXTENSIONS:
                    result.append(p)
        return sorted(result)

    @staticmethod
    def _compute_hash(path: Path) -> str:
        """Return the MD5 hex digest of a file's raw bytes."""
        data = path.read_bytes()
        return hashlib.md5(data).hexdigest()

    def _chunk_text(
        self,
        text: str,
        doc_id: str,
        filename: str,
        metadata: ChunkMetadata,
        page_start: int = 0,
    ) -> list[TextChunk]:
        """Split *text* into overlapping chunks.

        Uses ``cfg.index.chunk_size`` and ``cfg.index.chunk_overlap`` to
        determine chunk boundaries.

        Args:
            text: Full document text.
            doc_id: Document identifier.
            filename: Original filename.
            metadata: Base metadata propagated to every chunk.
            page_start: Page offset added to ``metadata.page``.

        Returns:
            List of ``TextChunk`` instances with unique ``chunk_id`` values.
        """
        chunk_size = self.cfg.index.chunk_size
        overlap = self.cfg.index.chunk_overlap
        step = max(chunk_size - overlap, 1)

        if not text:
            return []

        chunks: list[TextChunk] = []
        idx = 0
        while idx < len(text):
            end = min(idx + chunk_size, len(text))
            snippet = text[idx:end]

            chunk_meta = ChunkMetadata(
                doc_id=doc_id,
                filename=filename,
                title=metadata.title,
                authors=list(metadata.authors),
                year=metadata.year,
                page=(metadata.page or 0) + page_start if metadata.page is not None else None,
                section=metadata.section,
            )

            chunk = TextChunk(
                chunk_id=f"{doc_id}_{len(chunks)}_{uuid.uuid4().hex[:8]}",
                doc_id=doc_id,
                text=snippet,
                metadata=chunk_meta,
            )
            chunks.append(chunk)

            idx += step
            if end == len(text):
                break

        return chunks

    async def _parse_document(
        self, path: Path,
    ) -> tuple[DocumentMetadata, list[TextChunk]]:
        """Parse a single document into metadata + text chunks.

        For PDFs the parser dispatcher is used; for other supported
        formats the raw text is read directly.

        Args:
            path: Path to the document file.

        Returns:
            Tuple of (DocumentMetadata, list[TextChunk]).
        """
        doc_id = path.stem

        if path.suffix.lower() == ".pdf":
            parsed = await self._parser.get_parser().parse(path, self._parser_config)
            doc_meta = DocumentMetadata(
                doc_id=parsed.doc_id,
                title=parsed.metadata.title,
                authors=parsed.metadata.authors,
                year=parsed.metadata.year,
                doi=parsed.metadata.doi,
                venue=parsed.metadata.venue,
                bibtex=parsed.bibtex,
            )
            full_text = parsed.text
        else:
            # Plain text formats — read directly
            full_text = path.read_text(encoding="utf-8", errors="ignore")
            doc_meta = DocumentMetadata(
                doc_id=doc_id,
                filename=path.name,
            )

        # Merge BibTeX sidecar metadata if available
        bib = load_bibtex_sidecar(path)
        if bib:
            if bib.get("title") and not doc_meta.title:
                doc_meta.title = bib["title"]
            if bib.get("authors") and not doc_meta.authors:
                doc_meta.authors = bib["authors"]
            if bib.get("year") and doc_meta.year is None:
                doc_meta.year = bib["year"]
            if bib.get("bibtex"):
                doc_meta.bibtex = bib["bibtex"]

        chunk_meta = ChunkMetadata(
            doc_id=doc_id,
            filename=path.name,
            title=doc_meta.title,
            authors=doc_meta.authors,
            year=doc_meta.year,
        )

        chunks = self._chunk_text(full_text, doc_id, path.name, chunk_meta)
        return doc_meta, chunks

    async def _embed_chunks(
        self, chunks: list[TextChunk],
    ) -> list[list[float]]:
        """Generate embeddings for a list of chunks, batching as needed.

        Args:
            chunks: Chunks whose ``text`` fields will be embedded.

        Returns:
            Parallel list of embedding vectors.
        """
        all_vectors: list[list[float]] = []
        texts = [c.text for c in chunks]

        for i in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[i : i + _EMBED_BATCH_SIZE]
            vectors = await self._embed_client.embed_batch(batch)
            all_vectors.extend(vectors)

        return all_vectors

    def _build_faiss_index(
        self,
        vectors: list[list[float]],
        chunks: list[TextChunk],
        dimension: int,
        index: faiss.Index | None = None,
        existing_chunks: list[ScoredChunk] | None = None,
    ) -> None:
        """Add normalised vectors to the FAISS index and persist chunks.

        Vectors are L2-normalised so that inner-product equals cosine
        similarity.

        Args:
            vectors: Embedding vectors (one per chunk).
            chunks: Corresponding ``TextChunk`` objects.
            dimension: Expected vector dimensionality.
            index: Existing FAISS index to add to.  Created if ``None``.
            existing_chunks: Previously stored chunks to merge with.
        """
        if not vectors:
            return

        arr = np.array(vectors, dtype="float32")
        faiss.normalize_L2(arr)

        if index is None:
            index = self._storage.create_index(dimension)

        index.add(arr)

        # Merge scored chunks
        scored: list[ScoredChunk] = list(existing_chunks or [])
        for chunk in chunks:
            scored.append(
                ScoredChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=0.0,  # placeholder; retrieval will score
                    metadata=chunk.metadata,
                )
            )

        self._storage.index = index
        self._storage.save_chunks(scored)
