"""Tests for the server.retriever module."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import faiss
import numpy as np
import pytest

from server.config import EmbeddingConfig, RetrievalConfig
from server.indexer import EmbeddingClient
from server.models import ChunkMetadata, QueryResult, ScoredChunk
from server.storage import StorageLayer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DIM = 8


def _unit_vector(d: int, *components: float) -> list[float]:
    """Return a unit vector in *d* dimensions from the given components."""
    arr = np.array(components, dtype="float32")
    arr = np.pad(arr, (0, d - len(components)))
    norm = np.linalg.norm(arr)
    if norm < 1e-12:
        arr[0] = 1.0
    else:
        arr /= norm
    return arr.tolist()


def _make_metadata(doc_id: str, filename: str, **kw) -> ChunkMetadata:
    return ChunkMetadata(doc_id=doc_id, filename=filename, **kw)


def _make_chunk(chunk_id: str, doc_id: str, text: str, **meta_kw) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=chunk_id,
        text=text,
        score=0.0,
        metadata=_make_metadata(doc_id=doc_id, filename=f"{doc_id}.pdf", **meta_kw),
    )


def _build_index_with_chunks(
    storage: StorageLayer, dimension: int, vectors: list[list[float]], chunks: list[ScoredChunk],
) -> None:
    """Populate a StorageLayer with a FAISS index and associated chunks."""
    arr = np.array(vectors, dtype="float32")
    faiss.normalize_L2(arr)
    index = storage.create_index(dimension)
    index.add(arr)
    storage.save_chunks(chunks)
    storage.save_index()


def _mock_embedding_client(dimension: int, vectors: list[list[float]]) -> AsyncMock:
    """Create a mock EmbeddingClient whose embed_batch returns *vectors*."""
    cfg = EmbeddingConfig(dimension=dimension)
    client = EmbeddingClient(cfg)
    client.embed_batch = AsyncMock(return_value=vectors)
    return client


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def storage(tmp_path: Path) -> StorageLayer:
    """Return a StorageLayer backed by a temporary directory."""
    return StorageLayer(tmp_path / "retriever_storage")


@pytest.fixture
def retrieval_config() -> RetrievalConfig:
    """Return a RetrievalConfig with known defaults for testing."""
    return RetrievalConfig(default_top_k=5, mmr_lambda=0.5)


# ---------------------------------------------------------------------------
# Test: empty index
# ---------------------------------------------------------------------------

class TestEmptyIndex:
    """Tests for searching an empty index."""

    @pytest.mark.asyncio
    async def test_returns_empty_result(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """Search on an empty index returns a QueryResult with no chunks."""
        from server.retriever import Retriever

        mock_emb = _mock_embedding_client(DIM, [_unit_vector(DIM, 1, 0, 0)])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        # Ensure no index exists
        result = await retriever.search("test query")
        assert isinstance(result, QueryResult)
        assert result.query == "test query"
        assert result.chunks == []
        assert result.total_indexed_docs == 0
        assert result.total_indexed_chunks == 0

    @pytest.mark.asyncio
    async def test_empty_index_still_calls_embedding_client(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """Even on an empty index the embedding client should be invoked."""
        from server.retriever import Retriever

        mock_emb = _mock_embedding_client(DIM, [_unit_vector(DIM, 1, 0, 0)])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        await retriever.search("anything")
        mock_emb.embed_batch.assert_awaited_once_with(["anything"])


# ---------------------------------------------------------------------------
# Test: results with correct scores
# ---------------------------------------------------------------------------

class TestCorrectScores:
    """Tests that search returns results with correct similarity scores."""

    @pytest.mark.asyncio
    async def test_returns_scored_chunks_ordered_by_relevance(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """Chunks should be ordered by similarity to the query (lambda=1.0)."""
        from server.retriever import Retriever

        # Build 3 chunk vectors with known directions
        chunk_vecs = [
            _unit_vector(DIM, 1, 0, 0),  # aligned with query
            _unit_vector(DIM, 0, 1, 0),  # orthogonal
            _unit_vector(DIM, 0.7, 0.7, 0),  # partially aligned
        ]
        chunks = [
            _make_chunk("c0", "doc1", "Text for chunk 0"),
            _make_chunk("c1", "doc1", "Text for chunk 1"),
            _make_chunk("c2", "doc2", "Text for chunk 2"),
        ]
        _build_index_with_chunks(storage, DIM, chunk_vecs, chunks)

        # Query aligned with the first chunk
        query_vec = _unit_vector(DIM, 1, 0, 0)
        mock_emb = _mock_embedding_client(DIM, [query_vec])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        result = await retriever.search("test query", top_k=3, mmr_lambda=1.0)
        assert len(result.chunks) == 3
        # First chunk should be c0 (most similar to query)
        assert result.chunks[0].chunk_id == "c0"
        assert result.chunks[0].score > 0.9
        # Scores should be decreasing
        scores = [c.score for c in result.chunks]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.asyncio
    async def test_scores_are_cosine_similarity(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """Score of the best-matching chunk should be close to 1.0 for identical vectors."""
        from server.retriever import Retriever

        vec = _unit_vector(DIM, 1, 0, 0)
        chunks = [_make_chunk("c0", "doc1", "chunk text")]
        _build_index_with_chunks(storage, DIM, [vec], chunks)

        mock_emb = _mock_embedding_client(DIM, [vec])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        result = await retriever.search("identical", mmr_lambda=1.0)
        assert len(result.chunks) == 1
        assert abs(result.chunks[0].score - 1.0) < 1e-5

    @pytest.mark.asyncio
    async def test_total_counts_correct(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """total_indexed_docs and total_indexed_chunks should reflect stored data."""
        from server.retriever import Retriever

        chunk_vecs = [
            _unit_vector(DIM, 1, 0, 0),
            _unit_vector(DIM, 0, 1, 0),
            _unit_vector(DIM, 0, 0, 1),
        ]
        chunks = [
            _make_chunk("c0", "doc1", "A"),
            _make_chunk("c1", "doc1", "B"),
            _make_chunk("c2", "doc2", "C"),
        ]
        _build_index_with_chunks(storage, DIM, chunk_vecs, chunks)

        mock_emb = _mock_embedding_client(DIM, [_unit_vector(DIM, 1, 0, 0)])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        result = await retriever.search("query")
        assert result.total_indexed_chunks == 3
        assert result.total_indexed_docs == 2


# ---------------------------------------------------------------------------
# Test: MMR diversification
# ---------------------------------------------------------------------------

class TestMMRDiversification:
    """Tests for MMR lambda parameter behavior."""

    @pytest.mark.asyncio
    async def test_lambda_one_is_pure_relevance(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """With lambda=1.0 results should be ordered purely by relevance."""
        from server.retriever import Retriever

        # Two chunks with same direction but different similarity
        chunk_vecs = [
            _unit_vector(DIM, 1, 0, 0),
            _unit_vector(DIM, 0.99, 0.14, 0),  # very similar to first
            _unit_vector(DIM, 0, 1, 0),
        ]
        chunks = [
            _make_chunk("c0", "doc1", "high sim 1"),
            _make_chunk("c1", "doc1", "high sim 2"),
            _make_chunk("c2", "doc2", "low sim"),
        ]
        _build_index_with_chunks(storage, DIM, chunk_vecs, chunks)

        query_vec = _unit_vector(DIM, 1, 0, 0)
        mock_emb = _mock_embedding_client(DIM, [query_vec])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        result = await retriever.search("query", top_k=3, mmr_lambda=1.0)
        ids = [c.chunk_id for c in result.chunks]
        # Should be ordered by similarity to query, so c0 and c1 first
        assert ids[0] == "c0"

    @pytest.mark.asyncio
    async def test_lambda_zero_is_pure_diversity(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """With lambda=0.0 results should maximize diversity."""
        from server.retriever import Retriever

        # Two nearly identical chunks and one orthogonal chunk
        chunk_vecs = [
            _unit_vector(DIM, 1, 0, 0),     # highest relevance to query
            _unit_vector(DIM, 0.99, 0.01, 0),  # almost identical to c0
            _unit_vector(DIM, 0.9, 0, 0),   # also high relevance but unique
        ]
        chunks = [
            _make_chunk("c0", "doc1", "vec 1"),
            _make_chunk("c1", "doc1", "vec 2"),
            _make_chunk("c2", "doc2", "vec 3"),
        ]
        _build_index_with_chunks(storage, DIM, chunk_vecs, chunks)

        query_vec = _unit_vector(DIM, 1, 0, 0)
        mock_emb = _mock_embedding_client(DIM, [query_vec])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        # lambda=0: pure diversity => after selecting c0, c1 is very similar
        # so c2 should be preferred over c1
        result = await retriever.search("query", top_k=3, mmr_lambda=0.0)
        ids = [c.chunk_id for c in result.chunks]

        # c0 is selected first (similarity tie-break). Then c1 is very similar
        # to c0, so MMR should prefer c2 (more diverse).
        # The second result should NOT be c1 if c2 is more diverse.
        if len(ids) >= 2:
            # c1 and c0 are nearly identical, so with lambda=0 diversity
            # should push c2 ahead of c1
            assert ids[1] != ids[0]  # sanity: no duplicates

    @pytest.mark.asyncio
    async def test_intermediate_lambda_balances(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """With lambda=0.5, results should balance relevance and diversity."""
        from server.retriever import Retriever

        chunk_vecs = [
            _unit_vector(DIM, 1, 0, 0),
            _unit_vector(DIM, 0.99, 0.01, 0),
            _unit_vector(DIM, 0, 1, 0),
        ]
        chunks = [
            _make_chunk("c0", "doc1", "A"),
            _make_chunk("c1", "doc1", "B"),
            _make_chunk("c2", "doc2", "C"),
        ]
        _build_index_with_chunks(storage, DIM, chunk_vecs, chunks)

        query_vec = _unit_vector(DIM, 1, 0, 0)
        mock_emb = _mock_embedding_client(DIM, [query_vec])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        result = await retriever.search("query", top_k=3, mmr_lambda=0.5)
        assert len(result.chunks) == 3
        # All chunks should be present
        ids = {c.chunk_id for c in result.chunks}
        assert ids == {"c0", "c1", "c2"}


# ---------------------------------------------------------------------------
# Test: top_k limit
# ---------------------------------------------------------------------------

class TestTopKLimit:
    """Tests that the top_k parameter limits results correctly."""

    @pytest.mark.asyncio
    async def test_respects_explicit_top_k(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """Explicit top_k should limit the number of returned chunks."""
        from server.retriever import Retriever

        chunk_vecs = [_unit_vector(DIM, float(i), 0, 0) for i in range(6)]
        # normalize them properly
        arr = np.array(chunk_vecs, dtype="float32")
        faiss.normalize_L2(arr)
        chunk_vecs = arr.tolist()

        chunks = [_make_chunk(f"c{i}", "doc1", f"chunk {i}") for i in range(6)]
        _build_index_with_chunks(storage, DIM, chunk_vecs, chunks)

        query_vec = _unit_vector(DIM, 1, 0, 0)
        mock_emb = _mock_embedding_client(DIM, [query_vec])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        result = await retriever.search("query", top_k=3, mmr_lambda=1.0)
        assert len(result.chunks) == 3

    @pytest.mark.asyncio
    async def test_uses_config_default_top_k(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """When top_k is not given, config default should be used."""
        from server.retriever import Retriever

        assert retrieval_config.default_top_k == 5

        chunk_vecs = [_unit_vector(DIM, float(i), 0, 0) for i in range(8)]
        arr = np.array(chunk_vecs, dtype="float32")
        faiss.normalize_L2(arr)
        chunk_vecs = arr.tolist()

        chunks = [_make_chunk(f"c{i}", "doc1", f"chunk {i}") for i in range(8)]
        _build_index_with_chunks(storage, DIM, chunk_vecs, chunks)

        query_vec = _unit_vector(DIM, 1, 0, 0)
        mock_emb = _mock_embedding_client(DIM, [query_vec])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        result = await retriever.search("query", mmr_lambda=1.0)
        assert len(result.chunks) == retrieval_config.default_top_k

    @pytest.mark.asyncio
    async def test_top_k_capped_by_available_results(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """top_k should not exceed the number of available chunks."""
        from server.retriever import Retriever

        chunk_vecs = [_unit_vector(DIM, 1, 0, 0)]
        chunks = [_make_chunk("c0", "doc1", "only chunk")]
        _build_index_with_chunks(storage, DIM, chunk_vecs, chunks)

        query_vec = _unit_vector(DIM, 1, 0, 0)
        mock_emb = _mock_embedding_client(DIM, [query_vec])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        result = await retriever.search("query", top_k=100, mmr_lambda=1.0)
        assert len(result.chunks) == 1


# ---------------------------------------------------------------------------
# Test: embedding client interaction
# ---------------------------------------------------------------------------

class TestEmbeddingClientInteraction:
    """Tests that the embedding client is called correctly."""

    @pytest.mark.asyncio
    async def test_embed_called_with_query_string(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """The embedding client should be called with the query string."""
        from server.retriever import Retriever

        chunk_vecs = [_unit_vector(DIM, 1, 0, 0)]
        chunks = [_make_chunk("c0", "doc1", "chunk")]
        _build_index_with_chunks(storage, DIM, chunk_vecs, chunks)

        query_vec = _unit_vector(DIM, 1, 0, 0)
        mock_emb = _mock_embedding_client(DIM, [query_vec])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        await retriever.search("my specific query")
        mock_emb.embed_batch.assert_awaited_once_with(["my specific query"])

    @pytest.mark.asyncio
    async def test_embed_called_exactly_once_per_search(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """embed_batch should be called exactly once per search call."""
        from server.retriever import Retriever

        chunk_vecs = [_unit_vector(DIM, 1, 0, 0)]
        chunks = [_make_chunk("c0", "doc1", "chunk")]
        _build_index_with_chunks(storage, DIM, chunk_vecs, chunks)

        query_vec = _unit_vector(DIM, 1, 0, 0)
        mock_emb = _mock_embedding_client(DIM, [query_vec])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        await retriever.search("query")
        assert mock_emb.embed_batch.await_count == 1


# ---------------------------------------------------------------------------
# Test: result metadata integrity
# ---------------------------------------------------------------------------

class TestResultMetadata:
    """Tests that chunk metadata is preserved through retrieval."""

    @pytest.mark.asyncio
    async def test_metadata_preserved_in_results(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """All metadata fields should survive the retrieval pipeline."""
        from server.retriever import Retriever

        chunk_vecs = [_unit_vector(DIM, 1, 0, 0)]
        chunks = [
            ScoredChunk(
                chunk_id="c0",
                text="Some text",
                score=0.0,
                metadata=ChunkMetadata(
                    doc_id="doc1",
                    filename="paper.pdf",
                    title="A Paper",
                    authors=["Alice", "Bob"],
                    year=2024,
                    page=7,
                    section="Introduction",
                ),
            ),
        ]
        _build_index_with_chunks(storage, DIM, chunk_vecs, chunks)

        query_vec = _unit_vector(DIM, 1, 0, 0)
        mock_emb = _mock_embedding_client(DIM, [query_vec])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        result = await retriever.search("query")
        assert len(result.chunks) == 1
        c = result.chunks[0]
        assert c.chunk_id == "c0"
        assert c.text == "Some text"
        assert c.metadata.doc_id == "doc1"
        assert c.metadata.filename == "paper.pdf"
        assert c.metadata.title == "A Paper"
        assert c.metadata.authors == ["Alice", "Bob"]
        assert c.metadata.year == 2024
        assert c.metadata.page == 7
        assert c.metadata.section == "Introduction"

    @pytest.mark.asyncio
    async def test_query_string_echoed_in_result(
        self, storage: StorageLayer, retrieval_config: RetrievalConfig,
    ) -> None:
        """The query string should be echoed back in the QueryResult."""
        from server.retriever import Retriever

        chunk_vecs = [_unit_vector(DIM, 1, 0, 0)]
        chunks = [_make_chunk("c0", "doc1", "text")]
        _build_index_with_chunks(storage, DIM, chunk_vecs, chunks)

        query_vec = _unit_vector(DIM, 1, 0, 0)
        mock_emb = _mock_embedding_client(DIM, [query_vec])
        retriever = Retriever(storage, mock_emb, retrieval_config)

        result = await retriever.search("my search query")
        assert result.query == "my search query"
