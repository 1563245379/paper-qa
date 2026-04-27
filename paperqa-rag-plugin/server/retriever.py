"""Retriever module for the PaperQA RAG Plugin.

Performs vector search against a FAISS index with MMR (Maximal Marginal
Relevance) diversification.  The search pipeline:

1. Embed the query via ``EmbeddingClient``
2. Search the FAISS index for candidate vectors (over-fetch by 3x)
3. Iteratively select results using the MMR criterion:
   mmr_score = lambda * sim(q, d) - (1 - lambda) * max_{d' in S} sim(d, d')
4. Return top-k diversified, scored chunks as a ``QueryResult``
"""
from __future__ import annotations

import numpy as np
import faiss

from server.config import RetrievalConfig
from server.indexer import EmbeddingClient
from server.models import QueryResult, ScoredChunk
from server.storage import StorageLayer


class Retriever:
    """Searches a FAISS index for query-relevant chunks with MMR diversification.

    Args:
        storage: Storage layer providing access to the FAISS index and chunks.
        embedding_client: Client for generating query embeddings.
        retrieval_config: Configuration for retrieval behaviour (top_k, lambda).
    """

    def __init__(
        self,
        storage: StorageLayer,
        embedding_client: EmbeddingClient,
        retrieval_config: RetrievalConfig,
    ) -> None:
        self.storage = storage
        self.embedding_client = embedding_client
        self.retrieval_config = retrieval_config

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        mmr_lambda: float | None = None,
    ) -> QueryResult:
        """Search for chunks relevant to *query* using MMR diversification.

        Args:
            query: The search query string.
            top_k: Maximum number of results to return.  Uses
                ``retrieval_config.default_top_k`` if not provided.
            mmr_lambda: MMR trade-off parameter in [0, 1].  1.0 = pure
                relevance, 0.0 = pure diversity.  Uses
                ``retrieval_config.mmr_lambda`` if not provided.

        Returns:
            A ``QueryResult`` containing scored chunks and index statistics.
        """
        top_k = top_k or self.retrieval_config.default_top_k
        mmr_lambda = (
            mmr_lambda if mmr_lambda is not None else self.retrieval_config.mmr_lambda
        )

        # --- Embed query ---------------------------------------------------
        query_vectors = await self.embedding_client.embed_batch([query])
        query_vector = np.array([query_vectors[0]], dtype="float32")
        faiss.normalize_L2(query_vector)

        # --- Load index and search ------------------------------------------
        index = self.storage.load_index(self.embedding_client.cfg.dimension)
        if index.ntotal == 0:
            return QueryResult(
                query=query,
                chunks=[],
                total_indexed_docs=0,
                total_indexed_chunks=0,
            )

        # Over-fetch candidates for MMR selection
        k_search = min(top_k * 3, index.ntotal)
        scores, indices = index.search(query_vector, k_search)

        # --- Load chunk metadata --------------------------------------------
        all_chunks = self.storage.load_chunks()

        # --- Build valid candidate list -------------------------------------
        valid_results: list[tuple[float, int]] = [
            (float(scores[0][i]), int(indices[0][i]))
            for i in range(k_search)
            if indices[0][i] >= 0 and int(indices[0][i]) < len(all_chunks)
        ]

        # --- MMR selection --------------------------------------------------
        selected: list[tuple[float, ScoredChunk]] = []

        for sim_score, idx in valid_results:
            if len(selected) >= top_k:
                break
            chunk = all_chunks[idx]

            if mmr_lambda >= 1.0 or not selected:
                # Pure relevance mode or first selection
                mmr_score = sim_score
            else:
                # Compute max similarity to already-selected chunks
                chunk_vec = np.array([index.reconstruct(idx)], dtype="float32")
                faiss.normalize_L2(chunk_vec)

                max_sim_to_selected = 0.0
                for _, sel_chunk in selected:
                    # Find the index of the selected chunk in all_chunks
                    sel_idx = next(
                        i
                        for i, c in enumerate(all_chunks)
                        if c.chunk_id == sel_chunk.chunk_id
                    )
                    sel_vec = np.array([index.reconstruct(sel_idx)], dtype="float32")
                    faiss.normalize_L2(sel_vec)
                    sim = float(np.dot(chunk_vec[0], sel_vec[0]))
                    max_sim_to_selected = max(max_sim_to_selected, sim)

                mmr_score = (
                    mmr_lambda * sim_score - (1 - mmr_lambda) * max_sim_to_selected
                )

            selected.append(
                (
                    mmr_score,
                    ScoredChunk(
                        chunk_id=chunk.chunk_id,
                        text=chunk.text,
                        score=float(sim_score),
                        metadata=chunk.metadata,
                    ),
                )
            )

        # Sort selected by MMR score (descending)
        selected.sort(key=lambda x: x[0], reverse=True)
        scored_chunks = [sc for _, sc in selected[:top_k]]

        # --- Compute index statistics ---------------------------------------
        total_docs = len({c.metadata.doc_id for c in all_chunks})

        return QueryResult(
            query=query,
            chunks=scored_chunks,
            total_indexed_docs=total_docs,
            total_indexed_chunks=len(all_chunks),
        )
