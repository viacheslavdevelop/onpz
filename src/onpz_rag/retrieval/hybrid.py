"""Hybrid retriever combining BM25 and dense vector search with min-max fusion."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from onpz_rag.config import Settings, load_settings
from onpz_rag.domain.models import Chunk, SearchHit
from onpz_rag.ingestion.pipeline import load_chunks_jsonl
from onpz_rag.retrieval.bm25 import BM25Retriever
from onpz_rag.retrieval.procedures import build_list_groups
from onpz_rag.retrieval.vector import VectorRetriever

ALLOWED_METHODS = ("hybrid", "bm25", "vector")


def min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    """Normalize a {chunk_id: score} map to [0, 1]."""
    if not scores:
        return {}
    values = scores.values()
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return {chunk_id: 1.0 for chunk_id in scores}
    return {chunk_id: (score - lo) / (hi - lo) for chunk_id, score in scores.items()}


def combine_scores(
    bm25_raw: dict[str, float],
    vector_raw: dict[str, float],
    *,
    alpha: float,
    top_k: int,
) -> list[SearchHit]:
    """Fuse BM25 and dense scores as alpha * bm25_norm + (1 - alpha) * vector_norm."""
    bm25_norm = min_max_normalize(bm25_raw)
    vector_norm = min_max_normalize(vector_raw)

    candidate_ids = set(bm25_norm) | set(vector_norm)
    scored = [
        SearchHit(
            chunk_id=chunk_id,
            score=alpha * bm25_norm.get(chunk_id, 0.0)
            + (1.0 - alpha) * vector_norm.get(chunk_id, 0.0),
        )
        for chunk_id in candidate_ids
    ]
    scored.sort(key=lambda hit: hit.score, reverse=True)
    return scored[:top_k]


class HybridRetriever:
    """In-memory retriever supporting hybrid, BM25-only, and vector-only search."""

    def __init__(
        self,
        *,
        chunks: list[Chunk],
        bm25: BM25Retriever,
        vector: VectorRetriever,
        default_alpha: float = 0.7,
        default_pool_size: int = 20,
    ) -> None:
        self.chunks = chunks
        self.chunk_lookup: dict[str, Chunk] = {chunk.chunk_id: chunk for chunk in chunks}
        self.list_groups = build_list_groups(chunks)
        self.bm25 = bm25
        self.vector = vector
        self.default_alpha = default_alpha
        self.default_pool_size = default_pool_size

    @classmethod
    def from_settings(cls, settings: Settings) -> HybridRetriever:
        chunks = load_chunks_jsonl(settings.chunks_path)
        bm25 = (
            BM25Retriever.from_tokens_file(settings.bm25_tokens_path)
            if settings.bm25_tokens_path.is_file()
            else BM25Retriever.from_chunks(chunks)
        )
        vector = VectorRetriever.from_files(
            index_path=settings.faiss_index_path,
            ids_path=settings.faiss_ids_path,
            model_name=settings.retrieval.embedding_model,
            local_files_only=settings.retrieval.local_files_only,
        )
        return cls(
            chunks=chunks,
            bm25=bm25,
            vector=vector,
            default_alpha=settings.retrieval.default_alpha,
            default_pool_size=settings.retrieval.candidate_pool_size,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        alpha: float | None = None,
        method: str = "hybrid",
        pool_size: int | None = None,
    ) -> list[SearchHit]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        effective_alpha = self.default_alpha if alpha is None else alpha
        if not 0.0 <= effective_alpha <= 1.0:
            raise ValueError("alpha must be between 0.0 and 1.0.")
        if method not in ALLOWED_METHODS:
            raise ValueError(
                f"Unknown retrieval method: {method!r}. Allowed: {', '.join(ALLOWED_METHODS)}."
            )
        effective_pool = max(
            self.default_pool_size if pool_size is None else pool_size,
            top_k,
        )
        if effective_pool < 1:
            raise ValueError("pool_size must be >= 1.")

        if method == "bm25":
            return self.bm25.search(query, top_k=top_k)
        if method == "vector":
            return self.vector.search(query, top_k=top_k)

        bm25_hits = self.bm25.search(query, top_k=effective_pool)
        vector_hits = self.vector.search(query, top_k=effective_pool)
        return combine_scores(
            {hit.chunk_id: hit.score for hit in bm25_hits},
            {hit.chunk_id: hit.score for hit in vector_hits},
            alpha=effective_alpha,
            top_k=top_k,
        )


@lru_cache(maxsize=4)
def _cached_retriever(
    index_dir: Path,
    embedding_model: str,
    local_files_only: bool,
    default_alpha: float,
    default_pool_size: int,
) -> HybridRetriever:
    settings = load_settings()
    settings.paths.index_dir = str(index_dir)
    settings.retrieval.embedding_model = embedding_model
    settings.retrieval.local_files_only = local_files_only
    settings.retrieval.default_alpha = default_alpha
    settings.retrieval.candidate_pool_size = default_pool_size
    return HybridRetriever.from_settings(settings)


def get_retriever(settings: Settings | None = None) -> HybridRetriever:
    """Return a cached HybridRetriever instance for the given settings."""
    cfg = settings or load_settings()
    return _cached_retriever(
        cfg.index_dir,
        cfg.retrieval.embedding_model,
        cfg.retrieval.local_files_only,
        cfg.retrieval.default_alpha,
        cfg.retrieval.candidate_pool_size,
    )
