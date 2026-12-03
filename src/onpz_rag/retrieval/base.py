"""Protocol definition for retrievers used by RAGService and evaluation."""

from __future__ import annotations

from typing import Protocol

from onpz_rag.domain.models import Chunk, SearchHit


class Retriever(Protocol):
    """Abstract interface for retrieving ranked chunks."""

    chunk_lookup: dict[str, Chunk]
    list_groups: dict[tuple, list[Chunk]]

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        alpha: float = 0.7,
        method: str = "hybrid",
        pool_size: int = 20,
    ) -> list[SearchHit]: ...
