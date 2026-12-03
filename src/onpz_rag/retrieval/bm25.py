"""BM25 retriever with Russian lemmatization and JSON token persistence."""

from __future__ import annotations

import json
from pathlib import Path

from rank_bm25 import BM25Okapi

from onpz_rag.domain.models import Chunk, SearchHit
from onpz_rag.text import tokenize_lemmas


class BM25Retriever:
    """In-memory BM25Okapi retriever backed by pre-tokenized lemmas or raw chunks."""

    def __init__(self, index: BM25Okapi, chunk_ids: list[str]) -> None:
        self._index = index
        self._chunk_ids = chunk_ids

    @classmethod
    def from_chunks(cls, chunks: list[Chunk]) -> BM25Retriever:
        tokenized = [tokenize_lemmas(chunk.text) for chunk in chunks]
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        return cls(BM25Okapi(tokenized), chunk_ids)

    @classmethod
    def from_tokens_file(cls, path: Path) -> BM25Retriever:
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunk_ids: list[str] = payload["chunk_ids"]
        tokenized: list[list[str]] = payload["tokens"]
        return cls(BM25Okapi(tokenized), chunk_ids)

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        if top_k < 1 or not self._chunk_ids:
            return []
        scores = self._index.get_scores(tokenize_lemmas(query))
        ranked = sorted(
            zip(self._chunk_ids, scores, strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [
            SearchHit(chunk_id=chunk_id, score=float(score))
            for chunk_id, score in ranked[:top_k]
        ]
