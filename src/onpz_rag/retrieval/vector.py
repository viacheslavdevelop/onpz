"""Dense vector retriever using SentenceTransformers and FAISS IndexFlatIP."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from onpz_rag.domain.models import SearchHit


class VectorRetriever:
    """FAISS inner-product retriever over normalized sentence embeddings."""

    def __init__(
        self,
        model: SentenceTransformer,
        index: faiss.Index,
        chunk_ids: list[str],
    ) -> None:
        self._model = model
        self._index = index
        self._chunk_ids = chunk_ids

    @classmethod
    def from_files(
        cls,
        *,
        index_path: Path,
        ids_path: Path,
        model_name: str,
        local_files_only: bool = False,
    ) -> VectorRetriever:
        model = SentenceTransformer(model_name, local_files_only=local_files_only)
        index = faiss.read_index(str(index_path))
        chunk_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        return cls(model=model, index=index, chunk_ids=chunk_ids)

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        )
        return np.ascontiguousarray(vectors.astype("float32"))

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        if top_k < 1 or not self._chunk_ids:
            return []
        k = min(top_k, len(self._chunk_ids))
        query_vector = self.encode([query])
        scores, positions = self._index.search(query_vector, k)
        return [
            SearchHit(chunk_id=self._chunk_ids[pos], score=float(score))
            for pos, score in zip(positions[0], scores[0], strict=True)
            if 0 <= pos < len(self._chunk_ids)
        ]
