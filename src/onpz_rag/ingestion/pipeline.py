"""End-to-end ingestion pipeline: markdown corpus -> chunks + BM25 tokens + FAISS index."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from onpz_rag.config import Settings
from onpz_rag.domain.models import Chunk
from onpz_rag.ingestion.chunker import chunk_markdown_file
from onpz_rag.text import tokenize_lemmas


@dataclass(frozen=True)
class IngestionReport:
    documents: int
    total_chunks: int
    by_type: dict[str, int]
    index_dir: Path


def write_chunks_jsonl(path: Path, chunks: list[Chunk]) -> None:
    lines = [json.dumps(chunk.to_dict(), ensure_ascii=False) for chunk in chunks]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_chunks_jsonl(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                chunks.append(Chunk.from_dict(json.loads(stripped)))
    return chunks


def run_ingestion(settings: Settings) -> IngestionReport:
    """Parse markdown corpus, build BM25 token cache and FAISS index, and persist to index_dir."""
    md_files = sorted(settings.processed_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No markdown files found in {settings.processed_dir}")

    chunks: list[Chunk] = []
    for md_path in md_files:
        chunks.extend(chunk_markdown_file(md_path, config=settings.ingestion))

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    write_chunks_jsonl(settings.chunks_path, chunks)

    chunk_ids = [chunk.chunk_id for chunk in chunks]
    texts = [chunk.text for chunk in chunks]

    tokenized_docs = [tokenize_lemmas(text) for text in texts]
    bm25_payload = {"chunk_ids": chunk_ids, "tokens": tokenized_docs}
    settings.bm25_tokens_path.write_text(
        json.dumps(bm25_payload, ensure_ascii=False), encoding="utf-8"
    )

    model = SentenceTransformer(
        settings.retrieval.embedding_model,
        local_files_only=settings.retrieval.local_files_only,
    )
    vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype(
        "float32"
    )
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors))
    faiss.write_index(index, str(settings.faiss_index_path))
    settings.faiss_ids_path.write_text(
        json.dumps(chunk_ids, ensure_ascii=False), encoding="utf-8"
    )

    by_type: dict[str, int] = {}
    for chunk in chunks:
        by_type[chunk.type] = by_type.get(chunk.type, 0) + 1

    return IngestionReport(
        documents=len(md_files),
        total_chunks=len(chunks),
        by_type=by_type,
        index_dir=settings.index_dir,
    )
