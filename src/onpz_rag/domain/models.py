"""Typed domain objects for chunks, retrieval results, and RAG responses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

ChunkType = Literal["text", "list_item", "table_row"]
SearchMethod = Literal["hybrid", "bm25", "vector"]


@dataclass(frozen=True)
class Chunk:
    """Atomic indexed document unit."""

    chunk_id: str
    document: str
    document_title: str
    section: str
    subsection: str | None
    type: ChunkType
    text: str
    token_estimate: int
    char_count: int
    part: str | None = None
    list_intro: str | None = None
    table_row_index: int | None = None
    table_columns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        payload: dict = {
            "chunk_id": self.chunk_id,
            "document": self.document,
            "document_title": self.document_title,
            "section": self.section,
            "subsection": self.subsection,
            "type": self.type,
            "text": self.text,
            "token_estimate": self.token_estimate,
            "char_count": self.char_count,
        }
        if self.type == "table_row":
            payload["table_row_index"] = self.table_row_index
            payload["table_columns"] = list(self.table_columns)
        else:
            payload["part"] = self.part
            payload["list_intro"] = self.list_intro
        return payload

    @classmethod
    def from_dict(cls, data: dict) -> Chunk:
        return cls(
            chunk_id=data["chunk_id"],
            document=data.get("document", ""),
            document_title=data.get("document_title", ""),
            section=data.get("section", ""),
            subsection=data.get("subsection"),
            type=data.get("type", "text"),
            text=data.get("text", ""),
            token_estimate=int(data.get("token_estimate", 0)),
            char_count=int(data.get("char_count", len(data.get("text", "")))),
            part=data.get("part"),
            list_intro=data.get("list_intro"),
            table_row_index=data.get("table_row_index"),
            table_columns=list(data.get("table_columns") or []),
        )


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    score: float


@dataclass(frozen=True)
class ContextBlock:
    """Numbered context block passed to the LLM and mapped to a source card."""

    number: int
    chunk: Chunk
    extra_chunks: tuple[Chunk, ...] = ()
    text: str = ""

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id


@dataclass(frozen=True)
class SourceCard:
    """Source entry actually included in the LLM context window."""

    number: int
    chunk_id: str
    score: float
    document: str
    section: str | None
    subsection: str | None
    type: str
    text: str
    expanded_chunk_ids: list[str] = field(default_factory=list)
    expanded_text: str = ""


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @classmethod
    def from_dict(cls, data: dict | None) -> TokenUsage:
        raw = data or {}
        return cls(
            prompt_tokens=int(raw.get("prompt_tokens", 0) or 0),
            completion_tokens=int(raw.get("completion_tokens", 0) or 0),
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


@dataclass(frozen=True)
class RetrievalResult:
    question: str
    search_query: str
    hits: list[SearchHit]
    sources: list[SourceCard]
    context: str
    context_truncated: bool
    omitted_sources: int
    latency_s: float


@dataclass(frozen=True)
class RAGAnswer:
    question: str
    answer: str
    refused: bool
    sources: list[SourceCard]
    context: str
    context_truncated: bool
    omitted_sources: int
    latency_s: float
    retrieval_latency_s: float
    generation_latency_s: float
    usage: TokenUsage
    settings: dict


@dataclass(frozen=True)
class LLMStatus:
    ok: bool
    model: str | None = None
    error: str | None = None
