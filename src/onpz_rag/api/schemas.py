"""Pydantic request and response schemas for the REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from onpz_rag.domain.models import RAGAnswer, RetrievalResult, SourceCard


class RetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    alpha: float = Field(default=0.7, ge=0.0, le=1.0)
    method: Literal["hybrid", "bm25", "vector"] = "hybrid"
    expand_abbrev: bool = False


class AskRequest(RetrieveRequest):
    think: bool = False


class SourceSchema(BaseModel):
    number: int
    chunk_id: str
    score: float
    document: str
    section: str | None = None
    subsection: str | None = None
    type: str
    text: str
    expanded_chunk_ids: list[str] = Field(default_factory=list)
    expanded_text: str = ""

    @classmethod
    def from_domain(cls, card: SourceCard) -> SourceSchema:
        return cls(
            number=card.number,
            chunk_id=card.chunk_id,
            score=card.score,
            document=card.document,
            section=card.section,
            subsection=card.subsection,
            type=card.type,
            text=card.text,
            expanded_chunk_ids=list(card.expanded_chunk_ids),
            expanded_text=card.expanded_text,
        )


class RetrieveResponse(BaseModel):
    question: str
    search_query: str
    sources: list[SourceSchema]
    context: str
    context_truncated: bool
    omitted_sources: int
    latency_s: float

    @classmethod
    def from_domain(cls, result: RetrievalResult) -> RetrieveResponse:
        return cls(
            question=result.question,
            search_query=result.search_query,
            sources=[SourceSchema.from_domain(src) for src in result.sources],
            context=result.context,
            context_truncated=result.context_truncated,
            omitted_sources=result.omitted_sources,
            latency_s=result.latency_s,
        )


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    sources: list[SourceSchema]
    context_truncated: bool
    omitted_sources: int
    latency_s: float
    retrieval_latency_s: float
    generation_latency_s: float
    usage: dict[str, int]
    settings: dict

    @classmethod
    def from_domain(cls, result: RAGAnswer) -> AskResponse:
        return cls(
            question=result.question,
            answer=result.answer,
            refused=result.refused,
            sources=[SourceSchema.from_domain(src) for src in result.sources],
            context_truncated=result.context_truncated,
            omitted_sources=result.omitted_sources,
            latency_s=result.latency_s,
            retrieval_latency_s=result.retrieval_latency_s,
            generation_latency_s=result.generation_latency_s,
            usage=result.usage.to_dict(),
            settings=result.settings,
        )


class LLMStatusSchema(BaseModel):
    ok: bool
    model: str | None = None
    error: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    chunks_loaded: int
    llm: LLMStatusSchema
