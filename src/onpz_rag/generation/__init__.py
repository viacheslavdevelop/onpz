"""LLM client, prompt builder, and RAG orchestration service."""

from onpz_rag.generation.llm_client import LLMClient
from onpz_rag.generation.prompt import (
    REFUSAL_PHRASE,
    SYSTEM_PROMPT,
    build_context,
    build_context_blocks,
    build_messages,
    format_sources_from_blocks,
    is_refusal,
    render_context,
    sanitize_citations,
)
from onpz_rag.generation.service import RAGError, RAGService

__all__ = [
    "LLMClient",
    "RAGError",
    "RAGService",
    "REFUSAL_PHRASE",
    "SYSTEM_PROMPT",
    "build_context",
    "build_context_blocks",
    "build_messages",
    "format_sources_from_blocks",
    "is_refusal",
    "render_context",
    "sanitize_citations",
]
