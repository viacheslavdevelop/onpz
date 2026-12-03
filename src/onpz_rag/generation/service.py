"""RAG orchestration service used by CLI, FastAPI, Gradio UI, and evaluation."""

from __future__ import annotations

import time
from collections.abc import Iterator

from onpz_rag.config import Settings, load_settings
from onpz_rag.domain.models import (
    ContextBlock,
    RAGAnswer,
    RetrievalResult,
    SourceCard,
    TokenUsage,
)
from onpz_rag.generation.llm_client import LLMClient
from onpz_rag.generation.prompt import (
    REFUSAL_PHRASE,
    build_context_blocks,
    build_messages,
    is_refusal,
    render_context,
    sanitize_citations,
)
from onpz_rag.retrieval.base import Retriever
from onpz_rag.retrieval.hybrid import get_retriever
from onpz_rag.retrieval.procedures import group_siblings_by_source
from onpz_rag.retrieval.query_expansion import QueryExpander
from onpz_rag.text import humanize_math


class RAGError(RuntimeError):
    """Domain-level validation or pipeline error."""


def _source_from_block(block: ContextBlock, score: float) -> SourceCard:
    chunk = block.chunk
    extra_texts = [
        humanize_math(extra.text.strip()) for extra in block.extra_chunks if extra.text.strip()
    ]
    return SourceCard(
        number=block.number,
        chunk_id=block.chunk_id,
        score=score,
        document=chunk.document,
        section=chunk.section or None,
        subsection=chunk.subsection,
        type=chunk.type,
        text=humanize_math(chunk.text),
        expanded_chunk_ids=[extra.chunk_id for extra in block.extra_chunks],
        expanded_text="\n\n".join(extra_texts),
    )


class RAGService:
    """Coordinates retrieval, context assembly, and grounded LLM generation."""

    def __init__(
        self,
        *,
        retriever: Retriever,
        llm_client: LLMClient,
        expander: QueryExpander | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm_client = llm_client
        self.expander = expander or QueryExpander()
        self.settings = settings or load_settings()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> RAGService:
        cfg = settings or load_settings()
        return cls(
            retriever=get_retriever(cfg),
            llm_client=LLMClient(cfg.llm),
            expander=QueryExpander.from_yaml(cfg.glossary_path),
            settings=cfg,
        )

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        alpha: float | None = None,
        expand_abbrev: bool = False,
        method: str | None = None,
    ) -> RetrievalResult:
        started_at = time.perf_counter()
        clean_question = question.strip()
        if not clean_question:
            raise RAGError("Введите вопрос.")

        effective_top_k = self.settings.retrieval.default_top_k if top_k is None else top_k
        effective_alpha = self.settings.retrieval.default_alpha if alpha is None else alpha
        effective_method = self.settings.retrieval.default_method if method is None else method

        search_query = self.expander.expand(clean_question) if expand_abbrev else clean_question
        hits = self.retriever.search(
            search_query,
            top_k=effective_top_k,
            alpha=effective_alpha,
            method=effective_method,
        )
        expanded_by_source = group_siblings_by_source(
            hits, self.retriever.chunk_lookup, self.retriever.list_groups
        )
        blocks = build_context_blocks(
            hits,
            self.retriever.chunk_lookup,
            expanded_by_source,
            max_context_chars=self.settings.llm.max_context_chars,
        )
        scores = {hit.chunk_id: hit.score for hit in hits}
        sources = [_source_from_block(block, scores[block.chunk_id]) for block in blocks]
        context = render_context(blocks)

        return RetrievalResult(
            question=clean_question,
            search_query=search_query,
            hits=hits,
            sources=sources,
            context=context,
            context_truncated=len(blocks) < len(hits),
            omitted_sources=len(hits) - len(blocks),
            latency_s=time.perf_counter() - started_at,
        )

    def _finalize_answer(self, raw_answer: str, context: str) -> tuple[str, bool]:
        answer = sanitize_citations(raw_answer.strip(), context)
        refused = is_refusal(answer)
        if refused:
            answer = REFUSAL_PHRASE
        return answer, refused

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        alpha: float | None = None,
        expand_abbrev: bool = False,
        think: bool = False,
        method: str | None = None,
    ) -> RAGAnswer:
        started_at = time.perf_counter()
        effective_top_k = self.settings.retrieval.default_top_k if top_k is None else top_k
        effective_alpha = self.settings.retrieval.default_alpha if alpha is None else alpha
        effective_method = self.settings.retrieval.default_method if method is None else method

        view = self.retrieve(
            question,
            top_k=effective_top_k,
            alpha=effective_alpha,
            expand_abbrev=expand_abbrev,
            method=effective_method,
        )
        messages = build_messages(view.question, view.context)
        response = self.llm_client.chat(messages, think=think)
        answer, refused = self._finalize_answer(response["text"], view.context)

        return RAGAnswer(
            question=view.question,
            answer=answer,
            refused=refused,
            sources=view.sources,
            context=view.context,
            context_truncated=view.context_truncated,
            omitted_sources=view.omitted_sources,
            latency_s=time.perf_counter() - started_at,
            retrieval_latency_s=view.latency_s,
            generation_latency_s=response["latency_s"],
            usage=TokenUsage.from_dict(response.get("usage")),
            settings={
                "top_k": effective_top_k,
                "alpha": effective_alpha,
                "expand_abbrev": expand_abbrev,
                "think": think,
                "method": effective_method,
                "model": self.llm_client.config.model,
            },
        )

    def ask_stream(
        self,
        question: str,
        *,
        top_k: int | None = None,
        alpha: float | None = None,
        expand_abbrev: bool = False,
        think: bool = False,
        method: str | None = None,
    ) -> tuple[RetrievalResult, Iterator[str]]:
        """Retrieve context first, then stream raw answer deltas from the LLM."""
        view = self.retrieve(
            question,
            top_k=top_k,
            alpha=alpha,
            expand_abbrev=expand_abbrev,
            method=method,
        )
        messages = build_messages(view.question, view.context)
        deltas = self.llm_client.stream_chat(messages, think=think)
        return view, deltas
