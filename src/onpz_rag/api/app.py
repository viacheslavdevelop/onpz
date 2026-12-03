"""FastAPI application factory with retrieval, QA, and SSE streaming endpoints."""

from __future__ import annotations

import json
from collections.abc import Iterator

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from onpz_rag import __version__
from onpz_rag.api.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    LLMStatusSchema,
    RetrieveRequest,
    RetrieveResponse,
    SourceSchema,
)
from onpz_rag.generation.prompt import REFUSAL_PHRASE, is_refusal, sanitize_citations
from onpz_rag.generation.service import RAGError, RAGService


def _sse_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(service: RAGService | None = None) -> FastAPI:
    """Create FastAPI app; pass an explicit RAGService for testing."""
    app = FastAPI(title="ONPZ RAG API", version=__version__)
    app.state.service = service

    def get_service(request: Request) -> RAGService:
        if request.app.state.service is None:
            request.app.state.service = RAGService.from_settings()
        return request.app.state.service

    @app.get("/health", response_model=HealthResponse)
    def health(svc: RAGService = Depends(get_service)) -> HealthResponse:
        llm_status = svc.llm_client.probe(timeout_s=1.5)
        chunks_loaded = len(svc.retriever.chunk_lookup)
        status = "ok" if chunks_loaded > 0 and llm_status.ok else "degraded"
        return HealthResponse(
            status=status,
            chunks_loaded=chunks_loaded,
            llm=LLMStatusSchema(
                ok=llm_status.ok,
                model=llm_status.model,
                error=llm_status.error,
            ),
        )

    @app.post("/v1/retrieve", response_model=RetrieveResponse)
    def retrieve_endpoint(
        payload: RetrieveRequest,
        svc: RAGService = Depends(get_service),
    ) -> RetrieveResponse:
        try:
            result = svc.retrieve(
                payload.question,
                top_k=payload.top_k,
                alpha=payload.alpha,
                expand_abbrev=payload.expand_abbrev,
                method=payload.method,
            )
        except (RAGError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RetrieveResponse.from_domain(result)

    @app.post("/v1/ask", response_model=AskResponse)
    def ask_endpoint(
        payload: AskRequest,
        svc: RAGService = Depends(get_service),
    ) -> AskResponse:
        try:
            result = svc.ask(
                payload.question,
                top_k=payload.top_k,
                alpha=payload.alpha,
                expand_abbrev=payload.expand_abbrev,
                think=payload.think,
                method=payload.method,
            )
        except (RAGError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return AskResponse.from_domain(result)

    @app.post("/v1/ask/stream")
    def ask_stream_endpoint(
        payload: AskRequest,
        svc: RAGService = Depends(get_service),
    ) -> StreamingResponse:
        try:
            view, deltas = svc.ask_stream(
                payload.question,
                top_k=payload.top_k,
                alpha=payload.alpha,
                expand_abbrev=payload.expand_abbrev,
                think=payload.think,
                method=payload.method,
            )
        except (RAGError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def event_stream() -> Iterator[str]:
            yield _sse_event(
                "sources",
                {
                    "sources": [SourceSchema.from_domain(s).model_dump() for s in view.sources],
                    "context_truncated": view.context_truncated,
                    "omitted_sources": view.omitted_sources,
                    "retrieval_latency_s": round(view.latency_s, 3),
                },
            )
            chunks: list[str] = []
            try:
                for delta in deltas:
                    chunks.append(delta)
                    yield _sse_event("token", {"delta": delta})
            except RuntimeError as exc:
                yield _sse_event("error", {"detail": str(exc)})
                return

            final_text = sanitize_citations("".join(chunks).strip(), view.context)
            refused = is_refusal(final_text)
            if refused:
                final_text = REFUSAL_PHRASE
            yield _sse_event("done", {"answer": final_text, "refused": refused})

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app
