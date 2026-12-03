"""Unified Typer CLI entrypoint (`onpz`)."""

from __future__ import annotations

from pathlib import Path

import typer
import uvicorn

from onpz_rag.api.app import create_app
from onpz_rag.config import load_settings
from onpz_rag.evaluation.runner import run_evaluation
from onpz_rag.generation.llm_client import LLMClient
from onpz_rag.generation.service import RAGService
from onpz_rag.ingestion.pipeline import run_ingestion
from onpz_rag.ui.app import launch_ui

app = typer.Typer(help="ONPZ RAG CLI: ingestion, retrieval, QA, evaluation, API, and UI.")


@app.command()
def ingest(
    config: Path | None = typer.Option(None, "--config", help="Path to settings.yaml"),
) -> None:
    """Chunk markdown corpus and build BM25 + FAISS indexes."""
    settings = load_settings(config)
    report = run_ingestion(settings)
    typer.echo(
        f"Indexed {report.total_chunks} chunks from {report.documents} documents "
        f"into {report.index_dir} ({report.by_type})."
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask against the corpus"),
    top_k: int | None = typer.Option(None, "--top-k", min=1),
    alpha: float | None = typer.Option(None, "--alpha", min=0.0, max=1.0),
    method: str = typer.Option("hybrid", "--method"),
    expand_abbrev: bool = typer.Option(False, "--expand-abbrev"),
    think: bool = typer.Option(False, "--think"),
    retrieve_only: bool = typer.Option(False, "--retrieve-only"),
    show_context: bool = typer.Option(False, "--show-context"),
    config: Path | None = typer.Option(None, "--config"),
) -> None:
    """Query the RAG pipeline from the terminal."""
    settings = load_settings(config)
    service = RAGService.from_settings(settings)

    if retrieve_only:
        view = service.retrieve(
            question,
            top_k=top_k,
            alpha=alpha,
            expand_abbrev=expand_abbrev,
            method=method,
        )
        typer.echo(view.context)
        return

    result = service.ask(
        question,
        top_k=top_k,
        alpha=alpha,
        expand_abbrev=expand_abbrev,
        think=think,
        method=method,
    )
    if show_context:
        typer.echo("--- CONTEXT ---")
        typer.echo(result.context)
        typer.echo("---------------")

    typer.echo(result.answer)
    typer.echo("")
    for source in result.sources:
        loc = source.subsection or source.section or ""
        desc = f"{source.document}, {loc}" if loc else source.document
        typer.echo(f"[{source.number}] {source.chunk_id} ({source.score:.3f}) — {desc}")


@app.command("eval")
def evaluate_cmd(
    with_generation: bool = typer.Option(False, "--with-generation"),
    top_k: int | None = typer.Option(None, "--top-k", min=1),
    alpha: float | None = typer.Option(None, "--alpha", min=0.0, max=1.0),
    expand_abbrev: bool = typer.Option(False, "--expand-abbrev"),
    tag: str = typer.Option("latest", "--tag"),
    config: Path | None = typer.Option(None, "--config"),
) -> None:
    """Evaluate retrieval (and optionally LLM generation) on eval/dataset.json."""
    settings = load_settings(config)
    summary = run_evaluation(
        settings,
        with_generation=with_generation,
        top_k=top_k,
        alpha=alpha,
        expand_abbrev=expand_abbrev,
        tag=tag,
    )
    for method, row in summary.retrieval.items():
        typer.echo(f"{method:<8} {row}")
    if summary.generation is not None:
        typer.echo(f"generation: {summary.generation}")
    typer.echo(f"Saved metrics to {summary.metrics_path} and {summary.report_path}")


@app.command()
def api(
    host: str | None = typer.Option(None, "--host"),
    port: int | None = typer.Option(None, "--port"),
    config: Path | None = typer.Option(None, "--config"),
) -> None:
    """Start the FastAPI server."""
    settings = load_settings(config)
    fastapi_app = create_app(RAGService.from_settings(settings))
    uvicorn.run(
        fastapi_app,
        host=host or settings.server.api_host,
        port=port or settings.server.api_port,
    )


@app.command()
def ui(
    host: str | None = typer.Option(None, "--host"),
    port: int | None = typer.Option(None, "--port"),
    share: bool = typer.Option(False, "--share"),
    browser: bool = typer.Option(False, "--browser"),
    config: Path | None = typer.Option(None, "--config"),
) -> None:
    """Start the Gradio web interface."""
    settings = load_settings(config)
    launch_ui(host=host, port=port, share=share, inbrowser=browser, settings=settings)


@app.command()
def check(
    config: Path | None = typer.Option(None, "--config"),
) -> None:
    """Check corpus, built index files, and LLM server availability."""
    settings = load_settings(config)
    required = [
        ("processed_dir", settings.processed_dir),
        ("chunks", settings.chunks_path),
        ("bm25_tokens", settings.bm25_tokens_path),
        ("faiss_index", settings.faiss_index_path),
        ("faiss_ids", settings.faiss_ids_path),
    ]
    missing = False
    for name, path in required:
        ok = path.exists()
        typer.echo(f"[{'OK' if ok else 'MISSING'}] {name}: {path}")
        if not ok:
            missing = True

    llm_status = LLMClient(settings.llm).probe(timeout_s=2.0)
    typer.echo(
        f"[{'OK' if llm_status.ok else 'WARN'}] llm ({settings.llm.base_url}): "
        f"{llm_status.model or llm_status.error}"
    )
    if missing:
        raise typer.Exit(code=1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
