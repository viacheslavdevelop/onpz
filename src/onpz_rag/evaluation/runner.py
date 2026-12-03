"""Evaluation runner producing machine-readable JSON and Markdown reports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from onpz_rag.config import Settings
from onpz_rag.evaluation.metrics import evaluate_retrieval, summarize_generation
from onpz_rag.generation.llm_client import LLMClient
from onpz_rag.generation.service import RAGService
from onpz_rag.retrieval.hybrid import get_retriever
from onpz_rag.retrieval.query_expansion import QueryExpander


@dataclass(frozen=True)
class EvaluationSummary:
    retrieval: dict
    generation: dict | None
    metrics_path: Path
    report_path: Path
    answers_path: Path | None


def load_dataset(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _render_markdown(
    *,
    retrieval: dict,
    generation: dict | None,
    top_k: int,
    alpha: float,
    expand_abbrev: bool,
) -> str:
    lines = [
        "# Evaluation Report",
        "",
        f"- `top_k`: {top_k}",
        f"- `alpha`: {alpha}",
        f"- `expand_abbrev`: {expand_abbrev}",
        "",
        "## Retrieval",
        "",
        f"| Method | Recall@{top_k} | MRR@{top_k} | Queries |",
        "|---|---|---|---|",
    ]
    for method, row in retrieval.items():
        recall = row.get(f"recall_at_{top_k}")
        mrr = row.get(f"mrr_at_{top_k}")
        recall_str = f"{recall:.3f}" if isinstance(recall, float) else "—"
        mrr_str = f"{mrr:.3f}" if isinstance(mrr, float) else "—"
        lines.append(f"| {method} | {recall_str} | {mrr_str} | {row.get('n_queries', 0)} |")

    if generation is not None:
        lines.extend(
            [
                "",
                "## Generation",
                "",
                "| Metric | Value |",
                "|---|---|",
                f"| Answers | {generation['n_answers']} |",
                f"| Errors | {generation['error_count']} |",
                f"| Refusal rate | {generation['refusal_rate']} |",
                f"| Trap refusal accuracy | {generation['trap_refusal_accuracy']} |",
                f"| Non-trap refusal rate | {generation['non_trap_refusal_rate']} |",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    settings: Settings,
    *,
    with_generation: bool = False,
    top_k: int | None = None,
    alpha: float | None = None,
    expand_abbrev: bool = False,
    tag: str = "latest",
) -> EvaluationSummary:
    """Run retrieval (and optionally generation) evaluation against eval/dataset.json."""
    queries = load_dataset(settings.eval_dataset_path)
    effective_top_k = settings.retrieval.default_top_k if top_k is None else top_k
    effective_alpha = settings.retrieval.default_alpha if alpha is None else alpha

    retriever = get_retriever(settings)
    expander = QueryExpander.from_yaml(settings.glossary_path) if expand_abbrev else None
    retrieval_metrics = evaluate_retrieval(
        queries,
        retriever,
        top_k=effective_top_k,
        alpha=effective_alpha,
        expander=expander,
    )

    run_dir = settings.eval_runs_dir / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    generation_metrics: dict | None = None
    answers_path: Path | None = None
    if with_generation:
        service = RAGService(
            retriever=retriever,
            llm_client=LLMClient(settings.llm),
            expander=QueryExpander.from_yaml(settings.glossary_path),
            settings=settings,
        )
        service.llm_client.healthcheck()
        records: list[dict] = []
        for query in queries:
            try:
                result = service.ask(
                    query["query_text"],
                    top_k=effective_top_k,
                    alpha=effective_alpha,
                    expand_abbrev=expand_abbrev,
                )
                records.append(
                    {
                        "query_id": query["query_id"],
                        "category": query.get("category"),
                        "expected_behavior": query.get("expected_behavior"),
                        "query_text": query["query_text"],
                        "answer": result.answer,
                        "refused": result.refused,
                        "sources": [source.chunk_id for source in result.sources],
                        "usage": result.usage.to_dict(),
                        "latency_s": round(result.latency_s, 3),
                        "error": None,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                records.append(
                    {
                        "query_id": query["query_id"],
                        "category": query.get("category"),
                        "expected_behavior": query.get("expected_behavior"),
                        "query_text": query["query_text"],
                        "answer": "",
                        "refused": False,
                        "sources": [],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                        "latency_s": 0.0,
                        "error": str(exc),
                    }
                )
        answers_path = run_dir / "answers.jsonl"
        answers_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        generation_metrics = summarize_generation(records)

    metrics_payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "params": {
            "top_k": effective_top_k,
            "alpha": effective_alpha,
            "expand_abbrev": expand_abbrev,
        },
        "retrieval": retrieval_metrics,
        "generation": generation_metrics,
    }
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report_path = run_dir / "report.md"
    report_path.write_text(
        _render_markdown(
            retrieval=retrieval_metrics,
            generation=generation_metrics,
            top_k=effective_top_k,
            alpha=effective_alpha,
            expand_abbrev=expand_abbrev,
        ),
        encoding="utf-8",
    )

    return EvaluationSummary(
        retrieval=retrieval_metrics,
        generation=generation_metrics,
        metrics_path=metrics_path,
        report_path=report_path,
        answers_path=answers_path,
    )
