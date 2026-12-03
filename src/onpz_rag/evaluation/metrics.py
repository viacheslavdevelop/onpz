"""Pure metric functions for retrieval and generation evaluation."""

from __future__ import annotations

from onpz_rag.domain.models import SearchHit
from onpz_rag.retrieval.base import Retriever
from onpz_rag.retrieval.query_expansion import QueryExpander


def first_gold_rank(hits: list[SearchHit], gold_ids: list[str]) -> int | None:
    """Return 1-based rank of the first relevant chunk, or None if absent."""
    gold_set = set(gold_ids)
    for rank, hit in enumerate(hits, start=1):
        if hit.chunk_id in gold_set:
            return rank
    return None


def evaluate_retrieval(
    queries: list[dict],
    retriever: Retriever,
    *,
    top_k: int = 5,
    alpha: float = 0.7,
    expander: QueryExpander | None = None,
    methods: tuple[str, ...] = ("bm25", "vector", "hybrid"),
) -> dict[str, dict[str, float | int | None]]:
    """Compute Recall@k and MRR@k over queries with non-empty gold_chunk_ids."""
    labeled = [query for query in queries if query.get("gold_chunk_ids")]
    stats: dict[str, dict[str, list[float] | int]] = {
        method: {"hits": 0, "rr": []} for method in methods
    }

    for query in labeled:
        text = query["query_text"]
        if expander is not None:
            text = expander.expand(text)
        gold_ids = query["gold_chunk_ids"]

        for method in methods:
            hits = retriever.search(text, top_k=top_k, alpha=alpha, method=method)
            rank = first_gold_rank(hits, gold_ids)
            if rank is not None:
                stats[method]["hits"] = int(stats[method]["hits"]) + 1
                stats[method]["rr"].append(1.0 / rank)  # type: ignore[union-attr]
            else:
                stats[method]["rr"].append(0.0)  # type: ignore[union-attr]

    n_queries = len(labeled)
    summary: dict[str, dict[str, float | int | None]] = {}
    for method in methods:
        hits_count = int(stats[method]["hits"])
        rr_values: list[float] = stats[method]["rr"]  # type: ignore[assignment]
        summary[method] = {
            f"recall_at_{top_k}": round(hits_count / n_queries, 3) if n_queries else None,
            f"mrr_at_{top_k}": round(sum(rr_values) / n_queries, 3) if n_queries else None,
            "n_queries": n_queries,
        }
    return summary


def summarize_generation(records: list[dict]) -> dict[str, float | int | None]:
    """Compute automated generation metrics from evaluation run records."""
    if not records:
        return {
            "n_answers": 0,
            "error_count": 0,
            "refusal_rate": None,
            "trap_refusal_accuracy": None,
            "non_trap_refusal_rate": None,
        }

    errors = sum(1 for record in records if record.get("error"))
    refused = sum(1 for record in records if record.get("refused") is True)
    traps = [record for record in records if record.get("expected_behavior") == "refusal"]
    non_traps = [record for record in records if record.get("expected_behavior") != "refusal"]

    trap_refused = sum(1 for record in traps if record.get("refused") is True)
    non_trap_refused = sum(1 for record in non_traps if record.get("refused") is True)

    return {
        "n_answers": len(records),
        "error_count": errors,
        "refusal_rate": round(refused / len(records), 3),
        "trap_refusal_accuracy": round(trap_refused / len(traps), 3) if traps else None,
        "non_trap_refusal_rate": (
            round(non_trap_refused / len(non_traps), 3) if non_traps else None
        ),
    }
