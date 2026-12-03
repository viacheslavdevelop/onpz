"""Tests for evaluation metrics and summary calculations."""

import unittest

from onpz_rag.domain.models import SearchHit
from onpz_rag.evaluation.metrics import (
    evaluate_retrieval,
    first_gold_rank,
    summarize_generation,
)


class _StubEvalRetriever:
    chunk_lookup: dict = {}
    list_groups: dict = {}

    def __init__(self, responses: dict[str, list[SearchHit]]) -> None:
        self._responses = responses

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        alpha: float = 0.7,
        method: str = "hybrid",
        pool_size: int = 20,
    ) -> list[SearchHit]:
        return self._responses.get(f"{method}:{query}", [])[:top_k]


class EvaluationMetricsTest(unittest.TestCase):
    def test_first_gold_rank(self) -> None:
        hits = [SearchHit("a", 0.9), SearchHit("b", 0.8), SearchHit("c", 0.7)]
        self.assertEqual(first_gold_rank(hits, ["b", "c"]), 2)
        self.assertIsNone(first_gold_rank(hits, ["z"]))

    def test_evaluate_retrieval_computes_recall_and_mrr(self) -> None:
        queries = [
            {"query_id": "Q1", "query_text": "q1", "gold_chunk_ids": ["c1"]},
            {"query_id": "Q2", "query_text": "q2", "gold_chunk_ids": ["c2"]},
            {"query_id": "T1", "query_text": "trap", "gold_chunk_ids": []},
        ]
        retriever = _StubEvalRetriever(
            {
                "hybrid:q1": [SearchHit("c1", 1.0)],
                "hybrid:q2": [SearchHit("other", 1.0), SearchHit("c2", 0.5)],
            }
        )
        metrics = evaluate_retrieval(queries, retriever, top_k=5, methods=("hybrid",))
        self.assertEqual(metrics["hybrid"]["n_queries"], 2)
        self.assertEqual(metrics["hybrid"]["recall_at_5"], 1.0)
        self.assertEqual(metrics["hybrid"]["mrr_at_5"], 0.75)

    def test_summarize_generation(self) -> None:
        summary = summarize_generation(
            [
                {"expected_behavior": None, "refused": False, "error": None},
                {"expected_behavior": "refusal", "refused": True, "error": None},
            ]
        )
        self.assertEqual(summary["n_answers"], 2)
        self.assertEqual(summary["trap_refusal_accuracy"], 1.0)
        self.assertEqual(summary["non_trap_refusal_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
