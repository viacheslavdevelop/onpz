"""Tests for BM25, HybridRetriever selective execution, query expansion, and index parity."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from onpz_rag.config import load_settings
from onpz_rag.domain.models import Chunk, SearchHit
from onpz_rag.retrieval.bm25 import BM25Retriever
from onpz_rag.retrieval.hybrid import HybridRetriever, combine_scores, get_retriever
from onpz_rag.retrieval.query_expansion import QueryExpander


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document="doc.md",
        document_title="Doc",
        section="Section",
        subsection=None,
        type="text",
        text=text,
        token_estimate=10,
        char_count=len(text),
    )


class RetrievalLogicTest(unittest.TestCase):
    def test_bm25_ranks_matching_chunk_first(self) -> None:
        chunks = [
            make_chunk("c1", "Давление в колонне К-1 составляет 0,45 МПа."),
            make_chunk("c2", "Температура мазута перед вакуумной колонной 400 °C."),
        ]
        bm25 = BM25Retriever.from_chunks(chunks)
        hits = bm25.search("давление колонна К-1", top_k=2)
        self.assertEqual(hits[0].chunk_id, "c1")

    def test_hybrid_selective_backend_avoids_unused_retriever(self) -> None:
        chunks = [make_chunk("c1", "Текст")]
        bm25 = MagicMock()
        bm25.search.return_value = [SearchHit("c1", 3.0)]
        vector = MagicMock()
        vector.search.return_value = [SearchHit("c1", 0.9)]

        retriever = HybridRetriever(chunks=chunks, bm25=bm25, vector=vector)

        retriever.search("вопрос", top_k=1, method="bm25")
        bm25.search.assert_called_once()
        vector.search.assert_not_called()

        bm25.reset_mock()
        vector.reset_mock()
        retriever.search("вопрос", top_k=1, method="vector")
        vector.search.assert_called_once()
        bm25.search.assert_not_called()

    def test_combine_scores_fuses_normalized_scores(self) -> None:
        fused = combine_scores(
            {"a": 10.0, "b": 0.0},
            {"a": 0.2, "b": 0.9},
            alpha=0.7,
            top_k=2,
        )
        self.assertEqual(fused[0].chunk_id, "a")
        self.assertAlmostEqual(fused[0].score, 0.7, places=6)

    def test_query_expander_loads_yaml_and_avoids_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "glossary.yaml"
            path.write_text(
                'abbreviations:\n  "АВТ": "атмосферно-вакуумная трубчатка"\n',
                encoding="utf-8",
            )
            expander = QueryExpander.from_yaml(path)

        expanded = expander.expand("Какие параметры у АВТ?")
        self.assertIn("атмосферно-вакуумная трубчатка", expanded)
        plain = "Какое давление в колонне К-1?"
        self.assertEqual(expander.expand(plain), plain)


class BuiltIndexIntegrationTest(unittest.TestCase):
    def test_built_index_search_and_validation(self) -> None:
        settings = load_settings()
        required = (
            settings.chunks_path,
            settings.bm25_tokens_path,
            settings.faiss_index_path,
            settings.faiss_ids_path,
        )
        if not all(path.exists() for path in required):
            self.skipTest("Index files are not built in data/index/")

        settings.retrieval.local_files_only = True
        retriever = get_retriever(settings)
        self.assertIs(get_retriever(settings), retriever)

        for method in ("hybrid", "bm25", "vector"):
            hits = retriever.search("Какое давление в колонне К-1?", top_k=3, method=method)
            self.assertEqual(len(hits), 3)

        with self.assertRaises(ValueError):
            retriever.search("вопрос", top_k=0)
        with self.assertRaises(ValueError):
            retriever.search("вопрос", alpha=1.5)
        with self.assertRaises(ValueError):
            retriever.search("вопрос", method="unknown")


if __name__ == "__main__":
    unittest.main()
