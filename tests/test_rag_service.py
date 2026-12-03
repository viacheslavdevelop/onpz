"""Tests for RAGService and LLMClient without network calls."""

import unittest
from unittest.mock import MagicMock

from onpz_rag.config import LLMConfig, Settings
from onpz_rag.domain.models import Chunk, SearchHit
from onpz_rag.generation.llm_client import LLMClient
from onpz_rag.generation.service import RAGError, RAGService
from onpz_rag.retrieval.query_expansion import QueryExpander


def make_chunk(
    chunk_id: str,
    text: str,
    *,
    chunk_type: str = "text",
    list_intro: str | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document="03_reglament_at_rezhim_k1_k2.md",
        document_title="Регламент",
        section="3. Режим работы колонн К-1 и К-2",
        subsection="3.1. Давление",
        type=chunk_type,  # type: ignore[arg-type]
        list_intro=list_intro,
        text=text,
        token_estimate=10,
        char_count=len(text),
    )


class StubRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.chunk_lookup = {chunk.chunk_id: chunk for chunk in chunks}
        self.list_groups: dict = {}
        self.last_query: str | None = None

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        alpha: float = 0.7,
        method: str = "hybrid",
        pool_size: int = 20,
    ) -> list[SearchHit]:
        self.last_query = query
        return [SearchHit(chunk.chunk_id, 1.0) for chunk in self.chunks[:top_k]]


class RagServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = [
            make_chunk("c1", "Давление в колонне К-1 составляет 0,15 МПа."),
            make_chunk(
                "c2",
                "Температура верха колонны 120 °C, мощность $8{,}4\\text{ млн т/год}$.",
            ),
        ]
        self.retriever = StubRetriever(self.chunks)
        self.llm = MagicMock(spec=LLMClient)
        self.llm.config = LLMConfig()
        self.service = RAGService(
            retriever=self.retriever,
            llm_client=self.llm,
            expander=QueryExpander({"АВТ": "атмосферно-вакуумная трубчатка"}),
            settings=Settings(),
        )

    def _ask(self, text: str, **kwargs):
        self.llm.chat.return_value = {
            "text": text,
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            "latency_s": 0.5,
        }
        return self.service.ask("Какое давление в колонне К-1?", **kwargs)

    def test_ask_returns_sources_matching_context(self) -> None:
        result = self._ask("Давление 0,15 МПа [1].")
        self.assertEqual([source.number for source in result.sources], [1, 2])
        self.assertIn("[1]", result.answer)
        self.assertEqual(result.usage.prompt_tokens, 100)
        self.assertEqual(result.usage.completion_tokens, 20)

    def test_citation_outside_context_is_removed(self) -> None:
        result = self._ask("Давление 0,15 МПа [1] [9].")
        self.assertIn("[1]", result.answer)
        self.assertNotIn("[9]", result.answer)

    def test_refusal_is_normalized_to_exact_phrase(self) -> None:
        result = self._ask("Информация не найдена в регламенте. [1]")
        self.assertTrue(result.refused)
        self.assertEqual(result.answer, "Информация не найдена в регламенте.")

    def test_retrieve_does_not_call_llm(self) -> None:
        view = self.service.retrieve("Какое давление в колонне К-1?")
        self.assertEqual(len(view.sources), 2)
        self.llm.chat.assert_not_called()

    def test_empty_question_raises(self) -> None:
        with self.assertRaises(RAGError):
            self.service.retrieve("   ")

    def test_search_query_respects_abbreviation_flag(self) -> None:
        self.service.retrieve("Какие параметры у АВТ?", expand_abbrev=False)
        self.assertEqual(self.retriever.last_query, "Какие параметры у АВТ?")

        self.service.retrieve("Какие параметры у АВТ?", expand_abbrev=True)
        self.assertIn("атмосферно-вакуумная трубчатка", self.retriever.last_query or "")

    def test_ask_stream_yields_deltas(self) -> None:
        self.llm.stream_chat.return_value = iter(["Давление ", "0,15 МПа [1]."])
        view, deltas = self.service.ask_stream("Какое давление?")
        self.assertEqual(len(view.sources), 2)
        self.assertEqual("".join(deltas), "Давление 0,15 МПа [1].")

    def test_expanded_siblings_attached_to_source(self) -> None:
        intro = "При превышении давления необходимо:"
        primary = make_chunk(
            "item1", "1. Снизить подачу.", chunk_type="list_item", list_intro=intro
        )
        sibling = make_chunk("item2", "2. Открыть сброс.", chunk_type="list_item", list_intro=intro)
        retriever = StubRetriever([primary])
        retriever.list_groups = {
            (primary.document, primary.section, primary.subsection, intro): [primary, sibling]
        }
        svc = RAGService(retriever=retriever, llm_client=self.llm, settings=Settings())
        view = svc.retrieve("Что делать?")
        self.assertEqual(view.sources[0].expanded_chunk_ids, ["item2"])
        self.assertIn("Открыть сброс", view.sources[0].expanded_text)

    def test_llm_client_urls(self) -> None:
        client = LLMClient(LLMConfig(base_url="http://127.0.0.1:9090/v1/"))
        self.assertEqual(client.chat_url, "http://127.0.0.1:9090/v1/chat/completions")
        self.assertEqual(client.models_url, "http://127.0.0.1:9090/v1/models")


if __name__ == "__main__":
    unittest.main()
