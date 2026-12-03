"""Tests for UI formatting helpers without launching Gradio."""

import unittest

from onpz_rag.config import load_settings
from onpz_rag.domain.models import LLMStatus, SourceCard
from onpz_rag.ui.app import category_choices, example_choices, load_example_queries
from onpz_rag.ui.components import (
    build_assistant_content,
    format_llm_status,
    format_meta,
    render_sources_markdown,
)


class UIComponentsTest(unittest.TestCase):
    def test_truncation_grammar_in_meta(self) -> None:
        one = format_meta(
            latency_s=1.0,
            retrieval_latency_s=0.1,
            generation_latency_s=0.9,
            prompt_tokens=10,
            completion_tokens=2,
            top_k=10,
            alpha=0.7,
            method="hybrid",
            model="test",
            sources_count=9,
            context_truncated=True,
            omitted_sources=1,
            max_context_chars=9000,
            refused=False,
            answer="ответ",
        )
        self.assertIn("1 не поместился", one)

        two = format_meta(
            latency_s=1.0,
            retrieval_latency_s=0.1,
            generation_latency_s=0.9,
            prompt_tokens=10,
            completion_tokens=2,
            top_k=10,
            alpha=0.7,
            method="hybrid",
            model="test",
            sources_count=8,
            context_truncated=True,
            omitted_sources=2,
            max_context_chars=9000,
            refused=False,
            answer="ответ",
        )
        self.assertIn("2 не поместились", two)

    def test_refusal_rendered_as_quote(self) -> None:
        content = build_assistant_content("Информация не найдена в регламенте.", True, [])
        self.assertTrue(content.startswith("> Информация не найдена в регламенте."))

    def test_table_row_wrapped_in_fence(self) -> None:
        source = SourceCard(
            number=1,
            chunk_id="doc__001",
            score=0.5,
            document="doc.md",
            section="Раздел",
            subsection=None,
            type="table_row",
            text="| a | `b` |",
        )
        rendered = render_sources_markdown([source], method="hybrid")
        self.assertIn("```\n| a | `b` |\n```", rendered)

    def test_llm_status_formatting(self) -> None:
        self.assertIn("🟢", format_llm_status(LLMStatus(ok=True, model="t-lite")))
        self.assertIn("🔴", format_llm_status(LLMStatus(ok=False, error="timeout")))

    def test_example_queries_and_categories_load_all_items(self) -> None:
        queries = load_example_queries(load_settings().eval_dataset_path)
        self.assertEqual(len(queries), 25)
        categories = category_choices(queries)
        self.assertEqual(len(categories), 5)
        self.assertEqual(len(example_choices(queries, "trap")), 3)


if __name__ == "__main__":
    unittest.main()
