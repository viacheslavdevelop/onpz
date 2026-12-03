"""Tests for markdown chunking and math normalization."""

import unittest

from onpz_rag.config import IngestionConfig
from onpz_rag.ingestion.chunker import chunk_markdown_text
from onpz_rag.text import humanize_math


class ChunkerTest(unittest.TestCase):
    def test_parses_sections_lists_and_tables(self) -> None:
        doc = """# Обзор ЭЛОУ-АВТ

## 1. Режим блока

### 1.1. Параметры

Рабочее давление $1{,}2\\text{--}1{,}6\\text{ МПа}$.

Последовательность действий:
1. Первый шаг процесса.
2. Второй шаг процесса.
3. Третий шаг процесса.

| Параметр | Значение |
| :--- | :--- |
| Температура, $^\\circ\\text{C}$ | 115–135 |
| Давление, МПа | 1,2–1,6 |
"""
        chunks = chunk_markdown_text(
            doc,
            document_name="01_test.md",
            stem="01_test",
            config=IngestionConfig(),
        )
        types = [chunk.type for chunk in chunks]
        self.assertEqual(
            types,
            ["text", "list_item", "list_item", "list_item", "table_row", "table_row"],
        )
        self.assertEqual(chunks[0].document_title, "Обзор ЭЛОУ-АВТ")
        self.assertEqual(chunks[0].section, "1. Режим блока")
        self.assertEqual(chunks[0].subsection, "1.1. Параметры")
        self.assertIn("1,2–1,6 МПа", chunks[0].text)
        self.assertNotIn("$", chunks[0].text)
        self.assertEqual(chunks[1].list_intro, "Последовательность действий:")
        self.assertEqual(chunks[4].table_columns, ["Параметр", "Значение"])
        self.assertEqual(chunks[4].table_row_index, 1)

    def test_humanize_math_handles_superscripts_and_operators(self) -> None:
        self.assertEqual(
            humanize_math("Порог $\\ge 10\\text{ м}^3$ при $120\\,^\\circ\\text{C}$"),
            "Порог ≥ 10 м³ при 120 °C",
        )


if __name__ == "__main__":
    unittest.main()
