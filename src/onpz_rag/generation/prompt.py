"""Prompt templates, context window packing, and citation post-processing."""

from __future__ import annotations

import re

from onpz_rag.domain.models import Chunk, ContextBlock, SearchHit
from onpz_rag.text import humanize_math

REFUSAL_PHRASE = "Информация не найдена в регламенте."
DEFAULT_MAX_CONTEXT_CHARS = 9000

CONTEXT_SOURCE_PATTERN = re.compile(r"^\[(\d+)\]", re.MULTILINE)
CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

SYSTEM_PROMPT = """Ты — инженер-технолог нефтеперерабатывающего завода, работающий с технологическим регламентом комплекса ЭЛОУ-АВТ.

Правила ответа:
1. Отвечай только по блокам контекста, которые приведены в сообщении пользователя. Внешние знания и предположения запрещены.
2. Если в контексте нет ответа, ответь ровно: «Информация не найдена в регламенте.» — и больше ничего не добавляй. Не смешивай отказ с содержательным ответом.
3. После каждого утверждения указывай номер источника в квадратных скобках: [1], [2]. Используй только номера, которые есть в контексте.
4. Числа, единицы измерения, температуры и давления приводи дословно, как в контексте. Не округляй, не пересчитывай и не переводи в другие единицы.
5. Если данные в разных блоках противоречат друг другу, укажи оба значения со ссылками на источники.
6. Отвечай на русском языке в кратком техническом стиле, без вступлений, извинений и общих рассуждений.
7. Не пересказывай вопрос и не добавляй разделы «Введение» и «Заключение».
8. Не используй LaTeX и служебную разметку; записывай числа, единицы и формулы обычным текстом.
9. Не пересказывай контекст целиком и не добавляй пояснений, без которых ответ остаётся полным.
10. Ответ должен содержать не более 150 слов. Не копируй длинные предложения из контекста, формулируй шаги кратко.
"""


def _chunk_location(chunk: Chunk) -> str:
    parts = [chunk.section, chunk.subsection]
    return " / ".join(part for part in parts if part)


def _format_chunk_header(number: int, chunk: Chunk) -> str:
    fields = [f"chunk_id={chunk.chunk_id}", f"document={chunk.document}"]
    if chunk.section:
        fields.append(f"section={chunk.section}")
    if chunk.subsection:
        fields.append(f"subsection={chunk.subsection}")
    return f"[{number}] " + " | ".join(fields)


def _format_chunk_body(chunk: Chunk, extra_chunks: tuple[Chunk, ...] = ()) -> str:
    text = humanize_math(chunk.text.strip())
    if not extra_chunks:
        return text
    additions = [
        humanize_math(extra.text.strip()) for extra in extra_chunks if extra.text.strip()
    ]
    if not additions:
        return text
    return text + "\n\n" + "\n".join(additions)


def _format_block(number: int, chunk: Chunk, extra_chunks: tuple[Chunk, ...] = ()) -> str:
    return f"{_format_chunk_header(number, chunk)}\n{_format_chunk_body(chunk, extra_chunks)}"


def build_context_blocks(
    hits: list[SearchHit],
    chunk_lookup: dict[str, Chunk],
    expanded_chunks: dict[str, list[Chunk]] | None = None,
    *,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> list[ContextBlock]:
    """Pack retrieved chunks into numbered blocks respecting max_context_chars."""
    blocks: list[ContextBlock] = []
    current_length = 0
    number = 0

    for hit in hits:
        chunk = chunk_lookup.get(hit.chunk_id)
        if chunk is None:
            continue

        number += 1
        extras = tuple((expanded_chunks or {}).get(hit.chunk_id) or ())
        text = _format_block(number, chunk, extras)
        separator_length = 2 if blocks else 0
        if blocks and current_length + separator_length + len(text) > max_context_chars:
            break

        blocks.append(ContextBlock(number=number, chunk=chunk, extra_chunks=extras, text=text))
        current_length += separator_length + len(text)

    return blocks


def render_context(blocks: list[ContextBlock]) -> str:
    return "\n\n".join(block.text for block in blocks)


def build_context(
    hits: list[SearchHit],
    chunk_lookup: dict[str, Chunk],
    expanded_chunks: dict[str, list[Chunk]] | None = None,
    *,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    return render_context(
        build_context_blocks(
            hits,
            chunk_lookup,
            expanded_chunks,
            max_context_chars=max_context_chars,
        )
    )


def build_messages(query: str, context: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Контекст:\n{context}\n\nВопрос: {query}"},
    ]


def format_sources_from_blocks(blocks: list[ContextBlock]) -> str:
    lines = ["**Источники:**"]
    for block in blocks:
        location = humanize_math(_chunk_location(block.chunk))
        description = f"{block.chunk.document}, {location}" if location else block.chunk.document
        lines.append(f"{block.number}. `{block.chunk_id}` — {description}")
    return "\n".join(lines)


def sanitize_citations(answer: str, context: str) -> str:
    """Strip citation numbers [n] that do not exist in the context."""
    source_numbers = [int(number) for number in CONTEXT_SOURCE_PATTERN.findall(context)]
    if not source_numbers:
        return answer

    max_source = max(source_numbers)

    def replace(match: re.Match) -> str:
        numbers = [number.strip() for number in match.group(1).split(",")]
        kept = [
            number
            for number in numbers
            if number.isdigit() and 1 <= int(number) <= max_source
        ]
        return f"[{', '.join(kept)}]" if kept else ""

    cleaned = CITATION_PATTERN.sub(replace, answer)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    cleaned = re.sub(r",\s*([.;])", r"\1", cleaned)
    cleaned = re.sub(r"^\s*[.,;]\s*", "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def is_refusal(answer: str) -> bool:
    """Return True if the answer starts with the canonical refusal phrase."""
    normalized = re.sub(r"[^\w\s]", "", answer.lower())
    normalized = " ".join(normalized.split())
    return normalized.startswith("информация не найдена")
