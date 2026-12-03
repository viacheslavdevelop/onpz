"""Pure formatting helpers for the Gradio UI (no Gradio dependency)."""

from __future__ import annotations

import re

from onpz_rag.domain.models import LLMStatus, SourceCard

MAX_LABEL_LENGTH = 90
SCORE_DIGITS = 3

METHOD_TITLES = {
    "hybrid": "гибридный",
    "bm25": "BM25",
    "vector": "векторный",
}


def truncate(text: str, limit: int = MAX_LABEL_LENGTH) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rstrip() + "…"


def source_location(source: SourceCard) -> str:
    return source.section or source.subsection or ""


def format_llm_status(status: LLMStatus, base_url: str = "") -> str:
    if status.ok:
        model = status.model or "модель не указана"
        return f"🟢 **LLM доступна** · модель `{model}`"
    error = status.error or "причина неизвестна"
    endpoint = f" (`{base_url}`)" if base_url else ""
    return f"🔴 **LLM недоступна**{endpoint} · {error}"


def compact_sources_line(sources: list[SourceCard]) -> str:
    if not sources:
        return "**Источники:** не найдены."
    parts = []
    for source in sources:
        location = source_location(source)
        desc = f"{source.document} — {location}" if location else source.document
        parts.append(f"[{source.number}] {desc}")
    return "**Источники:** " + "; ".join(parts)


def _fenced_code(text: str) -> str:
    runs = [len(match.group(0)) for match in re.finditer(r"`+", text)]
    fence = "`" * max(3, max(runs, default=0) + 1)
    return f"{fence}\n{text.strip()}\n{fence}"


def render_sources_markdown(sources: list[SourceCard], method: str = "hybrid") -> str:
    """Render all context sources into a single clean Markdown document."""
    if not sources:
        return "_Источники не найдены._"

    method_label = METHOD_TITLES.get(method, method)
    blocks: list[str] = []
    for source in sources:
        location = source_location(source)
        title = f"{source.document} — {location}" if location else source.document
        header = f"#### [{source.number}] {truncate(title)}"
        meta = (
            f"`{source.chunk_id}` · {source.type} · "
            f"score={source.score:.{SCORE_DIGITS}f} ({method_label})"
        )
        body_raw = source.text.strip()
        if source.type == "table_row":
            body = _fenced_code(body_raw) if body_raw else "_Текст фрагмента пуст._"
        else:
            body = body_raw or "_Текст фрагмента пуст._"

        section = f"{header}\n\n{meta}\n\n{body}"
        if source.expanded_text.strip():
            section += (
                "\n\n_Соседние пункты процедуры:_\n\n"
                f"{source.expanded_text.strip()}"
            )
        blocks.append(section)
    return "\n\n---\n\n".join(blocks)


def format_meta(
    *,
    latency_s: float,
    retrieval_latency_s: float,
    generation_latency_s: float,
    prompt_tokens: int,
    completion_tokens: int,
    top_k: int,
    alpha: float,
    method: str,
    model: str,
    sources_count: int,
    context_truncated: bool,
    omitted_sources: int,
    max_context_chars: int,
    refused: bool,
    answer: str,
) -> str:
    lines = [
        (
            f"⏱ {latency_s:.1f} с "
            f"(поиск {retrieval_latency_s:.1f} / генерация {generation_latency_s:.1f}) · "
            f"tokens {prompt_tokens} in / {completion_tokens} out"
        ),
        f"top_k={top_k} · alpha={alpha} · метод={method} · модель={model}",
        f"Источников в контексте: {sources_count}",
    ]
    if context_truncated:
        total = sources_count + omitted_sources
        verb = (
            "не поместился"
            if omitted_sources % 10 == 1 and omitted_sources % 100 != 11
            else "не поместились"
        )
        lines.append(
            f"В контекст вошли {sources_count} из {total} источников; "
            f"{omitted_sources} {verb} из-за лимита {max_context_chars} символов."
        )
    if refused:
        lines.append("_Модель не нашла ответа в переданном контексте._")
    elif answer == "":
        lines.append("⚠️ Модель вернула пустой ответ. Попробуйте переформулировать вопрос.")
    return "\n\n".join(lines)


def build_assistant_content(answer: str, refused: bool, sources: list[SourceCard]) -> str:
    sources_line = compact_sources_line(sources)
    if refused:
        return (
            f"> {answer}\n\n"
            "_Модель не нашла ответа в переданном контексте._\n\n"
            f"{sources_line}"
        )
    if not answer:
        return (
            "⚠️ Модель вернула пустой ответ. Попробуйте переформулировать вопрос.\n\n"
            f"{sources_line}"
        )
    return f"{answer}\n\n{sources_line}"
