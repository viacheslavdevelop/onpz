"""Streamlined Gradio UI backed by RAGService with streaming generation."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from onpz_rag.config import Settings, load_settings
from onpz_rag.generation.prompt import REFUSAL_PHRASE, is_refusal, sanitize_citations
from onpz_rag.generation.service import RAGService
from onpz_rag.ui.components import (
    build_assistant_content,
    format_llm_status,
    format_meta,
    render_sources_markdown,
)

CATEGORY_TITLES = {
    "factual": "Фактологические",
    "procedural": "Процедурные",
    "synonym_abbreviation": "Синонимы и аббревиатуры",
    "numeric_tabular": "Числовые и табличные",
    "trap": "Ловушки (ответа нет)",
}


def load_example_queries(dataset_path: Path) -> list[dict]:
    """Load sample questions (without reference answers) from dataset JSON."""
    if not dataset_path.is_file():
        return []
    try:
        items = json.loads(dataset_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [item for item in items if item.get("query_text")]


def category_choices(queries: list[dict]) -> list[tuple[str, str]]:
    """Return (label, key) category pairs preserving dataset order."""
    seen: list[str] = []
    for query in queries:
        category = query.get("category")
        if category and category not in seen:
            seen.append(category)
    return [
        (CATEGORY_TITLES.get(category, category), category)
        for category in seen
        if category in CATEGORY_TITLES
    ]


def example_choices(queries: list[dict], category: str | None) -> list[str]:
    if category is None:
        return [query["query_text"] for query in queries]
    return [query["query_text"] for query in queries if query.get("category") == category]


def build_ui(
    service: RAGService | None = None,
    *,
    settings: Settings | None = None,
) -> gr.Blocks:
    cfg = settings or (service.settings if service is not None else load_settings())
    queries = load_example_queries(cfg.eval_dataset_path)
    categories = category_choices(queries)
    default_category = categories[0][1] if categories else None
    default_questions = example_choices(queries, default_category)

    def get_svc() -> RAGService:
        nonlocal service
        if service is None:
            service = RAGService.from_settings(cfg)
        return service

    with gr.Blocks(title="ONPZ RAG — ЭЛОУ-АВТ") as demo:
        gr.Markdown(
            "# RAG-ассистент по регламенту ЭЛОУ-АВТ\n"
            "Гибридный поиск (BM25 + FAISS) с верифицированными ссылками `[n]`."
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Параметры поиска")
                top_k = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=cfg.retrieval.default_top_k,
                    step=1,
                    label="top_k",
                )
                alpha = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=cfg.retrieval.default_alpha,
                    step=0.05,
                    label="alpha (вес BM25)",
                )
                method = gr.Radio(
                    choices=["hybrid", "bm25", "vector"],
                    value=cfg.retrieval.default_method,
                    label="Метод поиска",
                )
                expand_abbrev = gr.Checkbox(
                    label="Раскрывать аббревиатуры",
                    value=False,
                )
                show_context = gr.Checkbox(
                    label="Показывать контекст LLM",
                    value=False,
                )

                gr.Markdown("### Статус LLM")
                llm_status = gr.Markdown("Проверка соединения…")
                check_button = gr.Button("Проверить соединение")

                if queries:
                    gr.Markdown("### Примеры запросов")
                    if categories:
                        category_dropdown = gr.Dropdown(
                            choices=categories,
                            value=default_category,
                            label="Категория",
                        )
                    else:
                        category_dropdown = None
                    example_dropdown = gr.Dropdown(
                        choices=default_questions,
                        value=default_questions[0] if default_questions else None,
                        label="Вопрос из регламента",
                    )
                    trap_note = gr.Markdown(
                        "В регламенте нет ответа, ожидается отказ."
                        if default_category == "trap"
                        else "",
                        visible=default_category == "trap",
                    )
                    example_button = gr.Button("Подставить и спросить")
                else:
                    category_dropdown = None
                    example_dropdown = None
                    trap_note = None
                    example_button = None

                clear_button = gr.Button("Очистить чат")

            with gr.Column(scale=4):
                chatbot = gr.Chatbot(
                    type="messages",
                    height=500,
                    show_copy_button=True,
                    sanitize_html=True,
                    label="Диалог",
                )
                with gr.Row():
                    question_box = gr.Textbox(
                        placeholder="Например: какое давление поддерживается в колонне К-1?",
                        label="Вопрос",
                        scale=4,
                    )
                    send_button = gr.Button("Отправить", variant="primary", scale=1)

                meta_md = gr.Markdown()

                with gr.Accordion("Источники контекста", open=True):
                    sources_md = gr.Markdown("_Задайте вопрос, чтобы увидеть источники._")

                with gr.Accordion("Сырой контекст LLM", open=False, visible=False) as context_acc:
                    context_code = gr.Code(
                        language=None,
                        interactive=False,
                        lines=12,
                        label="Контекст",
                    )

        def check_llm() -> str:
            svc = get_svc()
            return format_llm_status(svc.llm_client.probe(timeout_s=1.5), cfg.llm.base_url)

        def handle_question(
            question: str,
            history: list[dict] | None,
            top_k_value: int,
            alpha_value: float,
            method_value: str,
            expand_value: bool,
            show_context_value: bool,
        ) -> Iterator[tuple]:
            messages = list(history or [])
            clean_question = (question or "").strip()
            if not clean_question:
                gr.Warning("Введите вопрос.")
                yield (
                    messages,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
                return

            svc = get_svc()
            started_at = time.perf_counter()
            messages.append({"role": "user", "content": clean_question})
            messages.append({"role": "assistant", "content": "…"})

            view, deltas = svc.ask_stream(
                clean_question,
                top_k=int(top_k_value),
                alpha=float(alpha_value),
                expand_abbrev=bool(expand_value),
                method=method_value,
            )
            sources_markdown = render_sources_markdown(view.sources, method=method_value)

            yield (
                messages,
                "",
                sources_markdown,
                gr.update(visible=bool(show_context_value)),
                view.context or "Контекст пуст.",
                gr.update(),
            )

            gen_started = time.perf_counter()
            chunks: list[str] = []
            try:
                for delta in deltas:
                    chunks.append(delta)
                    messages[-1] = {"role": "assistant", "content": "".join(chunks)}
                    yield (
                        messages,
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                    )
            except Exception as exc:  # noqa: BLE001
                messages[-1] = {
                    "role": "assistant",
                    "content": f"⚠️ Ошибка генерации: {exc}",
                }
                status_md = format_llm_status(svc.llm_client.probe(timeout_s=1.0), cfg.llm.base_url)
                yield (
                    messages,
                    "⚠️ Ответ не получен.",
                    sources_markdown,
                    gr.update(visible=bool(show_context_value)),
                    view.context or "Контекст пуст.",
                    status_md,
                )
                return

            gen_latency = time.perf_counter() - gen_started
            total_latency = time.perf_counter() - started_at

            final_answer = sanitize_citations("".join(chunks).strip(), view.context)
            refused = is_refusal(final_answer)
            if refused:
                final_answer = REFUSAL_PHRASE

            messages[-1] = {
                "role": "assistant",
                "content": build_assistant_content(final_answer, refused, view.sources),
            }
            meta_text = format_meta(
                latency_s=total_latency,
                retrieval_latency_s=view.latency_s,
                generation_latency_s=gen_latency,
                prompt_tokens=0,
                completion_tokens=0,
                top_k=int(top_k_value),
                alpha=float(alpha_value),
                method=method_value,
                model=svc.llm_client.config.model,
                sources_count=len(view.sources),
                context_truncated=view.context_truncated,
                omitted_sources=view.omitted_sources,
                max_context_chars=cfg.llm.max_context_chars,
                refused=refused,
                answer=final_answer,
            )
            status_ok = format_llm_status(svc.llm_client.probe(timeout_s=1.0), cfg.llm.base_url)
            yield (
                messages,
                meta_text,
                sources_markdown,
                gr.update(visible=bool(show_context_value)),
                view.context or "Контекст пуст.",
                status_ok,
            )

        def clear_chat() -> tuple:
            return (
                [],
                "",
                "_Задайте вопрос, чтобы увидеть источники._",
                gr.update(visible=False),
                "",
            )

        def update_examples(category_value: str):
            question_values = example_choices(queries, category_value)
            is_trap = category_value == "trap"
            return (
                gr.update(
                    choices=question_values,
                    value=question_values[0] if question_values else None,
                ),
                gr.update(
                    value="В регламенте нет ответа, ожидается отказ." if is_trap else "",
                    visible=is_trap,
                ),
            )

        inputs = [question_box, chatbot, top_k, alpha, method, expand_abbrev, show_context]
        outputs = [chatbot, meta_md, sources_md, context_acc, context_code, llm_status]

        question_box.submit(fn=handle_question, inputs=inputs, outputs=outputs)
        send_button.click(fn=handle_question, inputs=inputs, outputs=outputs)
        if example_button is not None and example_dropdown is not None:
            example_button.click(
                fn=handle_question,
                inputs=[example_dropdown, *inputs[1:]],
                outputs=outputs,
            )
        if category_dropdown is not None and example_dropdown is not None and trap_note is not None:
            category_dropdown.change(
                fn=update_examples,
                inputs=category_dropdown,
                outputs=[example_dropdown, trap_note],
            )

        clear_button.click(
            fn=clear_chat,
            inputs=None,
            outputs=[chatbot, meta_md, sources_md, context_acc, context_code],
        )
        show_context.change(
            fn=lambda show: gr.update(visible=bool(show)),
            inputs=show_context,
            outputs=context_acc,
        )
        check_button.click(fn=check_llm, inputs=None, outputs=llm_status)
        demo.load(fn=check_llm, inputs=None, outputs=llm_status)

    return demo


def launch_ui(
    *,
    host: str | None = None,
    port: int | None = None,
    share: bool = False,
    inbrowser: bool = False,
    settings: Settings | None = None,
) -> None:
    cfg = settings or load_settings()
    demo = build_ui(settings=cfg)
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=host or cfg.server.ui_host,
        server_port=port or cfg.server.ui_port,
        share=share,
        inbrowser=inbrowser,
        show_api=False,
    )
