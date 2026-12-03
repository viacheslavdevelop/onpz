# ONPZ RAG — система поиска и ответов по технологическому регламенту ЭЛОУ-АВТ

Сервис гибридного поиска (BM25 + FAISS) и генерации ответов с проверкой ссылок на источники `[n]` через локальную LLM с OpenAI-совместимым API (`llama-server`).

## Архитектура

```text
onpz/
├── configs/
│   ├── settings.yaml       # конфигурация путей, ingestion, retrieval, LLM и серверов
│   └── glossary.yaml       # словарь доменных аббревиатур и синонимов
├── data/
│   ├── raw/                # исходные документы (.pdf, .doc, .docx)
│   ├── processed/          # подготовленный markdown-корпус (10 документов)
│   └── index/              # генерируемые чанки, BM25-токены и FAISS-индекс (в .gitignore)
├── eval/
│   ├── dataset.json        # размеченный набор из 25 тестовых запросов
│   └── runs/               # результаты прогонов оценки (в .gitignore)
├── src/onpz_rag/
│   ├── config.py           # Settings (YAML + env overrides)
│   ├── text.py             # нормализация LaTeX-формул и лемматизатор pymorphy3
│   ├── domain/             # Chunk, SearchHit, SourceCard, RetrievalResult, RAGAnswer
│   ├── ingestion/          # структурный чанкер и сборка индексов
│   ├── retrieval/          # BM25Retriever, VectorRetriever, HybridRetriever, QueryExpander
│   ├── generation/         # LLMClient (sync + SSE stream), PromptBuilder, RAGService
│   ├── evaluation/         # расчёт Recall@k, MRR@k и отчётов генерации
│   ├── api/                # FastAPI (/health, /v1/retrieve, /v1/ask, /v1/ask/stream)
│   ├── ui/                 # Gradio-интерфейс со стримингом
│   └── cli.py              # CLI `onpz`
└── tests/                  # unit- и интеграционные тесты
```

## Стек

- **Чанкинг и нормализация**: структурный markdown-парсер (разделы, пункты процедур `list_item`, строки таблиц `table_row`), очистка inline-LaTeX при индексации
- **Лексический поиск**: `rank_bm25` (`BM25Okapi`) + лемматизация `pymorphy3` (хранение токенов в JSON без `pickle`)
- **Векторный поиск**: `sentence-transformers` (`sergeyzh/rubert-tiny-turbo`) + `faiss-cpu` (`IndexFlatIP`)
- **Гибридный поиск**: min-max нормализация кандидатов + взвешенная сумма `alpha * bm25 + (1 - alpha) * vector`
- **LLM**: OpenAI-совместимый клиент (`httpx`, sync и SSE streaming), настроенный на `llama-server` (`T-lite-it-2.1`)
- **API / UI / CLI**: `FastAPI` + `uvicorn`, `Gradio 5`, `Typer`

## Быстрый старт

### 1. Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Сборка индексов

```bash
onpz ingest
```

Команда разобьёт документы из `data/processed/` на чанки и сохранит `chunks.jsonl`, `bm25_tokens.json`, `faiss_index.bin` и `faiss_chunk_ids.json` в `data/index/`.

### 3. Запуск одной командой (`llama-server` + UI/API)

```bash
# Поднять llama-server + Gradio UI и открыть браузер:
onpz up
# или через Makefile:
make up

# Без обращения к HuggingFace Hub (локальный кэш):
onpz up --offline

# Поднять llama-server + FastAPI вместо Gradio:
onpz up --mode api
```

По `Ctrl+C` процесс корректно останавливает запущенный им `llama-server`. Если `llama-server` уже запущен на `127.0.0.1:8080`, `onpz up` переиспользует его.

### 4. Ручной запуск по отдельности (при необходимости)

```bash
# Терминал 1: LLM
llama-server -m Models/T-lite-it-2.1-Q4_K_M.gguf -c 8192 -ngl 99 -fa on --jinja --host 127.0.0.1 --port 8080

# Терминал 2: проверка и запуск
onpz check
onpz ask "Какое давление поддерживается в отбензинивающей колонне К-1?"
onpz ask "Какое давление в К-1?" --retrieve-only
onpz api
onpz ui --browser
```

### Docker Compose

Для запуска `llama-server` и API в контейнерах (при наличии GGUF-модели в `Models/`):

```bash
docker compose up --build
# с веб-интерфейсом:
docker compose --profile ui up --build
```

## REST API

- `GET /health` — статус загруженных чанков и доступности LLM
- `POST /v1/retrieve` — поиск и сборка контекста без обращения к LLM
- `POST /v1/ask` — полный RAG-ответ со списком источников и `usage`
- `POST /v1/ask/stream` — потоковый ответ по SSE (`event: sources`, `event: token`, `event: done`)

## Конфигурация

Базовые настройки задаются в [`configs/settings.yaml`](configs/settings.yaml) и переопределяются переменными окружения:

| Переменная | Назначение |
|---|---|
| `ONPZ_CONFIG` | путь к альтернативному YAML-конфигу |
| `ONPZ_PROCESSED_DIR` | каталог с markdown-корпусом |
| `ONPZ_INDEX_DIR` | каталог с индексами |
| `ONPZ_LOCAL_FILES_ONLY` | загружать модель эмбеддингов только из локального кэша (`1`/`true`) |
| `LLM_BASE_URL` | URL OpenAI-совместимого API (по умолчанию `http://127.0.0.1:8080/v1`) |
| `LLM_MODEL` | имя модели |
| `LLM_TIMEOUT` | таймаут запроса к LLM в секундах |

## Оценка качества и тесты

Оценка retrieval на размеченном наборе [`eval/dataset.json`](eval/dataset.json):

```bash
onpz eval
# с прогоном генерации при запущенном llama-server:
onpz eval --with-generation --tag baseline
```

Линтер и тесты:

```bash
make lint
make test
```
