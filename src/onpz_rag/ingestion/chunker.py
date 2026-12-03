"""Structure-aware markdown chunker (section/subsection, list items, table rows)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from onpz_rag.config import IngestionConfig
from onpz_rag.domain.models import Chunk
from onpz_rag.text import humanize_math

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:\-|]+\|?\s*$")
LIST_ITEM_RE = re.compile(r"^\s*(?:[*\-]|\d+\.)\s+.+$")


def estimate_tokens(text: str, tokens_per_word: float = 1.3) -> int:
    """Rough token count estimate without loading an external tokenizer."""
    words = re.findall(r"\S+", text)
    return max(1, round(len(words) * tokens_per_word))


@dataclass
class _Unit:
    section: str
    subsection: str | None
    lines: list[str] = field(default_factory=list)


@dataclass
class _Block:
    kind: str
    lines: list[str]


def _parse_document(text: str) -> tuple[str, list[_Unit]]:
    title = ""
    units: list[_Unit] = []
    current_section = ""
    current_subsection: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if buffer and any(line.strip() for line in buffer):
            units.append(_Unit(current_section, current_subsection, buffer.copy()))
        buffer.clear()

    for line in text.splitlines():
        match = HEADING_RE.match(line)
        if match:
            level = len(match.group(1))
            heading = match.group(2).strip()
            if level == 1:
                title = heading
                continue
            if level == 2:
                flush()
                current_section = heading
                current_subsection = None
                continue
            if level == 3:
                flush()
                current_subsection = heading
                continue
        buffer.append(line)

    flush()
    return title, units


def _split_into_blocks(lines: list[str]) -> list[_Block]:
    blocks: list[_Block] = []
    buf: list[str] = []
    mode: str | None = None

    def flush() -> None:
        nonlocal buf
        if buf and mode is not None:
            blocks.append(_Block(mode, buf.copy()))
        buf = []

    for line in lines:
        is_table_line = bool(TABLE_ROW_RE.match(line)) or (
            bool(TABLE_SEP_RE.match(line)) and "|" in line
        )
        next_mode = "table" if is_table_line else "text"
        if mode != next_mode:
            flush()
            mode = next_mode
        buf.append(line)

    flush()
    return blocks


def _clean_cell(cell: str) -> str:
    cleaned = humanize_math(cell.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" *:")
    return cleaned


def _table_columns(table_lines: list[str]) -> list[str]:
    rows = [line for line in table_lines if line.strip()]
    if not rows:
        return []
    cells = rows[0].strip().strip("|").split("|")
    return [cleaned for cell in cells if (cleaned := _clean_cell(cell))]


def _split_table_rows(table_lines: list[str]) -> list[dict]:
    """Turn a markdown table into mini-tables (header + separator + single data row)."""
    rows = [line for line in table_lines if line.strip()]
    if not rows:
        return []

    header = rows[0]
    columns = _table_columns(table_lines)
    if len(rows) > 1 and TABLE_SEP_RE.match(rows[1]):
        separator = rows[1]
        data_rows = rows[2:]
    else:
        ncols = header.strip().strip("|").count("|") + 1
        separator = "|" + "|".join([" :--- "] * ncols) + "|"
        data_rows = rows[1:]

    return [
        {
            "text": "\n".join([header, separator, row]),
            "row_index": idx,
            "columns": columns,
        }
        for idx, row in enumerate(data_rows, start=1)
    ]


def _split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text.strip("\n"))
    return [part for raw in parts if (part := raw.strip())]


def _pack_units(units: list[str], max_tokens: int, tokens_per_word: float) -> list[str]:
    packed: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for unit in units:
        tokens = estimate_tokens(unit, tokens_per_word)
        if current and current_tokens + tokens > max_tokens:
            packed.append("\n\n".join(current))
            current = [unit]
            current_tokens = tokens
        else:
            current.append(unit)
            current_tokens += tokens

    if current:
        packed.append("\n\n".join(current))
    return packed


def _try_split_list(paragraph: str, min_items: int) -> tuple[str, list[str]] | None:
    lines = paragraph.splitlines()
    first_idx = next((i for i, line in enumerate(lines) if LIST_ITEM_RE.match(line)), None)
    if first_idx is None:
        return None
    tail = lines[first_idx:]
    if len(tail) < min_items or not all(LIST_ITEM_RE.match(line) for line in tail):
        return None
    intro = "\n".join(lines[:first_idx]).strip()
    items = [line.strip() for line in tail]
    return intro, items


def _chunk_text_block(
    text: str,
    *,
    max_tokens: int,
    list_min_items: int,
    tokens_per_word: float,
) -> list[dict]:
    stripped = text.strip("\n")
    if not stripped.strip():
        return []

    paragraphs = _split_paragraphs(stripped) or [stripped]
    results: list[dict] = []
    pending: list[str] = []

    def flush_pending() -> None:
        if not pending:
            return
        for packed in _pack_units(pending, max_tokens, tokens_per_word):
            if estimate_tokens(packed, tokens_per_word) <= max_tokens:
                results.append({"text": packed, "is_list_item": False, "list_intro": None})
            else:
                sentences = re.split(r"(?<=[.!?])\s+", packed)
                for segment in _pack_units(sentences, max_tokens, tokens_per_word):
                    results.append({"text": segment, "is_list_item": False, "list_intro": None})
        pending.clear()

    for paragraph in paragraphs:
        parsed = _try_split_list(paragraph, list_min_items)
        if parsed is None:
            pending.append(paragraph)
            continue
        intro, items = parsed
        flush_pending()
        for item in items:
            item_text = f"{intro}\n{item}" if intro else item
            results.append({"text": item_text, "is_list_item": True, "list_intro": intro or None})

    flush_pending()
    return results


def chunk_markdown_text(
    text: str,
    *,
    document_name: str,
    stem: str,
    config: IngestionConfig | None = None,
) -> list[Chunk]:
    """Chunk a markdown document into fact-level Chunk objects."""
    cfg = config or IngestionConfig()
    title, units = _parse_document(text)
    chunks: list[Chunk] = []
    seq = 0

    def maybe_normalize(value: str) -> str:
        return humanize_math(value) if cfg.normalize_math else value

    for unit in units:
        section = maybe_normalize(unit.section)
        subsection = maybe_normalize(unit.subsection) if unit.subsection else None
        for block in _split_into_blocks(unit.lines):
            block_text = "\n".join(block.lines).strip("\n")
            if not block_text.strip():
                continue

            if block.kind == "table":
                for row in _split_table_rows(block.lines):
                    seq += 1
                    row_text = maybe_normalize(row["text"])
                    chunks.append(
                        Chunk(
                            chunk_id=f"{stem}__{seq:03d}",
                            document=document_name,
                            document_title=maybe_normalize(title),
                            section=section,
                            subsection=subsection,
                            type="table_row",
                            table_row_index=row["row_index"],
                            table_columns=row["columns"],
                            text=row_text,
                            token_estimate=estimate_tokens(row_text, cfg.tokens_per_word),
                            char_count=len(row_text),
                        )
                    )
            else:
                pieces = _chunk_text_block(
                    block_text,
                    max_tokens=cfg.max_tokens,
                    list_min_items=cfg.list_min_items,
                    tokens_per_word=cfg.tokens_per_word,
                )
                multi = len(pieces) > 1
                for idx, piece in enumerate(pieces, start=1):
                    seq += 1
                    piece_text = maybe_normalize(piece["text"])
                    list_intro = (
                        maybe_normalize(piece["list_intro"]) if piece["list_intro"] else None
                    )
                    chunks.append(
                        Chunk(
                            chunk_id=f"{stem}__{seq:03d}",
                            document=document_name,
                            document_title=maybe_normalize(title),
                            section=section,
                            subsection=subsection,
                            type="list_item" if piece["is_list_item"] else "text",
                            part=f"{idx}/{len(pieces)}" if multi else None,
                            list_intro=list_intro,
                            text=piece_text,
                            token_estimate=estimate_tokens(piece_text, cfg.tokens_per_word),
                            char_count=len(piece_text),
                        )
                    )

    return chunks


def chunk_markdown_file(path: Path, config: IngestionConfig | None = None) -> list[Chunk]:
    """Read and chunk a single markdown file."""
    return chunk_markdown_text(
        path.read_text(encoding="utf-8"),
        document_name=path.name,
        stem=path.stem,
        config=config,
    )
