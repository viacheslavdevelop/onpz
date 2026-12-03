"""Grouping and sibling expansion for multi-step list_item procedures."""

from __future__ import annotations

from onpz_rag.domain.models import Chunk, SearchHit


def list_group_key(chunk: Chunk) -> tuple[str, str, str | None, str] | None:
    """Return grouping key for list_item chunks belonging to the same procedure."""
    if chunk.type != "list_item" or not chunk.list_intro:
        return None
    return (chunk.document, chunk.section, chunk.subsection, chunk.list_intro)


def _part_index(chunk: Chunk) -> int:
    if not chunk.part:
        return 0
    return int(chunk.part.split("/")[0])


def build_list_groups(chunks: list[Chunk]) -> dict[tuple, list[Chunk]]:
    """Index ordered list_item chunks by their procedure intro key."""
    groups: dict[tuple, list[Chunk]] = {}
    for chunk in chunks:
        key = list_group_key(chunk)
        if key is not None:
            groups.setdefault(key, []).append(chunk)
    for group in groups.values():
        group.sort(key=_part_index)
    return groups


def group_siblings_by_source(
    hits: list[SearchHit],
    chunk_lookup: dict[str, Chunk],
    list_groups: dict[tuple, list[Chunk]],
) -> dict[str, list[Chunk]]:
    """Attach remaining procedure steps to the first retrieved chunk of each group."""
    sources_by_group: dict[tuple, list[str]] = {}
    for hit in hits:
        chunk = chunk_lookup.get(hit.chunk_id)
        if chunk is None:
            continue
        key = list_group_key(chunk)
        if key is not None:
            sources_by_group.setdefault(key, []).append(hit.chunk_id)

    expanded_by_source: dict[str, list[Chunk]] = {}
    for key, source_ids in sources_by_group.items():
        primary_source = source_ids[0]
        source_id_set = set(source_ids)
        siblings = list_groups.get(key, [])
        expanded_by_source[primary_source] = [
            sibling for sibling in siblings if sibling.chunk_id not in source_id_set
        ]
    return expanded_by_source
