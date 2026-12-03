"""Config-driven domain abbreviation and synonym query expansion."""

from __future__ import annotations

from pathlib import Path

import yaml

from onpz_rag.text import tokenize_lemmas


def _contains_phrase(text_lemmas: list[str], phrase: str) -> bool:
    phrase_lemmas = tokenize_lemmas(phrase)
    if not phrase_lemmas:
        return False
    window = len(phrase_lemmas)
    return any(
        text_lemmas[idx : idx + window] == phrase_lemmas
        for idx in range(len(text_lemmas) - window + 1)
    )


class QueryExpander:
    """Expands queries using lemmatized matching against a glossary mapping."""

    def __init__(self, glossary: dict[str, str] | None = None) -> None:
        self._glossary = dict(glossary or {})

    @classmethod
    def from_yaml(cls, path: Path) -> QueryExpander:
        if not path.is_file():
            return cls({})
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        abbreviations = data.get("abbreviations") or {}
        return cls({str(k): str(v) for k, v in abbreviations.items()})

    def expand(self, query: str) -> str:
        """Append expansions for matched abbreviations/terms not already in the query."""
        if not self._glossary:
            return query

        query_lemmas = tokenize_lemmas(query)
        additions: list[str] = []
        seen: set[str] = set()

        for term, expansion in self._glossary.items():
            if not _contains_phrase(query_lemmas, term):
                continue
            normalized = expansion.lower()
            if normalized in seen or _contains_phrase(query_lemmas, expansion):
                continue
            seen.add(normalized)
            additions.append(expansion)

        if not additions:
            return query
        return f"{query} {' '.join(additions)}"
