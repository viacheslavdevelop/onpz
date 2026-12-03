"""Shared text normalization and Russian lemmatized tokenization utilities."""

from __future__ import annotations

import re
from functools import lru_cache

import pymorphy3

INLINE_MATH_PATTERN = re.compile(r"\$([^$]+)\$")
TEXT_COMMAND_PATTERN = re.compile(r"\\(?:text|mathrm|mathbf|mathit)\{([^{}]*)\}")
SUBSCRIPT_PATTERN = re.compile(r"_\{([^{}]*)\}")
SUPERSCRIPT_PATTERN = re.compile(r"\^\{([^{}]*)\}")
SHORT_SUBSCRIPT_PATTERN = re.compile(r"_([A-Za-z0-9])")
SHORT_SUPERSCRIPT_PATTERN = re.compile(r"\^([0-9])")
SUPERSCRIPTS = {"2": "²", "3": "³"}

TOKEN_RE = re.compile(r"[a-zа-яё0-9]+")


def _humanize_expression(expression: str) -> str:
    """Convert a single inline LaTeX expression to readable plain text."""
    value = TEXT_COMMAND_PATTERN.sub(r"\1", expression)
    value = value.replace(r"\%", "%")
    value = value.replace(r"\,", " ").replace(r"\;", " ").replace(r"\ ", " ")
    value = value.replace(r"^\circ", "°")
    value = value.replace(r"\ge", "≥").replace(r"\le", "≤").replace(r"\to", "→")
    value = value.replace("{,}", ",").replace("--", "–")
    value = SUBSCRIPT_PATTERN.sub(r"\1", value)
    value = SUPERSCRIPT_PATTERN.sub(r"\1", value)
    value = SHORT_SUBSCRIPT_PATTERN.sub(r"\1", value)
    value = SHORT_SUPERSCRIPT_PATTERN.sub(
        lambda match: SUPERSCRIPTS.get(match.group(1), match.group(1)), value
    )
    value = value.replace("{", "").replace("}", "").replace("\\", "")
    return " ".join(value.split())


def humanize_math(text: str) -> str:
    """Replace inline LaTeX formulas ($...$) with readable plain text."""
    return INLINE_MATH_PATTERN.sub(lambda match: _humanize_expression(match.group(1)), text)


@lru_cache(maxsize=1)
def _get_morph() -> pymorphy3.MorphAnalyzer:
    """Lazily create a single MorphAnalyzer instance shared across the process."""
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=16384)
def lemmatize_word(word: str) -> str:
    """Return the Russian normal form for a lowercased word token."""
    return _get_morph().parse(word)[0].normal_form


def tokenize_lemmas(text: str) -> list[str]:
    """Extract alphanumeric tokens and lemmatize each word."""
    words = TOKEN_RE.findall(text.lower())
    return [lemmatize_word(word) for word in words]
