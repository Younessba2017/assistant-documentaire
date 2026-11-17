"""Vérification qu'un extrait cité figure bien dans un passage du document."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from rag import config

_WORD = re.compile(r"\w+")
_CLOSING_PUNCTUATION = ".!?…"


def find_excerpt(excerpt: str, passage: str) -> str | None:
    """Cherche `excerpt` dans `passage` et renvoie le texte correspondant tel
    qu'il figure dans le passage, ou None s'il ne s'y trouve pas.

    La comparaison ignore la casse, les accents, la ponctuation et les
    espaces, et tolère de petites différences (faute de frappe, mot omis).
    Les nombres, eux, doivent être identiques : une différence sur un chiffre
    change le sens. Un extrait trop court n'est pas vérifiable et est refusé.
    """
    needle = [word for word, _, _ in _words(excerpt)]
    if len(needle) < config.EXCERPT_MIN_WORDS:
        return None
    haystack = _words(passage)

    span = _exact_span(needle, haystack) or _approximate_span(needle, haystack)
    if span is None:
        return None
    first, last = span
    start, end = haystack[first][1], haystack[last][2]
    if end < len(passage) and passage[end] in _CLOSING_PUNCTUATION:
        end += 1
    return " ".join(passage[start:end].split())


def _words(text: str) -> list[tuple[str, int, int]]:
    """Mots du texte sous forme normalisée, avec leur position d'origine."""
    return [(_normalize(match.group()), match.start(), match.end()) for match in _WORD.finditer(text)]


def _normalize(word: str) -> str:
    """Minuscules et suppression des accents."""
    decomposed = unicodedata.normalize("NFKD", word.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _exact_span(needle: list[str], haystack: list[tuple[str, int, int]]) -> tuple[int, int] | None:
    """Indices du premier et du dernier mot si la suite de mots est présente
    telle quelle."""
    size = len(needle)
    words = [word for word, _, _ in haystack]
    for first in range(len(words) - size + 1):
        if words[first : first + size] == needle:
            return first, first + size - 1
    return None


def _approximate_span(
    needle: list[str], haystack: list[tuple[str, int, int]]
) -> tuple[int, int] | None:
    """Fenêtre de mots du passage la plus proche de l'extrait, si sa
    similarité atteint le seuil configuré et que les nombres concordent."""
    words = [word for word, _, _ in haystack]
    numbers = {word for word in needle if any(char.isdigit() for char in word)}
    matcher = SequenceMatcher(autojunk=False)
    matcher.set_seq2(" ".join(needle))

    slack = max(1, len(needle) // 10)
    best: tuple[int, int] | None = None
    best_ratio = config.EXCERPT_MATCH_THRESHOLD
    for size in range(max(1, len(needle) - slack), len(needle) + slack + 1):
        for first in range(len(words) - size + 1):
            window = words[first : first + size]
            if not numbers <= set(window):
                continue
            matcher.set_seq1(" ".join(window))
            if matcher.real_quick_ratio() < best_ratio or matcher.quick_ratio() < best_ratio:
                continue
            ratio = matcher.ratio()
            if ratio > best_ratio or (best is None and ratio >= best_ratio):
                best, best_ratio = (first, first + size - 1), ratio
    return best
