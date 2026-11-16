"""Découpage du texte extrait en passages de taille bornée en tokens."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

from tokenizers import Tokenizer

from rag import config
from rag.extraction import Page

# Séparateur inséré entre deux pages : un changement de page est traité
# comme une fin de paragraphe.
PAGE_SEPARATOR = "\n\n"

_SENTENCE_END = ".!?…"

Offsets = Sequence[tuple[int, int]]


@dataclass(frozen=True)
class Chunk:
    """Passage du document, avec les pages dont son texte provient."""

    id: int
    text: str
    pages: tuple[int, ...]
    token_count: int


@lru_cache(maxsize=None)
def load_tokenizer(model_name: str = config.EMBEDDING_MODEL) -> Tokenizer:
    """Charge le tokenizer du modèle d'embeddings (mis en cache)."""
    tokenizer = Tokenizer.from_pretrained(model_name)
    # Le document entier est tokenisé en une fois : ni troncature ni padding.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def chunk_pages(
    pages: Sequence[Page],
    tokenizer=None,
    chunk_size: int | None = None,
    overlap: int | None = None,
    snap_window: int | None = None,
) -> list[Chunk]:
    """Découpe les pages en passages d'au plus `chunk_size` tokens.

    Deux passages consécutifs partagent environ `overlap` tokens. La fin de
    chaque passage peut reculer d'au plus `snap_window` tokens pour coïncider
    avec une fin de paragraphe, de phrase ou de ligne ; `snap_window=0`
    désactive cet ajustement et produit des fenêtres strictement régulières.

    `tokenizer` doit exposer `encode(text, add_special_tokens=False)` et
    renvoyer un objet doté d'un attribut `offsets` (positions de chaque token
    dans le texte). Par défaut, le tokenizer du modèle d'embeddings est utilisé.

    Les paramètres non fournis prennent les valeurs de la configuration.
    """
    if chunk_size is None:
        chunk_size = config.CHUNK_SIZE
    if overlap is None:
        overlap = config.CHUNK_OVERLAP
    if snap_window is None:
        snap_window = config.CHUNK_SNAP_WINDOW

    if chunk_size <= 0:
        raise ValueError("chunk_size doit être strictement positif.")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap doit être compris entre 0 et chunk_size - 1.")
    if snap_window < 0:
        raise ValueError("snap_window ne peut pas être négatif.")
    # Un passage doit toujours dépasser le chevauchement, sinon le découpage
    # n'avancerait plus.
    snap_window = min(snap_window, chunk_size - overlap - 1)

    if tokenizer is None:
        tokenizer = load_tokenizer()

    text, page_spans = _join_pages(pages)
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    token_total = len(offsets)

    chunks: list[Chunk] = []
    start = 0
    while start < token_total:
        end = min(start + chunk_size, token_total)
        if end < token_total:
            end = _snap_end(text, offsets, end, lowest=max(end - snap_window, start + 1))

        char_start, char_end = _trim(text, offsets[start][0], offsets[end - 1][1])
        if char_start < char_end:
            chunks.append(
                Chunk(
                    id=len(chunks),
                    text=text[char_start:char_end],
                    pages=_pages_between(page_spans, char_start, char_end),
                    token_count=end - start,
                )
            )

        if end == token_total:
            break
        next_start = end - overlap
        start = _snap_start(
            text, offsets, next_start, lowest=max(next_start - snap_window, start + 1)
        )
    return chunks


def _join_pages(pages: Sequence[Page]) -> tuple[str, list[tuple[int, int, int]]]:
    """Assemble le texte des pages et note la plage de caractères de chacune
    sous la forme (numéro de page, début, fin)."""
    texts = [page.text.strip() for page in pages]
    spans = []
    position = 0
    for page, page_text in zip(pages, texts):
        spans.append((page.number, position, position + len(page_text)))
        position += len(page_text) + len(PAGE_SEPARATOR)
    return PAGE_SEPARATOR.join(texts), spans


def _pages_between(
    page_spans: Sequence[tuple[int, int, int]], char_start: int, char_end: int
) -> tuple[int, ...]:
    return tuple(
        number
        for number, page_start, page_end in page_spans
        if max(page_start, char_start) < min(page_end, char_end)
    )


def _trim(text: str, char_start: int, char_end: int) -> tuple[int, int]:
    """Resserre la plage pour exclure les espaces en début et en fin."""
    while char_start < char_end and text[char_start].isspace():
        char_start += 1
    while char_end > char_start and text[char_end - 1].isspace():
        char_end -= 1
    return char_start, char_end


def _gap_before(text: str, offsets: Offsets, index: int) -> str:
    """Espaces séparant le token `index` du token précédent. Une chaîne vide
    signifie que les deux tokens appartiennent au même mot."""
    gap_start = offsets[index - 1][1]
    gap_end = gap_start
    while gap_end < len(text) and text[gap_end].isspace():
        gap_end += 1
    return text[gap_start:gap_end]


def _boundary_rank(text: str, offsets: Offsets, index: int) -> int:
    """Qualité d'une coupe placée juste avant le token `index` :
    3 = fin de paragraphe, 2 = fin de phrase, 1 = fin de ligne,
    0 = entre deux mots, -1 = au milieu d'un mot."""
    gap = _gap_before(text, offsets, index)
    if not gap:
        return -1
    if gap.count("\n") >= 2:
        return 3
    if text[offsets[index - 1][1] - 1] in _SENTENCE_END:
        return 2
    if "\n" in gap:
        return 1
    return 0


def _snap_end(text: str, offsets: Offsets, end: int, lowest: int) -> int:
    """Choisit, entre `lowest` et `end`, la meilleure position de coupe ;
    à qualité égale, la plus tardive est retenue."""
    best, best_rank = end, -1
    for candidate in range(end, lowest - 1, -1):
        rank = _boundary_rank(text, offsets, candidate)
        if rank > best_rank:
            best, best_rank = candidate, rank
    return best


def _snap_start(text: str, offsets: Offsets, start: int, lowest: int) -> int:
    """Recule le début jusqu'au commencement d'un mot, sans descendre sous
    `lowest`. Le chevauchement réel peut ainsi dépasser légèrement la cible."""
    for candidate in range(start, lowest - 1, -1):
        if _gap_before(text, offsets, candidate):
            return candidate
    return start
