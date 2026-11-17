"""Recherche par mots-clés (BM25), complément de la recherche sémantique."""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from rank_bm25 import BM25Okapi

_WORD = re.compile(r"\w+")

# Mots outils du français, sans intérêt pour la recherche par mots-clés.
# Ils sont écrits sans accents, comme les mots après normalisation.
STOPWORDS = frozenset(
    """
    a ai aie ainsi alors au aucun aussi autre aux avec avoir c ca car ce ceci cela celle
    celles celui ces cet cette ceux chaque comme comment d dans de des donc dont du elle
    elles en entre est et etc ete etre eu fait faut il ils j je l la le les leur leurs lui
    m ma mais me meme mes moi mon n ne ni non nos notre nous on ont ou par parce pas peu
    peut plus pour pourquoi qu quand que quel quelle quelles quels qui quoi s sa sans se
    selon ses si son sont sous sur t ta te tes toi ton tous tout toute toutes tres tu un
    une vos votre vous y
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Mots en minuscules et sans accents, mots outils retirés."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(char for char in decomposed if not unicodedata.combining(char))
    return [word for word in _WORD.findall(folded) if word not in STOPWORDS and len(word) > 1]


class KeywordIndex:
    """Classement BM25 des passages pour une question."""

    def __init__(self, texts: Sequence[str]):
        corpus = [tokenize(text) for text in texts]
        self._vocabulary = [set(tokens) for tokens in corpus]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def ranking(self, question: str) -> list[int]:
        """Positions des passages contenant au moins un mot de la question,
        du plus pertinent au moins pertinent (à égalité, dans l'ordre du
        document). Le filtre porte sur la présence des mots et non sur le
        score, que BM25 peut annuler pour un mot présent dans la moitié des
        passages."""
        terms = tokenize(question)
        if self._bm25 is None or not terms:
            return []
        scores = self._bm25.get_scores(terms)
        hits = [
            position
            for position, words in enumerate(self._vocabulary)
            if not words.isdisjoint(terms)
        ]
        return sorted(hits, key=lambda position: -scores[position])


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int) -> list[tuple[int, float]]:
    """Fusionne des classements : chaque élément reçoit la somme des
    1 / (k + rang) sur les classements où il figure. Renvoie les couples
    (élément, score), du meilleur au moins bon ; à égalité, l'ordre du
    premier classement est conservé."""
    scores: dict[int, float] = {}
    first_seen: dict[int, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(item, len(first_seen))
    return sorted(scores.items(), key=lambda pair: (-pair[1], first_seen[pair[0]]))
