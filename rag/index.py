"""Index vectoriel des passages et recherche par similarité."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import faiss

from rag import config
from rag.chunking import Chunk
from rag.embedding import Embedder


@dataclass(frozen=True)
class SearchResult:
    """Passage retrouvé et sa similarité cosinus avec la question (entre -1
    et 1). Le score aide à classer et filtrer ; ce n'est pas une probabilité
    que le passage réponde à la question."""

    chunk: Chunk
    score: float


class PassageIndex:
    """Index en mémoire des passages d'un document.

    La position d'un vecteur dans l'index FAISS est celle de son passage dans
    la liste : chaque résultat garde ainsi son identifiant, son texte et ses
    pages.
    """

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder | None = None):
        self._embedder = embedder if embedder is not None else Embedder()
        self._chunks = list(chunks)
        vectors = self._embedder.embed_passages([chunk.text for chunk in self._chunks])
        # Produit scalaire sur des vecteurs normalisés = similarité cosinus.
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def search(self, question: str, top_k: int | None = None) -> list[SearchResult]:
        """Renvoie au plus `top_k` passages, du plus proche au moins proche.
        Par défaut, `top_k` prend la valeur de la configuration."""
        if top_k is None:
            top_k = config.TOP_K
        if not question.strip():
            raise ValueError("La question est vide.")
        if top_k <= 0:
            raise ValueError("top_k doit être strictement positif.")
        if not self._chunks:
            return []

        query = self._embedder.embed_query(question).reshape(1, -1)
        scores, positions = self._index.search(query, min(top_k, len(self._chunks)))
        return [
            SearchResult(chunk=self._chunks[position], score=float(score))
            for score, position in zip(scores[0], positions[0])
            if position >= 0
        ]
