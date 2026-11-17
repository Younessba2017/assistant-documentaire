"""Index des passages et recherche (sémantique ou hybride)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import faiss

from rag import config
from rag.chunking import Chunk
from rag.embedding import Embedder
from rag.keywords import KeywordIndex, reciprocal_rank_fusion
from rag.references import is_reference


@dataclass(frozen=True)
class SearchResult:
    """Passage retrouvé et son score. En recherche sémantique, c'est la
    similarité cosinus avec la question (entre -1 et 1) ; en recherche
    hybride, c'est le score de fusion des classements. Le score aide à classer
    et filtrer ; ce n'est pas une probabilité que le passage réponde à la
    question."""

    chunk: Chunk
    score: float


class PassageIndex:
    """Index en mémoire des passages d'un document.

    La position d'un vecteur dans l'index FAISS est celle de son passage dans
    la liste : chaque résultat garde ainsi son identifiant, son texte et ses
    pages. Si la configuration le demande, les passages de bibliographie ne
    sont pas indexés.
    """

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder | None = None):
        self._embedder = embedder if embedder is not None else Embedder()
        self._chunks = list(chunks)
        if config.EXCLUDE_REFERENCES:
            self._chunks = [chunk for chunk in self._chunks if not is_reference(chunk.text)]
        self.excluded = len(chunks) - len(self._chunks)
        vectors = self._embedder.embed_passages([chunk.text for chunk in self._chunks])
        # Produit scalaire sur des vecteurs normalisés = similarité cosinus.
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)
        self._keywords: KeywordIndex | None = None

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def search(self, question: str, top_k: int | None = None) -> list[SearchResult]:
        """Renvoie au plus `top_k` passages, du plus proche au moins proche.
        Par défaut, `top_k` prend la valeur de la configuration, et la
        recherche est hybride si la configuration le demande."""
        if top_k is None:
            top_k = config.TOP_K
        if not question.strip():
            raise ValueError("La question est vide.")
        if top_k <= 0:
            raise ValueError("top_k doit être strictement positif.")
        if not self._chunks:
            return []
        if config.HYBRID_SEARCH:
            return self._hybrid_search(question, top_k)
        return [
            SearchResult(chunk=self._chunks[position], score=score)
            for position, score in self._semantic_ranking(question, top_k)
        ]

    def _semantic_ranking(self, question: str, depth: int) -> list[tuple[int, float]]:
        query = self._embedder.embed_query(question).reshape(1, -1)
        scores, positions = self._index.search(query, min(depth, len(self._chunks)))
        return [
            (int(position), float(score))
            for score, position in zip(scores[0], positions[0])
            if position >= 0
        ]

    def _hybrid_search(self, question: str, top_k: int) -> list[SearchResult]:
        """Fusionne le classement sémantique complet et le classement BM25
        par Reciprocal Rank Fusion."""
        if self._keywords is None:
            self._keywords = KeywordIndex([chunk.text for chunk in self._chunks])
        semantic = [position for position, _ in self._semantic_ranking(question, len(self._chunks))]
        fused = reciprocal_rank_fusion(
            [semantic, self._keywords.ranking(question)], k=config.RRF_K
        )
        return [
            SearchResult(chunk=self._chunks[position], score=score)
            for position, score in fused[:top_k]
        ]
