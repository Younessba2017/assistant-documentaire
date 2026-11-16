"""Représentation vectorielle des passages et des questions avec E5."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np

from rag import config


@lru_cache(maxsize=None)
def load_model(model_name: str = config.EMBEDDING_MODEL):
    """Charge le modèle d'embeddings (mis en cache : le chargement est lent)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class Embedder:
    """Convertit des textes en vecteurs normalisés.

    Les vecteurs étant de norme 1, leur produit scalaire est égal à leur
    similarité cosinus. E5 attend un préfixe différent pour les passages et
    pour les questions ; il est ajouté ici afin qu'il ne puisse pas être oublié.

    `model` doit exposer `encode(...)` et `get_embedding_dimension()`
    comme un modèle Sentence Transformers. Par défaut, le modèle configuré est
    chargé à la première utilisation.
    """

    def __init__(self, model=None):
        self._model = model

    @property
    def model(self):
        if self._model is None:
            self._model = load_model()
        return self._model

    @property
    def dimension(self) -> int:
        return int(self.model.get_embedding_dimension())

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        """Renvoie une matrice (nombre de textes, dimension) en float32."""
        return self._encode([config.PASSAGE_PREFIX + text for text in texts])

    def embed_query(self, question: str) -> np.ndarray:
        """Renvoie le vecteur (dimension,) de la question, en float32."""
        return self._encode([config.QUERY_PREFIX + question])[0]

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(vectors, dtype=np.float32)
