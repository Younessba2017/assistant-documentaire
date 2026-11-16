import numpy as np
import pytest

from rag.embedding import Embedder


class RecordingModel:
    """Faux modèle : mémorise ce qu'on lui demande d'encoder."""

    dimension = 4

    def __init__(self):
        self.calls = []

    def get_embedding_dimension(self):
        return self.dimension

    def encode(self, texts, **options):
        self.calls.append((list(texts), options))
        return np.ones((len(texts), self.dimension), dtype=np.float64)


# --- Préparation des entrées (faux modèle) ---------------------------------


def test_passages_are_sent_with_the_passage_prefix():
    model = RecordingModel()

    Embedder(model).embed_passages(["premier extrait", "second extrait"])

    texts, _ = model.calls[0]
    assert texts == ["passage: premier extrait", "passage: second extrait"]


def test_question_is_sent_with_the_query_prefix():
    model = RecordingModel()

    Embedder(model).embed_query("Quelle est la limite ?")

    texts, _ = model.calls[0]
    assert texts == ["query: Quelle est la limite ?"]


def test_normalisation_is_requested_from_the_model():
    model = RecordingModel()
    embedder = Embedder(model)

    embedder.embed_passages(["extrait"])
    embedder.embed_query("question")

    assert all(options["normalize_embeddings"] is True for _, options in model.calls)


def test_passages_give_a_float32_matrix_with_one_row_per_text():
    vectors = Embedder(RecordingModel()).embed_passages(["a", "b", "c"])

    assert vectors.shape == (3, 4)
    assert vectors.dtype == np.float32


def test_question_gives_a_single_float32_vector():
    vector = Embedder(RecordingModel()).embed_query("question")

    assert vector.shape == (4,)
    assert vector.dtype == np.float32


def test_no_passages_give_an_empty_matrix_without_calling_the_model():
    model = RecordingModel()

    vectors = Embedder(model).embed_passages([])

    assert vectors.shape == (0, 4)
    assert vectors.dtype == np.float32
    assert model.calls == []


# --- Modèle E5 réel ---------------------------------------------------------


def test_e5_vectors_have_384_dimensions(real_embedder):
    assert real_embedder.dimension == 384
    assert real_embedder.embed_passages(["Un extrait."]).shape == (1, 384)
    assert real_embedder.embed_query("Une question ?").shape == (384,)


def test_e5_vectors_are_normalised(real_embedder):
    passages = real_embedder.embed_passages(
        ["Un extrait court.", "Un autre extrait, nettement plus long que le premier. " * 20]
    )
    query = real_embedder.embed_query("Une question ?")

    assert np.linalg.norm(passages, axis=1) == pytest.approx([1.0, 1.0], abs=1e-5)
    assert np.linalg.norm(query) == pytest.approx(1.0, abs=1e-5)


def test_e5_same_text_differs_as_question_and_as_passage(real_embedder):
    text = "Le découpage conserve un chevauchement."

    as_passage = real_embedder.embed_passages([text])[0]
    as_query = real_embedder.embed_query(text)

    assert not np.allclose(as_passage, as_query, atol=1e-3)


def test_e5_related_texts_score_higher_than_unrelated_ones(real_embedder):
    passages = real_embedder.embed_passages(
        [
            "La photosynthèse permet aux plantes de produire leur énergie à partir de la lumière.",
            "Le contrat de location prend fin à l'échéance du bail.",
        ]
    )
    query = real_embedder.embed_query("Comment les végétaux fabriquent-ils leur énergie ?")

    related, unrelated = passages @ query
    assert related > unrelated
