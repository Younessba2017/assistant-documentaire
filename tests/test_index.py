import re

import numpy as np
import pytest

from rag import config
from rag.chunking import Chunk, chunk_pages
from rag.extraction import extract_pages
from rag.index import PassageIndex, SearchResult

VOCABULARY = ["chat", "chien", "voiture", "train", "pomme", "poire"]


class KeywordEmbedder:
    """Faux embedder : une dimension par mot du vocabulaire. Les scores sont
    ainsi calculables à la main."""

    dimension = len(VOCABULARY)

    def _vector(self, text: str) -> np.ndarray:
        found = re.findall(r"\w+", text.lower())
        vector = np.array([found.count(word) for word in VOCABULARY], dtype=np.float32)
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def embed_passages(self, texts):
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.stack([self._vector(text) for text in texts])

    def embed_query(self, question):
        return self._vector(question)


@pytest.fixture(autouse=True)
def semantic_search_only(monkeypatch):
    """Ces tests portent sur la recherche sémantique seule ; la recherche
    hybride et l'exclusion des références sont testées à part."""
    monkeypatch.setattr(config, "HYBRID_SEARCH", False)
    monkeypatch.setattr(config, "EXCLUDE_REFERENCES", False)


def make_chunks(*texts: str) -> list[Chunk]:
    return [
        Chunk(id=i, text=text, pages=(i + 1, i + 2), token_count=len(text.split()))
        for i, text in enumerate(texts)
    ]


def keyword_index(*texts: str) -> PassageIndex:
    return PassageIndex(make_chunks(*texts), embedder=KeywordEmbedder())


# --- Index et recherche (faux embedder) ------------------------------------


def test_index_holds_one_entry_per_chunk():
    index = keyword_index("chat", "chien", "voiture")

    assert len(index) == 3
    assert [chunk.text for chunk in index.chunks] == ["chat", "chien", "voiture"]


def test_closest_passage_comes_first():
    index = keyword_index("le chien dort", "le chat dort", "la voiture roule")

    results = index.search("où est le chat ?")

    assert results[0].chunk.text == "le chat dort"


def test_results_are_sorted_by_decreasing_score():
    index = keyword_index("chat chat chien", "chat", "chien", "chat chien chien chien")

    results = index.search("chat", top_k=4)

    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)
    assert [result.chunk.text for result in results] == [
        "chat",
        "chat chat chien",
        "chat chien chien chien",
        "chien",
    ]


def test_score_is_the_cosine_similarity():
    index = keyword_index("chat", "chat chien", "voiture")

    results = {result.chunk.text: result.score for result in index.search("chat")}

    assert results["chat"] == pytest.approx(1.0)
    assert results["chat chien"] == pytest.approx(1 / np.sqrt(2))
    assert results["voiture"] == pytest.approx(0.0)


def test_each_result_keeps_the_id_text_and_pages_of_its_chunk():
    chunks = [
        Chunk(id=10, text="le train part", pages=(4,), token_count=3),
        Chunk(id=11, text="la pomme tombe", pages=(7, 8), token_count=3),
    ]
    index = PassageIndex(chunks, embedder=KeywordEmbedder())

    results = index.search("pomme")

    assert results[0] == SearchResult(chunk=chunks[1], score=pytest.approx(1.0))
    assert results[0].chunk.id == 11
    assert results[0].chunk.pages == (7, 8)
    assert isinstance(results[0].score, float)


def test_configured_number_of_passages_is_returned_by_default():
    index = keyword_index(*["chat"] * 8)

    assert config.TOP_K == 3
    assert len(index.search("chat")) == 3


def test_number_of_passages_follows_the_configuration(monkeypatch):
    index = keyword_index(*["chat"] * 8)
    monkeypatch.setattr(config, "TOP_K", 3)

    assert len(index.search("chat")) == 3


def test_top_k_limits_the_number_of_results():
    index = keyword_index("chat", "chien", "voiture", "train")

    assert len(index.search("chat", top_k=2)) == 2


def test_small_document_returns_all_its_passages():
    index = keyword_index("chat", "chien")

    results = index.search("chat", top_k=5)

    assert [result.chunk.text for result in results] == ["chat", "chien"]


def test_empty_index_returns_no_results():
    index = PassageIndex([], embedder=KeywordEmbedder())

    assert len(index) == 0
    assert index.search("chat") == []


@pytest.mark.parametrize("question", ["", "   ", "\n"])
def test_empty_question_is_rejected(question):
    with pytest.raises(ValueError, match="question"):
        keyword_index("chat").search(question)


@pytest.mark.parametrize("top_k", [0, -1])
def test_non_positive_top_k_is_rejected(top_k):
    with pytest.raises(ValueError, match="top_k"):
        keyword_index("chat").search("chat", top_k=top_k)


# --- Recherche sémantique avec le modèle E5 réel ---------------------------

TOPICS = {
    "remboursement": "Le remboursement des frais de transport doit être demandé dans un "
    "délai de trente jours auprès du service comptable.",
    "photosynthèse": "La photosynthèse permet aux plantes de transformer la lumière du "
    "soleil en énergie chimique.",
    "serveur": "Le serveur doit être redémarré après chaque mise à jour du système "
    "d'exploitation.",
    "bibliothèque": "La bibliothèque universitaire est ouverte du lundi au samedi, de huit "
    "heures à vingt heures.",
    "bail": "Le contrat de location prend fin à l'échéance du bail, sauf reconduction tacite.",
    "examens": "Les examens de fin de semestre se déroulent en janvier et en juin.",
    "recette": "Pour réussir la pâte à crêpes, il faut la laisser reposer une heure avant "
    "la cuisson.",
}


@pytest.fixture(scope="module")
def topic_index(real_embedder):
    return PassageIndex(make_chunks(*TOPICS.values()), embedder=real_embedder)


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Comment les végétaux produisent-ils leur énergie ?", "photosynthèse"),
        ("Sous combien de temps puis-je récupérer l'argent de mes déplacements ?", "remboursement"),
        ("À quels horaires puis-je aller emprunter des livres ?", "bibliothèque"),
        ("Que faire une fois l'ordinateur mis à jour ?", "serveur"),
        ("Quand ont lieu les partiels ?", "examens"),
    ],
)
def test_e5_finds_the_passage_by_meaning_not_by_wording(topic_index, question, expected):
    results = topic_index.search(question)

    assert results[0].chunk.text == TOPICS[expected]


def test_e5_returns_five_passages_with_decreasing_cosine_scores(topic_index):
    results = topic_index.search("Quand le bail se termine-t-il ?", top_k=5)

    assert len(results) == 5
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= score <= 1.0 + 1e-5 for score in scores)
    assert len({result.chunk.id for result in results}) == 5


def test_e5_pdf_question_leads_to_the_right_page(real_embedder, make_pdf):
    path = make_pdf(
        [
            "Chapitre 1\n" + TOPICS["photosynthèse"],
            "Chapitre 2\n" + TOPICS["bail"],
            "Chapitre 3\n" + TOPICS["bibliothèque"],
        ]
    )
    index = PassageIndex(
        chunk_pages(extract_pages(path), chunk_size=40, overlap=5, snap_window=10),
        embedder=real_embedder,
    )

    best = index.search("À quelle heure ferme la bibliothèque ?")[0]

    assert "bibliothèque" in best.chunk.text
    assert 3 in best.chunk.pages
