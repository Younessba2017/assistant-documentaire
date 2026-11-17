import re

import numpy as np
import pytest

from rag import config
from rag.chunking import Chunk
from rag.index import PassageIndex
from rag.keywords import KeywordIndex, reciprocal_rank_fusion, tokenize
from rag.references import is_reference, reference_density

TEXT = (
    "Le cycle de l'eau correspond à l'ensemble des transferts d'eau entre les réservoirs "
    "sur Terre. Le moteur de ce cycle est l'énergie solaire, qui favorise l'évaporation."
)
BIBLIOGRAPHY = (
    "12. Alain Dassargues, « Transport de contaminants », dans Hydrogéologie appliquée, "
    "Dunod, coll. « Technique et ingénierie », 2020, 480 p. (EAN 9782100794348, lire en "
    "ligne (https://stm.cairn.info/hydrogeologie)) 13. (en) Sybille Hildebrandt, « The "
    "Earth has lost a quarter of its water (https://sciencenordic.com/earth) », consulté "
    "le 18 janvier 2016. 14. Kevin E. Trenberth, Journal of Climate, vol. 12, n 5, "
    "p. 1368 (DOI 10.1175/1520-0442 (https://dx.doi.org/10.1175)) ISBN 978-2-07"
)


def test_default_setting_is_d3():
    # Réglage retenu après l'évaluation du lot dev : passages de 200 tokens
    # (chevauchement 30), 3 passages transmis, références exclues, recherche hybride.
    assert (config.CHUNK_SIZE, config.CHUNK_OVERLAP, config.TOP_K) == (200, 30, 3)
    assert config.EXCLUDE_REFERENCES is True
    assert config.HYBRID_SEARCH is True
    assert config.RRF_K == 60


# --- Repérage des références ------------------------------------------------


def test_ordinary_text_has_no_reference_markers():
    assert reference_density(TEXT) == 0.0
    assert not is_reference(TEXT)


def test_bibliography_is_recognised():
    assert reference_density(BIBLIOGRAPHY) > 20
    assert is_reference(BIBLIOGRAPHY)


def test_text_quoting_a_title_or_a_year_is_not_a_reference():
    text = (
        "Alan Turing publie en 1950 son article « L'ordinateur et l'intelligence », dans "
        "lequel il développe le test de Turing. En 1997, Deep Blue bat Garry Kasparov."
    )
    assert not is_reference(text)


def test_threshold_follows_the_configuration(monkeypatch):
    text = TEXT + " Voir le site https://fr.wikipedia.org."
    assert not is_reference(text)

    monkeypatch.setattr(config, "REFERENCE_MARKERS_PER_100_WORDS", 1.0)

    assert is_reference(text)


def test_empty_text_has_zero_density():
    assert reference_density("") == 0.0


# --- Mots-clés et fusion des classements ------------------------------------


def test_tokens_are_lowercase_without_accents_or_stopwords():
    assert tokenize("Quelle est l'Évaporation de l'eau ?") == ["evaporation", "eau"]


def test_keyword_ranking_puts_the_best_match_first():
    index = KeywordIndex(["le chat dort", "le chien aboie", "le chat et le chien jouent"])

    assert index.ranking("chat") == [0, 2]
    assert index.ranking("chien aboie") == [1, 2]


def test_question_made_of_stopwords_or_unknown_words_gives_no_ranking():
    index = KeywordIndex(["le chat dort", "le chien aboie"])

    assert index.ranking("Qui est-ce ?") == []
    assert index.ranking("girafe") == []
    assert KeywordIndex([]).ranking("chat") == []


def test_reciprocal_rank_fusion_sums_the_inverse_ranks():
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=60))

    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[2] == pytest.approx(1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)


def test_fusion_favours_items_present_in_both_lists():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2]], k=60)

    assert [item for item, _ in fused] == [2, 1, 3]


def test_keyword_term_present_in_half_of_the_passages_still_counts():
    # BM25 donne un score nul à ce mot, mais les passages qui le contiennent
    # restent dans le classement.
    index = KeywordIndex(["le chat", "le chien"])

    assert index.ranking("chat") == [0]


def test_fusion_keeps_the_first_ranking_order_on_ties():
    fused = reciprocal_rank_fusion([[5, 6], [6, 5]], k=60)

    assert [item for item, _ in fused] == [5, 6]


# --- Index : exclusion et recherche hybride ---------------------------------

VOCABULARY = ["chat", "chien", "voiture", "train", "pomme", "poire"]


class KeywordEmbedder:
    """Faux embedder : une dimension par mot du vocabulaire."""

    def _vector(self, text):
        found = re.findall(r"\w+", text.lower())
        vector = np.array([found.count(word) for word in VOCABULARY], dtype=np.float32)
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def embed_passages(self, texts):
        if not texts:
            return np.zeros((0, len(VOCABULARY)), dtype=np.float32)
        return np.stack([self._vector(text) for text in texts])

    def embed_query(self, question):
        return self._vector(question)


def chunks(*texts):
    return [Chunk(id=10 + n, text=text, pages=(n + 1,), token_count=5) for n, text in enumerate(texts)]


def test_references_are_indexed_when_exclusion_is_off(monkeypatch):
    monkeypatch.setattr(config, "EXCLUDE_REFERENCES", False)
    index = PassageIndex(chunks(TEXT, BIBLIOGRAPHY), embedder=KeywordEmbedder())

    assert len(index) == 2
    assert index.excluded == 0


def test_references_are_not_indexed_when_exclusion_is_on(monkeypatch):
    monkeypatch.setattr(config, "EXCLUDE_REFERENCES", True)

    index = PassageIndex(chunks(TEXT, BIBLIOGRAPHY, "le chat dort"), embedder=KeywordEmbedder())

    assert [chunk.id for chunk in index.chunks] == [10, 12]
    assert index.excluded == 1
    assert all(r.chunk.id != 11 for r in index.search("chat", top_k=5))


def test_semantic_search_is_used_when_hybrid_search_is_off(monkeypatch):
    monkeypatch.setattr(config, "HYBRID_SEARCH", False)
    index = PassageIndex(chunks("le chat", "le chien", "la voiture"), embedder=KeywordEmbedder())

    results = index.search("chat", top_k=3)

    assert results[0].chunk.text == "le chat"
    assert results[0].score == pytest.approx(1.0)


def test_hybrid_search_finds_a_passage_missed_by_the_semantic_ranking(monkeypatch):
    # « VGG-16 » est inconnu du faux embedder : seule la recherche par
    # mots-clés peut retrouver ce passage.
    passages = chunks(
        "le chat dort", "le chien mange", "la voiture roule",
        "VGG-16 est un réseau entraîné sur 14 millions d'images",
    )
    index = PassageIndex(passages, embedder=KeywordEmbedder())
    question = "Sur combien d'images VGG-16 a-t-il été entraîné ?"
    monkeypatch.setattr(config, "HYBRID_SEARCH", False)

    assert all(r.score == 0 for r in index.search(question, top_k=4))

    monkeypatch.setattr(config, "HYBRID_SEARCH", True)
    results = index.search(question, top_k=3)

    assert "VGG-16" in results[0].chunk.text
    assert len(results) == 3


def test_hybrid_score_is_the_fusion_score(monkeypatch):
    monkeypatch.setattr(config, "HYBRID_SEARCH", True)
    index = PassageIndex(chunks("le chat", "le chien"), embedder=KeywordEmbedder())

    results = index.search("chat", top_k=2)

    assert results[0].chunk.text == "le chat"
    assert results[0].score == pytest.approx(2 / 61)
    assert results[1].score == pytest.approx(1 / 62)


def test_hybrid_search_follows_rrf_k(monkeypatch):
    monkeypatch.setattr(config, "HYBRID_SEARCH", True)
    monkeypatch.setattr(config, "RRF_K", 10)
    index = PassageIndex(chunks("le chat", "le chien"), embedder=KeywordEmbedder())

    assert index.search("chat", top_k=1)[0].score == pytest.approx(2 / 11)


def test_hybrid_search_without_keyword_match_keeps_the_semantic_order(monkeypatch):
    index = PassageIndex(chunks("le chien", "le chat", "la voiture"), embedder=KeywordEmbedder())
    question = "Qu'en est-il du félin ?"
    assert KeywordIndex([c.text for c in index.chunks]).ranking(question) == []
    monkeypatch.setattr(config, "HYBRID_SEARCH", False)
    semantic = [r.chunk.id for r in index.search(question, top_k=3)]

    monkeypatch.setattr(config, "HYBRID_SEARCH", True)
    hybrid = [r.chunk.id for r in index.search(question, top_k=3)]

    assert hybrid == semantic
