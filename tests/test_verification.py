import pytest

from rag import config
from rag.verification import find_excerpt

PASSAGE = (
    "Évaluation prévue\n"
    "Un jeu d’au moins 30 questions sera préparé sur 3 à 5 PDF textuels : 20 questions "
    "avec réponse et passages \nattendus, puis 10 questions sans réponse dans le document. "
    "Une partie servira à ajuster les paramètres.\n"
    "Le remboursement doit être demandé sous trente jours auprès du service comptable."
)
SENTENCE = "Un jeu d’au moins 30 questions sera préparé sur 3 à 5 PDF textuels"


# --- Extrait présent --------------------------------------------------------


def test_exact_sentence_is_found():
    assert find_excerpt(SENTENCE, PASSAGE) == SENTENCE


def test_result_is_the_wording_of_the_document_not_of_the_model():
    found = find_excerpt("UN JEU D'AU MOINS 30 QUESTIONS SERA PREPARE", PASSAGE)

    assert found == "Un jeu d’au moins 30 questions sera préparé"


def test_line_breaks_of_the_document_are_flattened_in_the_result():
    found = find_excerpt("20 questions avec réponse et passages attendus", PASSAGE)

    assert found == "20 questions avec réponse et passages attendus"


def test_closing_punctuation_of_the_document_is_kept():
    found = find_excerpt("une partie servira à ajuster les paramètres", PASSAGE)

    assert found == "Une partie servira à ajuster les paramètres."


@pytest.mark.parametrize(
    "excerpt",
    [
        "un jeu d'au moins 30 questions sera préparé",  # casse et apostrophe droite
        "Un  jeu d’au   moins 30\nquestions sera\tpréparé",  # espaces
        "Un jeu, d’au moins 30 questions ; sera préparé !",  # ponctuation
        "Un jeu d'au moins 30 questions sera prepare",  # accents oubliés
        "« Un jeu d’au moins 30 questions sera préparé »",  # guillemets ajoutés
    ],
)
def test_case_spacing_punctuation_and_accents_are_ignored(excerpt):
    assert find_excerpt(excerpt, PASSAGE) == "Un jeu d’au moins 30 questions sera préparé"


@pytest.mark.parametrize(
    "excerpt",
    [
        "Un jeu d'au moins 30 questions sera préparer sur 3 à 5 PDF textuels",  # faute
        "Un jeu d'au moins 30 questions sera préparé sur 3 à 5 PDF textuel",  # pluriel
        "Un jeu au moins 30 questions sera préparé sur 3 à 5 PDF textuels",  # mot omis
        "Un jeu d'au moins 30 questions sera bien préparé sur 3 à 5 PDF textuels",  # mot ajouté
    ],
)
def test_small_differences_are_tolerated(excerpt):
    found = find_excerpt(excerpt, PASSAGE)

    assert found is not None
    assert found.startswith("Un jeu d’au moins 30 questions")
    assert found.endswith("PDF textuels")


def test_whole_passage_can_be_the_excerpt():
    assert find_excerpt(PASSAGE, PASSAGE) == " ".join(PASSAGE.split())


# --- Extrait absent ---------------------------------------------------------


def test_invented_sentence_is_not_found():
    assert find_excerpt("Le budget du projet est fixé à dix mille euros.", PASSAGE) is None


def test_sentence_made_of_words_scattered_in_the_passage_is_not_found():
    scattered = "Un jeu sera préparé dans le document auprès du service"

    assert find_excerpt(scattered, PASSAGE) is None


@pytest.mark.parametrize(
    "excerpt",
    [
        "Un jeu d'au moins 50 questions sera préparé sur 3 à 5 PDF textuels",
        "Un jeu d'au moins 30 questions sera préparé sur 3 à 8 PDF textuels",
        "puis 100 questions sans réponse dans le document",
    ],
)
def test_changed_number_is_never_a_small_difference(excerpt):
    assert find_excerpt(excerpt, PASSAGE) is None


def test_rewritten_sentence_is_not_found():
    rewritten = "Le service comptable reçoit les demandes de remboursement pendant un mois."

    assert find_excerpt(rewritten, PASSAGE) is None


@pytest.mark.parametrize("excerpt", ["", "   ", "30", "au moins 30", "sera préparé sur"])
def test_excerpt_too_short_to_be_checked_is_refused(excerpt):
    assert config.EXCERPT_MIN_WORDS == 4
    assert find_excerpt(excerpt, PASSAGE) is None


def test_excerpt_longer_than_the_passage_is_not_found():
    assert find_excerpt(PASSAGE + " Et une phrase de plus qui n'y figure pas.", PASSAGE) is None


def test_nothing_is_found_in_an_empty_passage():
    assert find_excerpt(SENTENCE, "") is None


# --- Paramètres -------------------------------------------------------------


def test_minimum_length_follows_the_configuration(monkeypatch):
    monkeypatch.setattr(config, "EXCERPT_MIN_WORDS", 2)

    assert find_excerpt("au moins 30", PASSAGE) == "au moins 30"


def test_tolerance_follows_the_configuration(monkeypatch):
    approximate = "Un jeu au moins 30 questions sera préparé sur 3 à 5 PDF textuels"
    assert find_excerpt(approximate, PASSAGE) is not None

    monkeypatch.setattr(config, "EXCERPT_MATCH_THRESHOLD", 1.0)

    assert find_excerpt(approximate, PASSAGE) is None
    assert find_excerpt(SENTENCE, PASSAGE) == SENTENCE
