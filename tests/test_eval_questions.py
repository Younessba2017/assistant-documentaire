"""Cohérence du jeu d'évaluation : chaque extrait figure bien à la page
indiquée, les questions sans réponse portent sur des termes absents du
document, et les deux lots sont équilibrés."""

import json
import logging
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

from rag.extraction import extract_pages

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
QUESTIONS = DATA["questions"]
ANSWERABLE = [q for q in QUESTIONS if q["repondable"]]
UNANSWERABLE = [q for q in QUESTIONS if not q["repondable"]]
ANSWER_TYPES = {"definition", "chiffre", "condition", "explication"}


def squash(text: str) -> str:
    """Ramène tous les espaces (sauts de ligne, espaces insécables) à un seul."""
    return " ".join(text.split())


def fold(text: str) -> str:
    """Minuscules, sans accents, espaces ramenés à un seul."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return squash("".join(char for char in decomposed if not unicodedata.combining(char)))


@pytest.fixture(scope="module")
def pages_by_document():
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    return {
        code: {page.number: page.text for page in extract_pages(ROOT / path)}
        for code, path in DATA["documents"].items()
    }


# --- Structure --------------------------------------------------------------


def test_there_are_thirty_questions_twenty_with_an_answer():
    assert len(QUESTIONS) == 30
    assert len(ANSWERABLE) == 20
    assert len(UNANSWERABLE) == 10


def test_identifiers_and_questions_are_unique():
    assert len({q["id"] for q in QUESTIONS}) == 30
    assert len({q["question"] for q in QUESTIONS}) == 30


def test_four_documents_exist():
    assert len(DATA["documents"]) == 4
    for path in DATA["documents"].values():
        assert (ROOT / path).is_file(), path


@pytest.mark.parametrize("question", ANSWERABLE, ids=lambda q: q["id"])
def test_answerable_question_is_complete(question):
    assert question["document"] in DATA["documents"]
    assert question["lot"] in {"dev", "test"}
    assert question["type"] in ANSWER_TYPES
    assert question["question"].strip().endswith("?")
    assert question["reponse_attendue"].strip()
    assert isinstance(question["page"], int)
    assert len(question["extrait"].split()) >= 4


@pytest.mark.parametrize("question", UNANSWERABLE, ids=lambda q: q["id"])
def test_unanswerable_question_is_complete(question):
    assert question["document"] in DATA["documents"]
    assert question["lot"] in {"dev", "test"}
    assert question["type"] == "sans_reponse"
    assert question["question"].strip().endswith("?")
    assert question["termes_absents"]
    assert "reponse_attendue" not in question and "extrait" not in question


# --- Équilibre --------------------------------------------------------------


def test_five_answerable_questions_per_document():
    assert Counter(q["document"] for q in ANSWERABLE) == dict.fromkeys(DATA["documents"], 5)


def test_unanswerable_questions_are_spread_over_the_four_documents():
    counts = Counter(q["document"] for q in UNANSWERABLE)
    assert set(counts) == set(DATA["documents"])
    assert all(2 <= count <= 3 for count in counts.values())


def test_five_answerable_questions_of_each_type():
    assert Counter(q["type"] for q in ANSWERABLE) == dict.fromkeys(ANSWER_TYPES, 5)


def test_each_document_covers_every_type():
    for code in DATA["documents"]:
        assert {q["type"] for q in ANSWERABLE if q["document"] == code} == ANSWER_TYPES


def test_lots_have_fifteen_questions_each():
    assert Counter(q["lot"] for q in QUESTIONS) == {"dev": 15, "test": 15}


def test_lots_have_the_same_share_of_unanswerable_questions():
    assert Counter(q["lot"] for q in ANSWERABLE) == {"dev": 10, "test": 10}
    assert Counter(q["lot"] for q in UNANSWERABLE) == {"dev": 5, "test": 5}


def test_lots_are_balanced_by_document():
    for lot in ("dev", "test"):
        counts = Counter(q["document"] for q in QUESTIONS if q["lot"] == lot)
        assert set(counts) == set(DATA["documents"])
        assert all(3 <= count <= 4 for count in counts.values()), (lot, counts)


def test_lots_are_balanced_by_type():
    for lot in ("dev", "test"):
        counts = Counter(q["type"] for q in ANSWERABLE if q["lot"] == lot)
        assert set(counts) == ANSWER_TYPES
        assert all(2 <= count <= 3 for count in counts.values()), (lot, counts)


# --- Contrôle dans le texte des documents -----------------------------------


@pytest.mark.parametrize("question", ANSWERABLE, ids=lambda q: q["id"])
def test_excerpt_is_copied_exactly_from_the_stated_page(question, pages_by_document):
    pages = pages_by_document[question["document"]]

    assert question["page"] in pages
    assert squash(question["extrait"]) in squash(pages[question["page"]])


@pytest.mark.parametrize("question", UNANSWERABLE, ids=lambda q: q["id"])
def test_terms_of_unanswerable_question_are_absent_from_the_document(question, pages_by_document):
    text = fold("\n".join(pages_by_document[question["document"]].values()))

    for term in question["termes_absents"]:
        assert fold(term) not in text, term
