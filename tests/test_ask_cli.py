import json
import re

import pytest

import ask
from rag import config
from rag.chunking import Chunk
from rag.generation import Answer

CHUNK = Chunk(id=6, text="Un jeu d'au moins 30 questions sera préparé.", pages=(4,), token_count=10)


# --- Mise en forme ----------------------------------------------------------


def test_seconds_use_a_decimal_comma():
    assert ask.format_seconds(6.24) == "6,2 s"
    assert ask.format_seconds(12) == "12,0 s"


def make_answer(text="Au moins 30 questions.", excerpt="Un jeu d'au moins 30 questions"):
    return Answer(text=text, excerpt=excerpt, sources=(CHUNK,), sufficient=True, attempts=1)


def test_answer_is_followed_by_its_verified_excerpt_then_its_cited_passages():
    assert ask.format_answer(make_answer()) == (
        "Réponse :\n"
        "Au moins 30 questions.\n"
        "\n"
        "Extrait vérifié dans le document :\n"
        "« Un jeu d'au moins 30 questions »\n"
        "\n"
        "Passages cités :\n"
        "\n"
        "[passage 6 | page 4]\n"
        "Un jeu d'au moins 30 questions sera préparé."
    )


def test_cited_passage_can_be_truncated_for_display():
    text = ask.format_answer(make_answer(), max_chars=9)

    assert text.endswith("Un jeu d' […]")
    assert "« Un jeu d'au moins 30 questions »" in text


def test_abstention_shows_neither_excerpt_nor_passage_section():
    answer = Answer(
        text=config.INSUFFICIENT_MESSAGE, excerpt="", sources=(), sufficient=False, attempts=1
    )

    assert ask.format_answer(answer) == f"Réponse :\n{config.INSUFFICIENT_MESSAGE}"


# --- Erreurs signalées avant tout calcul ------------------------------------


def test_missing_file_is_reported(tmp_path, capsys):
    code = ask.main([str(tmp_path / "absent.pdf"), "question"])

    assert code == 1
    assert "introuvable" in capsys.readouterr().err


def test_unreadable_file_is_reported(tmp_path, capsys):
    path = tmp_path / "faux.pdf"
    path.write_bytes(b"pas un PDF")

    code = ask.main([str(path), "question"])

    assert code == 1
    assert "illisible" in capsys.readouterr().err


def test_empty_question_is_reported(make_pdf, capsys):
    code = ask.main([str(make_pdf(["contenu"])), "  "])

    assert code == 1
    assert "question est vide" in capsys.readouterr().err


# --- Exécution complète : modèle E5 réel, Ollama simulé ---------------------

PAGES = [
    "Chapitre 1\nLa photosynthèse transforme la lumière du soleil en énergie chimique.",
    "Chapitre 2\nLe contrat de location prend fin à l'échéance du bail.",
    "Chapitre 3\nLa bibliothèque est ouverte du lundi au samedi, de huit heures à vingt heures.",
]


def cite_first_passage(payload: dict) -> str:
    """Faux modèle : cite le premier passage reçu, comme le ferait le vrai."""
    first_label = payload["format"]["properties"]["sources"]["items"]["enum"][0]
    return json.dumps(
        {
            "extrait": "la bibliothèque est ouverte du lundi au samedi, de huit heures à vingt heures",
            "sources": [first_label],
            "reponse": "Elle ferme à vingt heures.",
        }
    )


@pytest.fixture
def pdf_and_ollama(real_embedder, make_pdf, fake_ollama, monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_URL", fake_ollama.url)
    return make_pdf(PAGES, name="guide.pdf"), fake_ollama


def test_command_prints_answer_cited_passage_pages_and_time(pdf_and_ollama, capsys):
    path, fake_ollama = pdf_and_ollama
    fake_ollama.replies = [cite_first_passage]

    code = ask.main([str(path), "À quelle heure ferme la bibliothèque ?"])

    output = capsys.readouterr().out
    assert code == 0
    assert "Document : guide.pdf (3 pages," in output
    assert "Question : À quelle heure ferme la bibliothèque ?" in output
    assert "Réponse :\nElle ferme à vingt heures." in output
    assert (
        "Extrait vérifié dans le document :\n"
        "« La bibliothèque est ouverte du lundi au samedi, de huit heures à vingt heures. »"
    ) in output
    assert re.search(r"^\[passage \d+ \| pages? [\d, ]+\]$", output, flags=re.MULTILINE)
    assert re.search(r"^Temps de réponse : \d+,\d s", output, flags=re.MULTILINE)
    assert re.search(r"^Préparation du document : \d+,\d s$", output, flags=re.MULTILINE)


def test_command_sends_the_retrieved_passages_and_the_question(pdf_and_ollama, capsys):
    path, fake_ollama = pdf_and_ollama
    fake_ollama.replies = [cite_first_passage]

    ask.main([str(path), "À quelle heure ferme la bibliothèque ?"])

    user = fake_ollama.requests[0]["messages"][1]["content"]
    assert "bibliothèque est ouverte" in user
    assert user.rstrip().endswith("Question : À quelle heure ferme la bibliothèque ?")


def test_command_prints_the_insufficiency_message(pdf_and_ollama, capsys):
    path, fake_ollama = pdf_and_ollama
    fake_ollama.replies = [json.dumps({"extrait": "", "sources": [], "reponse": ""})]

    code = ask.main([str(path), "Quel est le prix du billet de train ?"])

    output = capsys.readouterr().out
    assert code == 0
    assert f"Réponse :\n{config.INSUFFICIENT_MESSAGE}" in output
    assert "Passages cités" not in output
    assert "Extrait vérifié" not in output
    assert "Temps de réponse" in output


def test_command_refuses_an_answer_whose_excerpt_is_not_in_the_document(pdf_and_ollama, capsys):
    path, fake_ollama = pdf_and_ollama
    fake_ollama.replies = [
        json.dumps(
            {
                "extrait": "La bibliothèque reste ouverte toute la nuit pendant les examens.",
                "sources": ["S1"],
                "reponse": "Inventé.",
            }
        )
    ]

    code = ask.main([str(path), "À quelle heure ferme la bibliothèque ?"])

    output = capsys.readouterr().out
    assert code == 0
    assert len(fake_ollama.requests) == 1
    assert "Inventé." not in output
    assert "toute la nuit" not in output
    assert config.INSUFFICIENT_MESSAGE in output


def test_ollama_failure_is_reported_as_a_technical_error(pdf_and_ollama, capsys):
    path, fake_ollama = pdf_and_ollama
    fake_ollama.replies = [(500, {"error": "panne interne"})]

    code = ask.main([str(path), "À quelle heure ferme la bibliothèque ?"])

    captured = capsys.readouterr()
    assert code == 1
    assert "Erreur technique" in captured.err
    assert "panne interne" in captured.err
    assert "Réponse :" not in captured.out
