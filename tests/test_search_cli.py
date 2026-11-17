import re

import pytest

import search
from rag import config
from rag.chunking import Chunk
from rag.index import SearchResult


def make_result(text="Texte du passage.", pages=(3,), score=0.87654, chunk_id=4):
    chunk = Chunk(id=chunk_id, text=text, pages=pages, token_count=3)
    return SearchResult(chunk=chunk, score=score)


# --- Mise en forme ----------------------------------------------------------


def test_single_page_is_written_in_the_singular():
    assert search.format_pages((3,)) == "page 3"


def test_several_pages_are_listed():
    assert search.format_pages((3, 4)) == "pages 3, 4"


def test_result_shows_rank_score_passage_id_and_pages():
    text = search.format_result(2, make_result(pages=(3, 4)))

    assert text == "[2] score 0.877 | passage 4 | pages 3, 4\nTexte du passage."


def test_long_passage_can_be_truncated_for_display():
    text = search.format_result(1, make_result(text="mot " * 100), max_chars=20)

    body = text.split("\n", 1)[1]
    assert body == "mot mot mot mot mot […]"


def test_short_passage_is_not_marked_as_truncated():
    text = search.format_result(1, make_result(text="court"), max_chars=20)

    assert text.endswith("\ncourt")


# --- Erreurs signalées avant tout calcul ------------------------------------


def test_missing_file_is_reported(tmp_path, capsys):
    code = search.main([str(tmp_path / "absent.pdf"), "question"])

    assert code == 1
    assert "introuvable" in capsys.readouterr().err


def test_unreadable_file_is_reported(tmp_path, capsys):
    path = tmp_path / "faux.pdf"
    path.write_bytes(b"pas un PDF")

    code = search.main([str(path), "question"])

    assert code == 1
    assert "illisible" in capsys.readouterr().err


def test_pdf_without_text_is_reported(make_pdf, capsys):
    code = search.main([str(make_pdf(["", ""])), "question"])

    assert code == 1
    assert "Aucun texte exploitable" in capsys.readouterr().err


def test_empty_question_is_reported(make_pdf, capsys):
    code = search.main([str(make_pdf(["contenu"])), "   "])

    assert code == 1
    assert "question est vide" in capsys.readouterr().err


def test_non_positive_top_k_is_reported(make_pdf, capsys):
    code = search.main([str(make_pdf(["contenu"])), "question", "-k", "0"])

    assert code == 1
    assert capsys.readouterr().err.startswith("Erreur")


# --- Exécution complète avec le modèle E5 réel ------------------------------

SENTENCES = [
    "Le remboursement des frais de transport doit être demandé sous trente jours.",
    "La photosynthèse transforme la lumière du soleil en énergie chimique.",
    "Le serveur doit être redémarré après chaque mise à jour.",
    "La bibliothèque est ouverte du lundi au samedi.",
]


@pytest.fixture
def long_pdf(make_pdf):
    pages = ["\n".join(f"Page {n}. {s}" for s in SENTENCES * 12) for n in range(1, 5)]
    return make_pdf(pages, name="rapport.pdf")


def test_command_prints_the_configured_number_of_passages(real_embedder, long_pdf, capsys):
    code = search.main([str(long_pdf), "Quand la bibliothèque est-elle ouverte ?"])

    output = capsys.readouterr().out
    assert code == 0
    assert "Document : rapport.pdf (4 pages," in output
    assert "Question : Quand la bibliothèque est-elle ouverte ?" in output
    headers = re.findall(r"^\[(\d)\] score (-?\d\.\d{3}) \| passage \d+ \| pages? [\d, ]+$",
                         output, flags=re.MULTILINE)
    assert [rank for rank, _ in headers] == [str(n) for n in range(1, config.TOP_K + 1)]
    scores = [float(score) for _, score in headers]
    assert scores == sorted(scores, reverse=True)


def test_top_k_option_changes_the_number_of_passages(real_embedder, long_pdf, capsys):
    code = search.main([str(long_pdf), "bibliothèque", "-k", "5", "--max-chars", "80"])

    output = capsys.readouterr().out
    assert code == 0
    assert len(re.findall(r"^\[\d\] score", output, flags=re.MULTILINE)) == 5
    assert "[6]" not in output
