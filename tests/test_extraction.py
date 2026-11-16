import io

import pytest

from rag.extraction import (
    ExtractionError,
    NoTextError,
    Page,
    ProtectedPDFError,
    UnreadablePDFError,
    extract_pages,
)
from tests.conftest import build_pdf


def test_one_entry_per_page_in_file_order(make_pdf):
    path = make_pdf(["Introduction du rapport", "Méthode employée", "Conclusion générale"])

    pages = extract_pages(path)

    assert [page.number for page in pages] == [1, 2, 3]
    assert "Introduction du rapport" in pages[0].text
    assert "Méthode employée" in pages[1].text
    assert "Conclusion générale" in pages[2].text


def test_page_text_does_not_leak_into_other_pages(make_pdf):
    pages = extract_pages(make_pdf(["alpha", "beta"]))

    assert "beta" not in pages[0].text
    assert "alpha" not in pages[1].text


def test_lines_of_a_page_are_kept_in_order(make_pdf):
    pages = extract_pages(make_pdf(["première ligne\ndeuxième ligne\ntroisième ligne"]))

    text = pages[0].text
    assert text.index("première") < text.index("deuxième") < text.index("troisième")


def test_accepts_a_path_given_as_string(make_pdf):
    pages = extract_pages(str(make_pdf(["contenu"])))

    assert pages == [Page(number=1, text=pages[0].text)]
    assert "contenu" in pages[0].text


def test_accepts_a_binary_file_object():
    stream = io.BytesIO(build_pdf(["fichier téléversé"]))

    pages = extract_pages(stream)

    assert len(pages) == 1
    assert "fichier téléversé" in pages[0].text


def test_blank_page_is_kept_so_numbering_stays_aligned(make_pdf):
    pages = extract_pages(make_pdf(["début", "", "fin"]))

    assert [page.number for page in pages] == [1, 2, 3]
    assert pages[1].text.strip() == ""
    assert "fin" in pages[2].text


def test_pdf_without_any_text_is_reported(make_pdf):
    with pytest.raises(NoTextError, match="Aucun texte exploitable"):
        extract_pages(make_pdf(["", ""]))


def test_file_that_is_not_a_pdf_is_reported(tmp_path):
    path = tmp_path / "faux.pdf"
    path.write_bytes(b"ceci n'est pas un PDF, seulement du texte brut")

    with pytest.raises(UnreadablePDFError, match="illisible"):
        extract_pages(path)


def test_empty_file_is_reported(tmp_path):
    path = tmp_path / "vide.pdf"
    path.write_bytes(b"")

    with pytest.raises(UnreadablePDFError):
        extract_pages(path)


def test_truncated_pdf_is_reported(tmp_path):
    path = tmp_path / "tronque.pdf"
    path.write_bytes(build_pdf(["texte " * 50])[:60])

    with pytest.raises(UnreadablePDFError):
        extract_pages(path)


def test_password_protected_pdf_is_reported(make_pdf):
    path = make_pdf(["secret"], user_password="motdepasse", owner_password="proprio")

    with pytest.raises(ProtectedPDFError, match="mot de passe"):
        extract_pages(path)


def test_pdf_restricted_without_open_password_is_still_read(make_pdf):
    path = make_pdf(["lecture autorisée"], user_password="", owner_password="proprio")

    pages = extract_pages(path)

    assert "lecture autorisée" in pages[0].text


def test_all_extraction_errors_share_a_base_class():
    for error in (UnreadablePDFError, ProtectedPDFError, NoTextError):
        assert issubclass(error, ExtractionError)


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_pages(tmp_path / "absent.pdf")
