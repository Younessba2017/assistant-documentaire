"""Outils communs aux tests : fabrication de petits PDF de test."""

from __future__ import annotations

import io

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def _escape(line: str) -> bytes:
    raw = line.encode("cp1252")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def build_pdf(pages: list[str], user_password: str | None = None,
              owner_password: str | None = None) -> bytes:
    """Construit un PDF dont chaque page contient le texte donné (une ligne
    de texte par ligne de la chaîne). Une chaîne vide donne une page blanche."""
    writer = PdfWriter()
    font = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
                NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
            }
        )
    )
    for text in pages:
        page = writer.add_blank_page(width=595, height=842)
        if not text:
            continue
        commands = [b"BT", b"/F1 11 Tf", b"14 TL", b"56 780 Td"]
        for line in text.split("\n"):
            commands.append(b"(" + _escape(line) + b") Tj T*")
        commands.append(b"ET")
        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(commands))
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
    if user_password is not None:
        writer.encrypt(user_password=user_password, owner_password=owner_password)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.fixture(scope="session")
def real_embedder():
    """Embedder branché sur le vrai modèle E5. Les tests qui en dépendent sont
    ignorés si le modèle n'est ni en cache ni téléchargeable."""
    from rag import config
    from rag.embedding import Embedder, load_model

    try:
        return Embedder(load_model())
    except Exception as error:
        pytest.skip(f"Modèle {config.EMBEDDING_MODEL} indisponible : {error}")


@pytest.fixture
def make_pdf(tmp_path):
    """Écrit un PDF de test sur disque et renvoie son chemin."""

    def _make(pages: list[str], name: str = "document.pdf", **options):
        path = tmp_path / name
        path.write_bytes(build_pdf(pages, **options))
        return path

    return _make
