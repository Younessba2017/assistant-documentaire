"""Extraction du texte d'un PDF, page par page."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Union

from pypdf import PdfReader
from pypdf.errors import DependencyError, PyPdfError

PdfSource = Union[str, Path, BinaryIO]


class ExtractionError(Exception):
    """Erreur d'extraction dont le message peut être affiché à l'utilisateur."""


class UnreadablePDFError(ExtractionError):
    """Le fichier n'est pas un PDF valide ou il est corrompu."""


class ProtectedPDFError(ExtractionError):
    """Le PDF est chiffré et ne peut pas être ouvert sans mot de passe."""


class NoTextError(ExtractionError):
    """Le PDF ne contient aucun texte exploitable (scan, images seules)."""


@dataclass(frozen=True)
class Page:
    """Texte d'une page. `number` est le rang de la page dans le fichier,
    à partir de 1 ; il peut différer du numéro imprimé sur le document."""

    number: int
    text: str


def extract_pages(source: PdfSource) -> list[Page]:
    """Lit le PDF et renvoie une entrée par page, dans l'ordre du fichier.

    Les pages sans texte sont conservées avec un texte vide afin que les
    numéros de page restent alignés sur le fichier d'origine.

    `source` est un chemin ou un objet fichier binaire (fichier téléversé).
    """
    try:
        reader = PdfReader(source)
        if reader.is_encrypted and not _unlock(reader):
            raise ProtectedPDFError(
                "Ce PDF est protégé par un mot de passe et ne peut pas être lu."
            )
        pages = [
            Page(number=number, text=page.extract_text() or "")
            for number, page in enumerate(reader.pages, start=1)
        ]
    except PyPdfError as error:
        raise UnreadablePDFError(
            "Ce fichier est illisible : il ne s'agit pas d'un PDF valide "
            "ou il est endommagé."
        ) from error

    if not any(page.text.strip() for page in pages):
        raise NoTextError(
            "Aucun texte exploitable n'a été trouvé dans ce PDF. Il est "
            "probablement constitué uniquement d'images (document scanné)."
        )
    return pages


def _unlock(reader: PdfReader) -> bool:
    """Tente l'ouverture avec le mot de passe vide, cas des PDF dont seules
    la modification ou l'impression sont restreintes."""
    try:
        return bool(reader.decrypt(""))
    except (DependencyError, NotImplementedError):
        # Chiffrement non pris en charge par l'installation actuelle.
        return False
