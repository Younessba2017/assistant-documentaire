"""Repérage des passages de bibliographie et de références.

Les pages de références (liens, ISBN, DOI, « consulté le »…) n'apportent
rien à la recherche et peuvent évincer les passages utiles. Un passage est
considéré comme bibliographique quand la densité de ces marqueurs dépasse le
seuil configuré. La mesure se fait par passage et non par page : une même
page peut contenir la fin du texte et le début des références.
"""

from __future__ import annotations

import re

from rag import config

_MARKERS = re.compile(
    r"https?://|www\.|\bdoi\b|\bisbn\b|\bissn\b|\bean\b|\boclc\b|consulté le|"
    r"lire en ligne|présentation en ligne|\(en\)|\bvol\.|\bp\. ?\d|\bpp\. ?\d|"
    r"\bn ?o? ?\d|\bet al\b|\(dir\.\)|\bcoll\.",
    re.IGNORECASE,
)


def reference_density(text: str) -> float:
    """Nombre de marqueurs bibliographiques pour 100 mots."""
    words = len(text.split())
    if not words:
        return 0.0
    return 100 * len(_MARKERS.findall(text)) / words


def is_reference(text: str) -> bool:
    return reference_density(text) >= config.REFERENCE_MARKERS_PER_100_WORDS
