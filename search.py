"""Affiche les passages d'un PDF les plus proches d'une question.

Exemple :
    python search.py document.pdf "Quels sont les objectifs du projet ?"
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

from rag import config
from rag.chunking import chunk_pages
from rag.extraction import ExtractionError, extract_pages
from rag.index import PassageIndex, SearchResult


def format_pages(pages: Sequence[int]) -> str:
    if len(pages) == 1:
        return f"page {pages[0]}"
    return "pages " + ", ".join(str(number) for number in pages)


def format_result(rank: int, result: SearchResult, max_chars: int | None = None) -> str:
    text = result.chunk.text
    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars].rstrip() + " […]"
    header = (
        f"[{rank}] score {result.score:.3f} | passage {result.chunk.id} | "
        f"{format_pages(result.chunk.pages)}"
    )
    return f"{header}\n{text}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recherche les passages d'un PDF les plus proches d'une question."
    )
    parser.add_argument("pdf", type=Path, help="chemin du fichier PDF")
    parser.add_argument("question", help="question en langage naturel")
    parser.add_argument(
        "-k", "--top-k", type=int, default=config.TOP_K,
        help=f"nombre de passages à afficher (défaut : {config.TOP_K})",
    )
    parser.add_argument(
        "--max-chars", type=int, default=None,
        help="tronque l'affichage de chaque passage à ce nombre de caractères",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Les avertissements internes du lecteur PDF n'aident pas l'utilisateur.
    logging.getLogger("pypdf").setLevel(logging.ERROR)

    if not args.question.strip():
        print("Erreur : la question est vide.", file=sys.stderr)
        return 1
    if args.top_k <= 0:
        print("Erreur : le nombre de passages doit être supérieur à zéro.", file=sys.stderr)
        return 1

    try:
        pages = extract_pages(args.pdf)
    except FileNotFoundError:
        print(f"Erreur : fichier introuvable : {args.pdf}", file=sys.stderr)
        return 1
    except ExtractionError as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1

    index = PassageIndex(chunk_pages(pages))
    results = index.search(args.question, top_k=args.top_k)

    print(f"Document : {args.pdf.name} ({len(pages)} pages, {len(index)} passages)")
    print(f"Question : {args.question}")
    for rank, result in enumerate(results, start=1):
        print()
        print(format_result(rank, result, max_chars=args.max_chars))
    return 0


if __name__ == "__main__":
    # Évite un plantage si la console ne sait pas afficher un caractère.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    sys.exit(main())
