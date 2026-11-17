"""Répond à une question sur un PDF, en citant les passages utilisés.

Exemple :
    python ask.py document.pdf "Quels sont les objectifs du projet ?"

Le service Ollama doit être démarré et le modèle configuré téléchargé.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Sequence

from rag.chunking import chunk_pages
from rag.extraction import ExtractionError, extract_pages
from rag.generation import Answer, GenerationError, generate_answer
from rag.index import PassageIndex
from search import format_pages


def format_seconds(seconds: float) -> str:
    return f"{seconds:.1f}".replace(".", ",") + " s"


def format_answer(answer: Answer, max_chars: int | None = None) -> str:
    lines = ["Réponse :", answer.text]
    if answer.excerpt:
        lines += ["", "Extrait vérifié dans le document :", f"« {answer.excerpt} »"]
    if answer.sources:
        lines += ["", "Passages cités :"]
        for chunk in answer.sources:
            text = chunk.text
            if max_chars is not None and len(text) > max_chars:
                text = text[:max_chars].rstrip() + " […]"
            lines += ["", f"[passage {chunk.id} | {format_pages(chunk.pages)}]", text]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Répond à une question sur un PDF à partir de ses passages."
    )
    parser.add_argument("pdf", type=Path, help="chemin du fichier PDF")
    parser.add_argument("question", help="question en langage naturel")
    parser.add_argument(
        "--max-chars", type=int, default=None,
        help="tronque l'affichage de chaque passage cité à ce nombre de caractères",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.getLogger("pypdf").setLevel(logging.ERROR)

    if not args.question.strip():
        print("Erreur : la question est vide.", file=sys.stderr)
        return 1

    started = time.perf_counter()
    try:
        pages = extract_pages(args.pdf)
    except FileNotFoundError:
        print(f"Erreur : fichier introuvable : {args.pdf}", file=sys.stderr)
        return 1
    except ExtractionError as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1
    index = PassageIndex(chunk_pages(pages))
    preparation = time.perf_counter() - started

    # Le temps de réponse couvre la recherche et la génération ; la
    # préparation du document n'a lieu qu'une fois et est comptée à part.
    started = time.perf_counter()
    results = index.search(args.question)
    try:
        answer = generate_answer(args.question, [result.chunk for result in results])
    except GenerationError as error:
        print(f"Erreur technique : {error}", file=sys.stderr)
        return 1
    response_time = time.perf_counter() - started

    print(f"Document : {args.pdf.name} ({len(pages)} pages, {len(index)} passages)")
    print(f"Question : {args.question}")
    print()
    print(format_answer(answer, max_chars=args.max_chars))
    print()
    print(f"Temps de réponse : {format_seconds(response_time)} (recherche et génération)")
    print(f"Préparation du document : {format_seconds(preparation)}")
    return 0


if __name__ == "__main__":
    # Évite un plantage si la console ne sait pas afficher un caractère.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    sys.exit(main())
