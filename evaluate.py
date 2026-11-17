"""Évalue la recherche et la génération sur un lot du jeu de questions.

Exemple :
    python evaluate.py --lot dev

Le lot test est réservé aux résultats finaux : il ne doit pas servir à régler
les paramètres, et son évaluation demande l'option --confirmer-test.

Pour chaque question, le script mesure le rang du passage attendu parmi les
5 premiers résultats de la recherche, puis génère la réponse avec le réglage
de config.py. Il écrit dans eval/resultats/ un rapport Markdown (une ligne
par question, réponse attendue à côté de la réponse obtenue, colonne de
justesse à remplir à la main) et un fichier JSON détaillé. Le JSON est
enregistré après chaque question : --reprendre permet de continuer une
évaluation interrompue sans refaire les questions déjà traitées.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

from rag import config
from rag.chunking import Chunk, chunk_pages
from rag.embedding import Embedder
from rag.extraction import extract_pages
from rag.generation import Answer, GenerationError, generate_answer
from rag.index import PassageIndex
from rag.verification import find_excerpt

ROOT = Path(__file__).resolve().parent
QUESTIONS_PATH = ROOT / "eval" / "questions.json"
RESULTS_DIR = ROOT / "eval" / "resultats"
# Profondeur à laquelle le passage attendu est recherché (top 3 et top 5).
RETRIEVAL_DEPTH = 5
# Nombre de mots de chaque moitié d'un extrait, pour le retrouver quand il
# est à cheval sur deux passages.
STRADDLE_WORDS = 8

ANSWER, ABSTENTION, ERROR = "reponse", "abstention", "erreur"


@dataclass(frozen=True)
class PreparedDocument:
    index: PassageIndex
    page_count: int
    seconds: float


# --- Préparation et mesures -------------------------------------------------


def squash(text: str) -> str:
    return " ".join(text.split())


def current_settings() -> dict:
    """Réglage évalué : deux évaluations ne sont comparables (et une
    évaluation ne peut être reprise) qu'à réglage identique."""
    return {
        "taille_passages": config.CHUNK_SIZE,
        "chevauchement": config.CHUNK_OVERLAP,
        "passages_transmis": config.TOP_K,
        "modele_embeddings": config.EMBEDDING_MODEL,
        "modele_langage": config.LLM_MODEL,
        "num_ctx": config.LLM_NUM_CTX,
        "temperature": config.LLM_TEMPERATURE,
    }


def load_questions(path: Path, lot: str) -> tuple[dict[str, str], list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["documents"], [q for q in data["questions"] if q["lot"] == lot]


def prepare_document(path: Path, embedder: Embedder) -> PreparedDocument:
    started = time.perf_counter()
    pages = extract_pages(path)
    index = PassageIndex(chunk_pages(pages), embedder=embedder)
    return PreparedDocument(index, len(pages), time.perf_counter() - started)


def expected_chunk_ids(chunks: Sequence[Chunk], excerpt: str) -> tuple[list[int], bool]:
    """Passages qui contiennent l'extrait attendu, et indicateur « à cheval ».

    Si aucun passage ne contient l'extrait entier, il est à cheval sur deux
    passages : on retient alors ceux qui contiennent son début ou sa fin.
    """
    target = squash(excerpt)
    whole = [chunk.id for chunk in chunks if target in squash(chunk.text)]
    if whole:
        return whole, False
    words = target.split()
    size = min(STRADDLE_WORDS, max(1, len(words) // 2))
    head = " ".join(words[:size])
    tail = " ".join(words[-size:])
    parts = [
        chunk.id for chunk in chunks if head in squash(chunk.text) or tail in squash(chunk.text)
    ]
    return parts, True


def references_valid(answer: Answer, sent: Sequence[Chunk], page_count: int) -> bool:
    """Chaque passage cité a été transmis au modèle, ses pages existent dans
    le document et l'extrait affiché s'y retrouve."""
    sent_ids = {chunk.id for chunk in sent}
    return bool(answer.sources) and all(
        chunk.id in sent_ids
        and all(1 <= page <= page_count for page in chunk.pages)
        and find_excerpt(answer.excerpt, chunk.text) is not None
        for chunk in answer.sources
    )


def evaluate_question(question: dict, document: PreparedDocument) -> dict:
    """Recherche, génération et mesures pour une question."""
    answerable = question["repondable"]
    if answerable:
        expected, straddling = expected_chunk_ids(document.index.chunks, question["extrait"])
    else:
        expected, straddling = [], False

    started = time.perf_counter()
    results = document.index.search(
        question["question"], top_k=max(RETRIEVAL_DEPTH, config.TOP_K)
    )
    sent = [result.chunk for result in results[: config.TOP_K]]
    try:
        answer, error = generate_answer(question["question"], sent), None
    except GenerationError as exc:
        answer, error = None, str(exc)
    seconds = time.perf_counter() - started

    retrieved = [result.chunk.id for result in results[:RETRIEVAL_DEPTH]]
    rank = next((rank for rank, cid in enumerate(retrieved, 1) if cid in expected), None)
    if answer is None:
        status = ERROR
    else:
        status = ANSWER if answer.sufficient else ABSTENTION
    cited = [chunk.id for chunk in answer.sources] if answer else []

    return {
        "id": question["id"],
        "document": question["document"],
        "type": question["type"],
        "repondable": answerable,
        "question": question["question"],
        "reponse_attendue": question.get("reponse_attendue", ""),
        "page_attendue": question.get("page"),
        "extrait_attendu": question.get("extrait", ""),
        "passages_attendus": expected,
        "extrait_a_cheval": straddling,
        "passages_retrouves": [
            {"id": r.chunk.id, "pages": list(r.chunk.pages), "score": round(r.score, 4)}
            for r in results[:RETRIEVAL_DEPTH]
        ],
        "rang": rank,
        "passages_transmis": [chunk.id for chunk in sent],
        "statut": status,
        "reponse": answer.text if answer else "",
        "extrait_verifie": answer.excerpt if answer else "",
        "passages_cites": cited,
        "pages_citees": sorted({p for chunk in answer.sources for p in chunk.pages}) if answer else [],
        "passage_attendu_cite": (bool(set(cited) & set(expected)) if answerable else None)
        if status == ANSWER
        else None,
        "references_valides": (
            references_valid(answer, sent, document.page_count) if status == ANSWER else None
        ),
        "essais": answer.attempts if answer else None,
        "temps_s": round(seconds, 2),
        "erreur": error,
    }


def rate(count: int, total: int) -> dict:
    return {"nombre": count, "total": total, "taux": (count / total) if total else None}


def compute_metrics(rows: Sequence[dict]) -> dict:
    answerable = [row for row in rows if row["repondable"]]
    unanswerable = [row for row in rows if not row["repondable"]]
    answered = [row for row in rows if row["statut"] == ANSWER]
    answered_answerable = [row for row in answered if row["repondable"]]
    times = [row["temps_s"] for row in rows if row["statut"] != ERROR]

    def found_within(depth: int) -> int:
        return sum(row["rang"] is not None and row["rang"] <= depth for row in answerable)

    return {
        "passages_retrouves_top3": rate(found_within(3), len(answerable)),
        "passages_retrouves_top5": rate(found_within(5), len(answerable)),
        "abstentions_correctes": rate(
            sum(row["statut"] == ABSTENTION for row in unanswerable), len(unanswerable)
        ),
        "abstentions_a_tort": rate(
            sum(row["statut"] == ABSTENTION for row in answerable), len(answerable)
        ),
        "reponses_sans_reponse_attendue": rate(
            sum(row["statut"] == ANSWER for row in unanswerable), len(unanswerable)
        ),
        "references_valides": rate(
            sum(bool(row["references_valides"]) for row in answered), len(answered)
        ),
        "passage_attendu_cite": rate(
            sum(bool(row["passage_attendu_cite"]) for row in answered_answerable),
            len(answered_answerable),
        ),
        "erreurs_techniques": rate(sum(row["statut"] == ERROR for row in rows), len(rows)),
        "temps_median_s": round(statistics.median(times), 1) if times else None,
        "temps_max_s": round(max(times), 1) if times else None,
    }


# --- Rapport ----------------------------------------------------------------

METRIC_LABELS = [
    ("passages_retrouves_top3", "Passage attendu dans les 3 premiers résultats"),
    ("passages_retrouves_top5", "Passage attendu dans les 5 premiers résultats"),
    ("abstentions_correctes", "Abstentions correctes (questions sans réponse)"),
    ("reponses_sans_reponse_attendue", "Réponses données à des questions sans réponse"),
    ("abstentions_a_tort", "Abstentions à tort (questions avec réponse)"),
    ("references_valides", "Références valides (réponses données)"),
    ("passage_attendu_cite", "Passage attendu cité (réponses aux questions avec réponse)"),
    ("erreurs_techniques", "Erreurs techniques"),
]


def format_rate(value: dict) -> str:
    if not value["total"]:
        return "—"
    return f"{value['nombre']} / {value['total']} ({round(100 * value['taux'])} %)"


def format_seconds(seconds: float | None) -> str:
    return "—" if seconds is None else f"{seconds:.1f}".replace(".", ",") + " s"


def cell(text) -> str:
    """Texte utilisable dans une cellule de tableau Markdown."""
    return " ".join(str(text).split()).replace("|", "\\|") or "—"


def obtained(row: dict) -> str:
    if row["statut"] == ABSTENTION:
        return "*Abstention*"
    if row["statut"] == ERROR:
        return f"*Erreur technique : {row['erreur']}*"
    return row["reponse"]


def render_report(data: dict) -> str:
    settings, metrics = data["reglage"], data["metriques"]
    lines = [
        f"# Évaluation — lot {data['lot']}",
        "",
        f"Date : {data['date']} · commit : {data['commit'] or 'inconnu'}",
        "",
        f"Réglage : passages de {settings['taille_passages']} tokens, chevauchement "
        f"{settings['chevauchement']}, {settings['passages_transmis']} passages transmis, "
        f"modèle {settings['modele_langage']} (num_ctx {settings['num_ctx']}, "
        f"température {settings['temperature']}).",
        "",
        "## Documents",
        "",
        "| Document | Pages | Passages | Préparation |",
        "|---|---|---|---|",
    ]
    for code, info in data["documents"].items():
        lines.append(
            f"| {code} | {info['pages']} | {info['passages']} | "
            f"{format_seconds(info['preparation_s'])} |"
        )
    lines += ["", "## Mesures", "", "| Mesure | Résultat |", "|---|---|"]
    for key, label in METRIC_LABELS:
        lines.append(f"| {label} | {format_rate(metrics[key])} |")
    lines += [
        f"| Temps de réponse médian (recherche et génération) | "
        f"{format_seconds(metrics['temps_median_s'])} |",
        f"| Temps de réponse maximal | {format_seconds(metrics['temps_max_s'])} |",
        "",
        "La justesse des réponses se juge à la main : colonne « Juste ? » à remplir.",
        "",
        "## Questions",
        "",
        "| Id | Type | Question | Réponse attendue | Réponse obtenue | Extrait vérifié "
        "| Pages citées | Rang du passage attendu | Passage attendu cité | Temps | Juste ? |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in data["questions"]:
        if row["repondable"]:
            expected = f"{row['reponse_attendue']} (p. {row['page_attendue']})"
            rank = str(row["rang"]) if row["rang"] else f"absent du top {RETRIEVAL_DEPTH}"
            cited = {True: "oui", False: "non", None: "—"}[row["passage_attendu_cite"]]
        else:
            expected, rank, cited = "Pas de réponse dans le document", "—", "—"
        pages = ", ".join(map(str, row["pages_citees"])) or "—"
        values = (
            row["id"], row["type"], row["question"], expected, obtained(row),
            row["extrait_verifie"], pages, rank, cited, format_seconds(row["temps_s"]),
        )
        # La dernière colonne, « Juste ? », reste vide : elle se remplit à la main.
        lines.append("| " + " | ".join(cell(value) for value in values) + " |  |")
    straddling = [row["id"] for row in data["questions"] if row["extrait_a_cheval"]]
    missing = [
        row["id"] for row in data["questions"] if row["repondable"] and not row["passages_attendus"]
    ]
    if straddling or missing:
        lines += ["", "## Remarques", ""]
        if straddling:
            lines.append(
                f"- Extrait attendu à cheval sur deux passages : {', '.join(straddling)} "
                "(un passage contenant son début ou sa fin compte comme retrouvé)."
            )
        if missing:
            lines.append(f"- Extrait attendu introuvable dans les passages : {', '.join(missing)}.")
    return "\n".join(lines) + "\n"


# --- Exécution --------------------------------------------------------------


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, check=True, timeout=10,
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def previous_rows(json_path: Path, lot: str, settings: dict) -> list[dict]:
    """Questions déjà traitées par une évaluation interrompue au même réglage."""
    if not json_path.is_file():
        return []
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if data.get("lot") != lot or data.get("reglage") != settings:
        return []
    return data["questions"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Évalue la recherche et la génération sur un lot de questions."
    )
    parser.add_argument("--lot", choices=["dev", "test"], required=True)
    parser.add_argument(
        "--confirmer-test", action="store_true",
        help="obligatoire pour évaluer le lot test, réservé aux résultats finaux",
    )
    parser.add_argument(
        "--reprendre", action="store_true",
        help="reprend une évaluation interrompue au même réglage",
    )
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--sortie", type=Path, default=RESULTS_DIR)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.lot == "test" and not args.confirmer_test:
        print(
            "Erreur : le lot test est réservé aux résultats finaux. Ajoutez "
            "--confirmer-test une fois les réglages figés sur le lot dev.",
            file=sys.stderr,
        )
        return 2
    logging.getLogger("pypdf").setLevel(logging.ERROR)

    documents, questions = load_questions(args.questions, args.lot)
    settings = current_settings()
    args.sortie.mkdir(parents=True, exist_ok=True)
    json_path = args.sortie / f"{args.lot}.json"
    report_path = args.sortie / f"{args.lot}.md"

    done = previous_rows(json_path, args.lot, settings) if args.reprendre else []
    done_ids = {row["id"] for row in done}
    rows = [row for row in done if row["id"] in {q["id"] for q in questions}]
    data = {
        "lot": args.lot,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "commit": git_commit(),
        "reglage": settings,
        "documents": {},
        "metriques": {},
        "questions": rows,
    }

    embedder = Embedder()
    prepared: dict[str, PreparedDocument] = {}
    for position, question in enumerate(questions, start=1):
        code = question["document"]
        if code not in prepared:
            print(f"Préparation de {code}…", file=sys.stderr, flush=True)
            prepared[code] = prepare_document(ROOT / documents[code], embedder)
            data["documents"][code] = {
                "pages": prepared[code].page_count,
                "passages": len(prepared[code].index),
                "preparation_s": round(prepared[code].seconds, 1),
            }
        if question["id"] in done_ids:
            continue
        row = evaluate_question(question, prepared[code])
        rows.append(row)
        data["metriques"] = compute_metrics(rows)
        json_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print(
            f"[{position}/{len(questions)}] {row['id']} : {row['statut']} "
            f"({format_seconds(row['temps_s'])}, rang {row['rang'] or '-'})",
            file=sys.stderr, flush=True,
        )

    order = {q["id"]: n for n, q in enumerate(questions)}
    rows.sort(key=lambda row: order[row["id"]])
    data["metriques"] = compute_metrics(rows)
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    report_path.write_text(render_report(data), encoding="utf-8")
    print(f"Résultats : {report_path} et {json_path.name}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    sys.exit(main())
