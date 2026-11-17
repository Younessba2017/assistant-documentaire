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

--recherche-seule mesure uniquement la recherche (top 3 et top 5), sans
génération. --config CLE=VALEUR modifie un paramètre de config.py le temps
de l'évaluation, pour comparer des réglages sans changer le réglage par
défaut ; --nom choisit alors le nom des fichiers de résultats.

    python evaluate.py --lot dev --recherche-seule --config HYBRID_SEARCH=true --nom essai
"""

from __future__ import annotations

import argparse
import ast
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
from rag.generation import (
    Answer,
    GenerationError,
    OllamaClient,
    check_relevance,
    generate_answer,
)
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
        "exclusion_references": config.EXCLUDE_REFERENCES,
        "seuil_references": config.REFERENCE_MARKERS_PER_100_WORDS,
        "recherche_hybride": config.HYBRID_SEARCH,
        "rrf_k": config.RRF_K,
        "modele_embeddings": config.EMBEDDING_MODEL,
        "modele_langage": config.LLM_MODEL,
        "num_ctx": config.LLM_NUM_CTX,
        "temperature": config.LLM_TEMPERATURE,
        "controle_pertinence": config.RELEVANCE_CHECK,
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


def evaluate_retrieval(question: dict, document: PreparedDocument) -> tuple[dict, list]:
    """Recherche et rang du passage attendu. Renvoie la ligne de résultat et
    les résultats de la recherche."""
    answerable = question["repondable"]
    if answerable:
        expected, straddling = expected_chunk_ids(document.index.chunks, question["extrait"])
    else:
        expected, straddling = [], False

    results = document.index.search(
        question["question"], top_k=max(RETRIEVAL_DEPTH, config.TOP_K)
    )
    retrieved = [result.chunk.id for result in results[:RETRIEVAL_DEPTH]]
    rank = next((rank for rank, cid in enumerate(retrieved, 1) if cid in expected), None)
    row = {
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
    }
    return row, results


class RecordingClient(OllamaClient):
    """Client Ollama qui conserve les réponses brutes du service, pour en
    relever le nombre de tokens du prompt et de la sortie."""

    def __init__(self):
        super().__init__()
        self.bodies: list[dict] = []

    def _post(self, payload: dict) -> dict:
        body = super()._post(payload)
        self.bodies.append(body)
        return body


def evaluate_question(
    question: dict, document: PreparedDocument, measure_check: bool = False
) -> dict:
    """Recherche, génération et mesures pour une question.

    Avec `measure_check`, la réponse est générée sans contrôle de pertinence,
    puis le contrôle est appliqué à part et son verdict enregistré : les
    résultats avec et sans contrôle portent ainsi sur les mêmes générations.
    """
    started = time.perf_counter()
    row, results = evaluate_retrieval(question, document)
    sent = [result.chunk for result in results[: config.TOP_K]]
    client = RecordingClient()
    saved_check = config.RELEVANCE_CHECK
    try:
        if measure_check:
            config.RELEVANCE_CHECK = False
        answer, error = generate_answer(question["question"], sent, client=client), None
    except GenerationError as exc:
        answer, error = None, str(exc)
    finally:
        config.RELEVANCE_CHECK = saved_check
    seconds = time.perf_counter() - started

    check: dict = {}
    if measure_check and answer is not None and answer.sufficient:
        check_started = time.perf_counter()
        try:
            check["controle_repond"] = check_relevance(question["question"], answer.excerpt, client)
        except GenerationError as exc:
            check["controle_repond"], check["erreur_controle"] = None, str(exc)
        check["temps_controle_s"] = round(time.perf_counter() - check_started, 2)
    # Taille du prompt de la première génération, telle que comptée par Ollama.
    prompt_tokens = client.bodies[0].get("prompt_eval_count") if client.bodies else None
    output_tokens = [body.get("eval_count") for body in client.bodies]

    answerable, expected = row["repondable"], row["passages_attendus"]
    if answer is None:
        status = ERROR
    else:
        status = ANSWER if answer.sufficient else ABSTENTION
    cited = [chunk.id for chunk in answer.sources] if answer else []

    return row | {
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
        "tokens_prompt": prompt_tokens,
        "tokens_sortie": (
            sum(output_tokens) if output_tokens and None not in output_tokens else None
        ),
        "rejete_par_controle": bool(answer and answer.relevance_rejected),
        "temps_s": round(seconds, 2),
        "erreur": error,
    } | check


def with_check(rows: Sequence[dict]) -> list[dict]:
    """Résultats tels qu'ils seraient avec le contrôle de pertinence : une
    réponse jugée hors sujet devient une abstention, et le temps du contrôle
    s'ajoute à celui de la réponse."""
    checked = []
    for row in rows:
        row = dict(row)
        if "temps_controle_s" in row:
            row["temps_s"] = round(row["temps_s"] + row["temps_controle_s"], 2)
        if row.get("erreur_controle"):
            row["statut"], row["erreur"] = ERROR, row["erreur_controle"]
        elif row.get("controle_repond") is False:
            row |= {
                "statut": ABSTENTION, "reponse": config.INSUFFICIENT_MESSAGE,
                "extrait_verifie": "", "passages_cites": [], "pages_citees": [],
                "passage_attendu_cite": None, "references_valides": None,
            }
        if row["statut"] != ANSWER:
            row["passage_attendu_cite"] = row["references_valides"] = None
        checked.append(row)
    return checked


def rate(count: int, total: int) -> dict:
    return {"nombre": count, "total": total, "taux": (count / total) if total else None}


def compute_search_metrics(rows: Sequence[dict]) -> dict:
    """Mesures de la recherche seule, sur les questions avec réponse."""
    answerable = [row for row in rows if row["repondable"]]

    def found_within(depth: int) -> int:
        return sum(row["rang"] is not None and row["rang"] <= depth for row in answerable)

    reciprocal = [1 / row["rang"] if row["rang"] else 0.0 for row in answerable]
    return {
        "passages_retrouves_top3": rate(found_within(3), len(answerable)),
        "passages_retrouves_top5": rate(found_within(5), len(answerable)),
        "rang_reciproque_moyen": round(statistics.mean(reciprocal), 3) if reciprocal else None,
    }


def compute_metrics(rows: Sequence[dict]) -> dict:
    answerable = [row for row in rows if row["repondable"]]
    unanswerable = [row for row in rows if not row["repondable"]]
    answered = [row for row in rows if row["statut"] == ANSWER]
    answered_answerable = [row for row in answered if row["repondable"]]
    times = [row["temps_s"] for row in rows if row["statut"] != ERROR]
    prompts = [row["tokens_prompt"] for row in rows if row.get("tokens_prompt") is not None]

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
        "tokens_prompt_median": round(statistics.median(prompts)) if prompts else None,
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


def render_header(data: dict, title: str) -> list[str]:
    settings = data["reglage"]
    # Les résultats antérieurs à ces options n'ont pas ces clés.
    search = "hybride (E5 + BM25, fusion RRF)" if settings.get("recherche_hybride") else "E5 seule"
    references = "exclues" if settings.get("exclusion_references") else "conservées"
    lines = [
        f"# {title} — lot {data['lot']}",
        "",
        f"Date : {data['date']} · commit : {data['commit'] or 'inconnu'}",
        "",
        f"Réglage : passages de {settings['taille_passages']} tokens, chevauchement "
        f"{settings['chevauchement']}, recherche {search}, passages de références "
        f"{references}, {settings['passages_transmis']} passages transmis, "
        f"modèle {settings['modele_langage']} (num_ctx {settings['num_ctx']}, "
        f"température {settings['temperature']}).",
    ]
    if data.get("modifications"):
        changes = ", ".join(f"{key}={value}" for key, value in data["modifications"].items())
        lines += ["", f"Paramètres modifiés pour cette évaluation : {changes}."]
    lines += [
        "",
        "## Documents",
        "",
        "| Document | Pages | Passages indexés | Passages de références exclus | Préparation |",
        "|---|---|---|---|---|",
    ]
    for code, info in data["documents"].items():
        lines.append(
            f"| {code} | {info['pages']} | {info['passages']} | {info.get('exclus', 0)} | "
            f"{format_seconds(info['preparation_s'])} |"
        )
    return lines


def render_remarks(rows: Sequence[dict]) -> list[str]:
    straddling = [row["id"] for row in rows if row["extrait_a_cheval"]]
    missing = [row["id"] for row in rows if row["repondable"] and not row["passages_attendus"]]
    if not (straddling or missing):
        return []
    lines = ["", "## Remarques", ""]
    if straddling:
        lines.append(
            f"- Extrait attendu à cheval sur deux passages : {', '.join(straddling)} "
            "(un passage contenant son début ou sa fin compte comme retrouvé)."
        )
    if missing:
        lines.append(
            f"- Extrait attendu absent des passages indexés : {', '.join(missing)}."
        )
    return lines


def render_search_report(data: dict) -> str:
    metrics = data["metriques"]
    lines = render_header(data, "Évaluation de la recherche")
    lines += [
        "",
        "## Mesures",
        "",
        "| Mesure | Résultat |",
        "|---|---|",
        f"| Passage attendu dans les 3 premiers résultats | "
        f"{format_rate(metrics['passages_retrouves_top3'])} |",
        f"| Passage attendu dans les 5 premiers résultats | "
        f"{format_rate(metrics['passages_retrouves_top5'])} |",
        f"| Rang réciproque moyen (sur 5 résultats) | {metrics['rang_reciproque_moyen']} |",
        "",
        "## Questions",
        "",
        "| Id | Question | Page attendue | Rang du passage attendu | Top 3 | Top 5 "
        "| 5 premiers résultats (passage : pages) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in data["questions"]:
        rank = row["rang"]
        found = ", ".join(
            f"{r['id']} : {'-'.join(map(str, r['pages']))}" for r in row["passages_retrouves"]
        )
        values = (
            row["id"], row["question"], row["page_attendue"],
            rank or f"absent du top {RETRIEVAL_DEPTH}",
            "oui" if rank and rank <= 3 else "non",
            "oui" if rank and rank <= 5 else "non",
            found,
        )
        lines.append("| " + " | ".join(cell(value) for value in values) + " |")
    lines += render_remarks(data["questions"])
    return "\n".join(lines) + "\n"


def render_report(data: dict) -> str:
    metrics = data["metriques"]
    lines = render_header(data, "Évaluation")
    lines += ["", "## Mesures", "", "| Mesure | Résultat |", "|---|---|"]
    for key, label in METRIC_LABELS:
        lines.append(f"| {label} | {format_rate(metrics[key])} |")
    lines += [
        f"| Temps de réponse médian (recherche et génération) | "
        f"{format_seconds(metrics['temps_median_s'])} |",
        f"| Temps de réponse maximal | {format_seconds(metrics['temps_max_s'])} |",
        f"| Taille médiane du prompt (tokens comptés par Ollama) | "
        f"{metrics.get('tokens_prompt_median') or '—'} |",
        "",
        "La justesse des réponses se juge à la main : colonne « Juste ? » à remplir.",
    ]
    measured = data.get("metriques_avec_controle")
    if measured:
        lines += [
            "",
            "## Avec le contrôle de pertinence",
            "",
            "Mêmes générations que ci-dessus ; une réponse dont l'extrait est jugé hors "
            "sujet devient une abstention, et le temps du contrôle s'ajoute.",
            "",
            "| Mesure | Sans contrôle | Avec contrôle |",
            "|---|---|---|",
        ]
        for key, label in METRIC_LABELS:
            lines.append(f"| {label} | {format_rate(metrics[key])} | {format_rate(measured[key])} |")
        lines.append(
            f"| Temps de réponse médian | {format_seconds(metrics['temps_median_s'])} | "
            f"{format_seconds(measured['temps_median_s'])} |"
        )
    check_column = " Contrôle |" if measured else ""
    lines += [
        "",
        "## Questions",
        "",
        "| Id | Type | Question | Réponse attendue | Réponse obtenue | Extrait vérifié "
        f"| Pages citées | Rang du passage attendu | Passage attendu cité | Temps |{check_column} "
        "Juste ? |",
        "|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if measured else ""),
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
        if measured:
            verdict = row.get("controle_repond")
            values += (
                "erreur" if row.get("erreur_controle")
                else {True: "répond", False: "hors sujet", None: "—"}[verdict],
            )
        # La dernière colonne, « Juste ? », reste vide : elle se remplit à la main.
        lines.append("| " + " | ".join(cell(value) for value in values) + " |  |")
    lines += render_remarks(data["questions"])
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


def parse_override(text: str) -> tuple[str, object]:
    """Lit « CLE=VALEUR ». La valeur est interprétée comme en JSON ou en
    Python (true, 200, 0.5…), sinon gardée comme texte."""
    key, separator, raw = text.partition("=")
    key = key.strip()
    if not separator or not key.isupper() or not hasattr(config, key):
        raise ValueError(f"paramètre inconnu de config.py : {key or text!r}")
    raw = raw.strip()
    for parse in (json.loads, ast.literal_eval):
        try:
            return key, parse(raw)
        except (ValueError, SyntaxError):
            continue
    return key, raw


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
        "--mesurer-controle", action="store_true",
        help="mesure l'effet du contrôle de pertinence sur les mêmes générations",
    )
    parser.add_argument(
        "--recherche-seule", action="store_true",
        help="mesure seulement la recherche (top 3 et top 5), sans génération",
    )
    parser.add_argument(
        "--config", action="append", default=[], metavar="CLE=VALEUR",
        help="modifie un paramètre de config.py pour cette évaluation (répétable)",
    )
    parser.add_argument(
        "--nom", help="nom des fichiers de résultats (par défaut : le lot)",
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
    try:
        overrides = dict(parse_override(text) for text in args.config)
    except ValueError as error:
        print(f"Erreur : {error}.", file=sys.stderr)
        return 2

    # Les modifications ne valent que pour cette évaluation.
    saved = {key: getattr(config, key) for key in overrides}
    try:
        for key, value in overrides.items():
            setattr(config, key, value)
        return run(args, overrides)
    finally:
        for key, value in saved.items():
            setattr(config, key, value)


def run(args: argparse.Namespace, overrides: dict) -> int:
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    documents, questions = load_questions(args.questions, args.lot)
    if args.recherche_seule:
        questions = [q for q in questions if q["repondable"]]
    settings = current_settings() | {
        "recherche_seule": args.recherche_seule, "mesure_controle": args.mesurer_controle,
    }
    stem = args.nom or (f"{args.lot}_recherche" if args.recherche_seule else args.lot)
    args.sortie.mkdir(parents=True, exist_ok=True)
    json_path = args.sortie / f"{stem}.json"
    report_path = args.sortie / f"{stem}.md"
    metrics_of = compute_search_metrics if args.recherche_seule else compute_metrics

    done = previous_rows(json_path, args.lot, settings) if args.reprendre else []
    done_ids = {row["id"] for row in done}
    rows = [row for row in done if row["id"] in {q["id"] for q in questions}]
    data = {
        "lot": args.lot,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "commit": git_commit(),
        "reglage": settings,
        "modifications": overrides,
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
                "exclus": prepared[code].index.excluded,
                "preparation_s": round(prepared[code].seconds, 1),
            }
        if question["id"] in done_ids:
            continue
        if args.recherche_seule:
            row, _ = evaluate_retrieval(question, prepared[code])
            status = "recherche"
        else:
            row = evaluate_question(question, prepared[code], args.mesurer_controle)
            status = f"{row['statut']}, {format_seconds(row['temps_s'])}"
        rows.append(row)
        data["metriques"] = metrics_of(rows)
        json_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print(
            f"[{position}/{len(questions)}] {row['id']} : {status}, rang {row['rang'] or '-'}",
            file=sys.stderr, flush=True,
        )

    order = {q["id"]: n for n, q in enumerate(questions)}
    rows.sort(key=lambda row: order[row["id"]])
    data["metriques"] = metrics_of(rows)
    if args.mesurer_controle and not args.recherche_seule:
        data["metriques_avec_controle"] = compute_metrics(with_check(rows))
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    render = render_search_report if args.recherche_seule else render_report
    report_path.write_text(render(data), encoding="utf-8")
    print(f"Résultats : {report_path} et {json_path.name}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    sys.exit(main())
