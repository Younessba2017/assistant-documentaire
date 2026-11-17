import json
import socket
import zlib

import numpy as np
import pytest

import evaluate
from rag import config
from rag.chunking import Chunk, load_tokenizer
from rag.embedding import Embedder
from rag.generation import Answer
from tests.conftest import build_pdf

LIBRARY = "La bibliothèque est ouverte du lundi au samedi, de huit heures à vingt heures."
LEASE = "Le contrat de location prend fin à l'échéance du bail, sauf reconduction tacite."


class FakeModel:
    """Faux modèle d'embeddings : rapide et sans téléchargement."""

    def get_embedding_dimension(self):
        return 8

    def encode(self, texts, **options):
        vectors = np.zeros((len(texts), 8), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                vectors[row, zlib.crc32(word.encode("utf-8")) % 8] += 1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)


def chunk(chunk_id, text, pages=(1,)):
    return Chunk(id=chunk_id, text=text, pages=pages, token_count=len(text.split()))


def row(**fields):
    """Ligne de résultat minimale pour le calcul des mesures."""
    base = {
        "repondable": True, "statut": evaluate.ANSWER, "rang": 1,
        "references_valides": True, "passage_attendu_cite": True, "temps_s": 10.0,
    }
    return base | fields


# --- Passage attendu --------------------------------------------------------


def test_expected_passage_is_the_one_containing_the_excerpt():
    chunks = [chunk(0, "Introduction."), chunk(1, f"Horaires\n{LIBRARY}"), chunk(2, "Fin.")]

    assert evaluate.expected_chunk_ids(chunks, "ouverte du lundi au\nsamedi") == ([1], False)


def test_every_passage_containing_the_excerpt_counts():
    chunks = [chunk(0, f"Avant. {LIBRARY}"), chunk(1, f"{LIBRARY} Après.")]

    assert evaluate.expected_chunk_ids(chunks, LIBRARY) == ([0, 1], False)


def test_excerpt_straddling_two_passages_is_flagged():
    first = "La bibliothèque est ouverte du lundi au"
    second = "samedi, de huit heures à vingt heures."
    assert f"{first} {second}" == LIBRARY
    chunks = [chunk(0, f"Début. {first}"), chunk(1, f"{second} Suite."), chunk(2, "Autre.")]

    ids, straddling = evaluate.expected_chunk_ids(chunks, LIBRARY)

    assert straddling is True
    assert ids == [0, 1]


# --- Validité des références ------------------------------------------------


def make_answer(sources, excerpt="ouverte du lundi au samedi"):
    return Answer(text="Réponse.", excerpt=excerpt, sources=tuple(sources), sufficient=True, attempts=1)


def test_references_are_valid_when_cited_passage_was_sent_and_contains_the_excerpt():
    sent = [chunk(4, LIBRARY, pages=(2, 3))]

    assert evaluate.references_valid(make_answer(sent), sent, page_count=3) is True


@pytest.mark.parametrize(
    "case",
    ["not_sent", "page_out_of_range", "excerpt_missing", "no_source"],
)
def test_invalid_references_are_detected(case):
    good = chunk(4, LIBRARY, pages=(2,))
    sent = [good]
    answer = {
        "not_sent": make_answer([chunk(9, LIBRARY)]),
        "page_out_of_range": make_answer([chunk(4, LIBRARY, pages=(7,))]),
        "excerpt_missing": make_answer([good], excerpt="la piscine ferme le dimanche soir"),
        "no_source": make_answer([]),
    }[case]

    assert evaluate.references_valid(answer, sent, page_count=3) is False


# --- Mesures ----------------------------------------------------------------


def test_metrics_count_retrieval_abstentions_references_and_errors():
    rows = [
        row(rang=1, temps_s=10.0),
        row(rang=3, temps_s=20.0, passage_attendu_cite=False),
        row(rang=5, statut=evaluate.ABSTENTION, references_valides=None, passage_attendu_cite=None, temps_s=30.0),
        row(rang=None, references_valides=False, passage_attendu_cite=False, temps_s=40.0),
        row(repondable=False, rang=None, statut=evaluate.ABSTENTION, references_valides=None,
            passage_attendu_cite=None, temps_s=5.0),
        row(repondable=False, rang=None, passage_attendu_cite=None, temps_s=6.0),
        row(rang=2, statut=evaluate.ERROR, references_valides=None, passage_attendu_cite=None,
            temps_s=1.0),
    ]

    metrics = evaluate.compute_metrics(rows)

    assert metrics["passages_retrouves_top3"] == {"nombre": 3, "total": 5, "taux": 0.6}
    assert metrics["passages_retrouves_top5"] == {"nombre": 4, "total": 5, "taux": 0.8}
    assert metrics["abstentions_correctes"] == {"nombre": 1, "total": 2, "taux": 0.5}
    assert metrics["reponses_sans_reponse_attendue"] == {"nombre": 1, "total": 2, "taux": 0.5}
    assert metrics["abstentions_a_tort"] == {"nombre": 1, "total": 5, "taux": 0.2}
    assert metrics["references_valides"] == {"nombre": 3, "total": 4, "taux": 0.75}
    assert metrics["passage_attendu_cite"] == {"nombre": 1, "total": 3, "taux": 1 / 3}
    assert metrics["erreurs_techniques"] == {"nombre": 1, "total": 7, "taux": 1 / 7}
    assert metrics["temps_median_s"] == 15.0  # erreurs exclues
    assert metrics["temps_max_s"] == 40.0


def test_metrics_of_an_empty_category_have_no_rate():
    metrics = evaluate.compute_metrics([row()])

    assert metrics["abstentions_correctes"] == {"nombre": 0, "total": 0, "taux": None}
    assert evaluate.format_rate(metrics["abstentions_correctes"]) == "—"


def test_rates_and_times_are_formatted_in_french():
    assert evaluate.format_rate({"nombre": 7, "total": 10, "taux": 0.7}) == "7 / 10 (70 %)"
    assert evaluate.format_seconds(34.25) == "34,2 s"


def test_table_cells_keep_one_line_and_escape_pipes():
    assert evaluate.cell("a | b\nc") == "a \\| b c"
    assert evaluate.cell("") == "—"


# --- Exécution complète : faux modèle d'embeddings, Ollama simulé ------------


@pytest.fixture
def evaluation(tmp_path, monkeypatch, fake_ollama):
    """Deux documents d'une page et un jeu de trois questions (deux dev,
    une test). Le faux modèle de langage recopie la phrase de la
    bibliothèque quand on l'interroge à son sujet et s'abstient sinon."""
    try:
        load_tokenizer()
    except Exception as error:
        pytest.skip(f"Tokenizer {config.EMBEDDING_MODEL} indisponible : {error}")
    monkeypatch.setattr("rag.embedding.load_model", lambda *a, **k: FakeModel())
    monkeypatch.setattr(config, "OLLAMA_URL", fake_ollama.url)

    library_pdf = tmp_path / "bibliotheque.pdf"
    library_pdf.write_bytes(build_pdf([f"Horaires\n{LIBRARY}"]))
    lease_pdf = tmp_path / "bail.pdf"
    lease_pdf.write_bytes(build_pdf([f"Contrat\n{LEASE}"]))
    questions = {
        "documents": {"BIB": str(library_pdf), "BAIL": str(lease_pdf)},
        "questions": [
            {
                "id": "BIB1", "document": "BIB", "lot": "dev", "type": "chiffre",
                "repondable": True, "question": "À quelle heure ferme la bibliothèque ?",
                "reponse_attendue": "À vingt heures.", "page": 1,
                "extrait": "de huit heures à vingt heures",
            },
            {
                "id": "BIB2", "document": "BIB", "lot": "dev", "type": "sans_reponse",
                "repondable": False, "question": "Combien coûte l'abonnement annuel ?",
                "termes_absents": ["abonnement"],
            },
            {
                "id": "BAIL1", "document": "BAIL", "lot": "test", "type": "condition",
                "repondable": True, "question": "Quand le bail prend-il fin ?",
                "reponse_attendue": "À son échéance.", "page": 1,
                "extrait": "prend fin à l'échéance du bail",
            },
        ],
    }
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(json.dumps(questions, ensure_ascii=False), encoding="utf-8")

    def reply(payload):
        user = payload["messages"][1]["content"]
        if "bibliothèque ?" in user:
            return json.dumps({
                "extrait": "la bibliothèque est ouverte du lundi au samedi, de huit heures à vingt heures",
                "sources": ["S1"],
                "reponse": "Elle ferme à vingt heures.",
            })
        return json.dumps({"extrait": "", "sources": [], "reponse": ""})

    fake_ollama.replies = [reply]
    output = tmp_path / "resultats"
    return questions_path, output, fake_ollama


def run(questions_path, output, *extra):
    return evaluate.main(["--questions", str(questions_path), "--sortie", str(output), *extra])


def test_dev_lot_is_evaluated_and_written(evaluation):
    questions_path, output, _ = evaluation

    assert run(questions_path, output, "--lot", "dev") == 0

    data = json.loads((output / "dev.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in data["questions"]] == ["BIB1", "BIB2"]
    first, second = data["questions"]
    assert first["statut"] == "reponse" and first["rang"] == 1
    assert first["reponse"] == "Elle ferme à vingt heures."
    assert first["extrait_verifie"].startswith("La bibliothèque est ouverte")
    assert first["pages_citees"] == [1]
    assert first["references_valides"] is True and first["passage_attendu_cite"] is True
    assert second["statut"] == "abstention" and second["rang"] is None
    assert data["documents"] == {"BIB": data["documents"]["BIB"]}
    assert data["reglage"] == evaluate.current_settings() | {
        "recherche_seule": False, "mesure_controle": False,
    }

    metrics = data["metriques"]
    assert metrics["passages_retrouves_top3"]["nombre"] == 1
    assert metrics["abstentions_correctes"] == {"nombre": 1, "total": 1, "taux": 1.0}
    assert metrics["abstentions_a_tort"]["nombre"] == 0
    assert metrics["references_valides"]["taux"] == 1.0


def test_report_puts_expected_and_obtained_answers_side_by_side(evaluation):
    questions_path, output, _ = evaluation
    run(questions_path, output, "--lot", "dev")

    report = (output / "dev.md").read_text(encoding="utf-8")

    assert report.startswith("# Évaluation — lot dev")
    assert "| Passage attendu dans les 3 premiers résultats | 1 / 1 (100 %) |" in report
    assert "| Abstentions correctes (questions sans réponse) | 1 / 1 (100 %) |" in report
    line = next(l for l in report.splitlines() if l.startswith("| BIB1 |"))
    assert "À vingt heures. (p. 1)" in line and "Elle ferme à vingt heures." in line
    assert line.endswith("|  |")  # colonne de justesse à remplir
    line = next(l for l in report.splitlines() if l.startswith("| BIB2 |"))
    assert "Pas de réponse dans le document" in line and "*Abstention*" in line


def test_test_lot_is_never_touched_by_a_dev_evaluation(evaluation):
    questions_path, output, ollama = evaluation

    run(questions_path, output, "--lot", "dev")

    assert all("bail" not in json.dumps(r, ensure_ascii=False) for r in ollama.requests)
    assert not (output / "test.json").exists()


def test_test_lot_requires_explicit_confirmation(evaluation, capsys):
    questions_path, output, ollama = evaluation

    assert run(questions_path, output, "--lot", "test") == 2

    assert "réservé aux résultats finaux" in capsys.readouterr().err
    assert ollama.requests == []
    assert not output.exists()


def test_test_lot_runs_with_confirmation(evaluation):
    questions_path, output, _ = evaluation

    assert run(questions_path, output, "--lot", "test", "--confirmer-test") == 0

    data = json.loads((output / "test.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in data["questions"]] == ["BAIL1"]


def test_resume_skips_questions_already_evaluated(evaluation):
    questions_path, output, ollama = evaluation
    run(questions_path, output, "--lot", "dev")
    calls = len(ollama.requests)

    assert run(questions_path, output, "--lot", "dev", "--reprendre") == 0

    assert len(ollama.requests) == calls
    data = json.loads((output / "dev.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in data["questions"]] == ["BIB1", "BIB2"]


def test_resume_starts_over_when_the_settings_changed(evaluation, monkeypatch):
    questions_path, output, ollama = evaluation
    run(questions_path, output, "--lot", "dev")
    calls = len(ollama.requests)
    monkeypatch.setattr(config, "TOP_K", 2)

    run(questions_path, output, "--lot", "dev", "--reprendre")

    assert len(ollama.requests) == calls + 2


def test_prompt_and_output_sizes_reported_by_ollama_are_recorded(evaluation):
    questions_path, output, ollama = evaluation
    answer = json.dumps({
        "extrait": "la bibliothèque est ouverte du lundi au samedi, de huit heures à vingt heures",
        "sources": ["S1"],
        "reponse": "Elle ferme à vingt heures.",
    })
    sizes = iter([(1200, 40), (900, 25)])

    def reply(payload):
        prompt, output_tokens = next(sizes)
        return 200, {
            "message": {"role": "assistant", "content": answer},
            "prompt_eval_count": prompt,
            "eval_count": output_tokens,
        }

    ollama.replies = [reply]

    run(questions_path, output, "--lot", "dev")

    data = json.loads((output / "dev.json").read_text(encoding="utf-8"))
    assert [r["tokens_prompt"] for r in data["questions"]] == [1200, 900]
    assert [r["tokens_sortie"] for r in data["questions"]] == [40, 25]
    assert data["metriques"]["tokens_prompt_median"] == 1050
    report = (output / "dev.md").read_text(encoding="utf-8")
    assert "| Taille médiane du prompt (tokens comptés par Ollama) | 1050 |" in report


def test_missing_token_counts_leave_the_prompt_size_empty(evaluation):
    questions_path, output, _ = evaluation

    run(questions_path, output, "--lot", "dev")

    data = json.loads((output / "dev.json").read_text(encoding="utf-8"))
    assert data["metriques"]["tokens_prompt_median"] is None
    assert "| Taille médiane du prompt (tokens comptés par Ollama) | — |" in (
        output / "dev.md"
    ).read_text(encoding="utf-8")


def test_search_only_measures_retrieval_without_generation(evaluation):
    questions_path, output, ollama = evaluation

    assert run(questions_path, output, "--lot", "dev", "--recherche-seule") == 0

    assert ollama.requests == []
    data = json.loads((output / "dev_recherche.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in data["questions"]] == ["BIB1"]  # questions avec réponse seulement
    assert data["questions"][0]["rang"] == 1
    assert "statut" not in data["questions"][0]
    assert data["metriques"] == {
        "passages_retrouves_top3": {"nombre": 1, "total": 1, "taux": 1.0},
        "passages_retrouves_top5": {"nombre": 1, "total": 1, "taux": 1.0},
        "rang_reciproque_moyen": 1.0,
    }
    report = (output / "dev_recherche.md").read_text(encoding="utf-8")
    assert report.startswith("# Évaluation de la recherche — lot dev")
    assert "| BIB1 | À quelle heure ferme la bibliothèque ? | 1 | 1 | oui | oui |" in report
    assert not (output / "dev.json").exists()


def test_config_overrides_apply_to_the_run_only(evaluation):
    questions_path, output, _ = evaluation

    defaults = (config.HYBRID_SEARCH, config.CHUNK_SIZE, config.EXCLUDE_REFERENCES)

    code = run(
        questions_path, output, "--lot", "dev", "--recherche-seule", "--nom", "essai",
        "--config", "HYBRID_SEARCH=false", "--config", "CHUNK_SIZE=150",
        "--config", "EXCLUDE_REFERENCES=False",
    )

    assert code == 0
    data = json.loads((output / "essai.json").read_text(encoding="utf-8"))
    assert data["modifications"] == {
        "HYBRID_SEARCH": False, "CHUNK_SIZE": 150, "EXCLUDE_REFERENCES": False,
    }
    assert data["reglage"]["recherche_hybride"] is False
    assert data["reglage"]["taille_passages"] == 150
    assert data["reglage"]["exclusion_references"] is False
    assert (config.HYBRID_SEARCH, config.CHUNK_SIZE, config.EXCLUDE_REFERENCES) == defaults
    report = (output / "essai.md").read_text(encoding="utf-8")
    assert "recherche E5 seule" in report and "passages de références conservées" in report
    assert "Paramètres modifiés pour cette évaluation : HYBRID_SEARCH=False" in report


@pytest.mark.parametrize(
    "text, expected",
    [
        ("TOP_K=5", ("TOP_K", 5)),
        ("HYBRID_SEARCH=false", ("HYBRID_SEARCH", False)),
        ("LLM_TEMPERATURE=0.2", ("LLM_TEMPERATURE", 0.2)),
        ("LLM_MODEL=qwen2.5:7b", ("LLM_MODEL", "qwen2.5:7b")),
    ],
)
def test_config_values_are_parsed(text, expected):
    assert evaluate.parse_override(text) == expected


@pytest.mark.parametrize("text", ["INCONNU=1", "top_k=5", "TOP_K", "=3"])
def test_unknown_or_malformed_config_is_refused(evaluation, text, capsys):
    questions_path, output, ollama = evaluation

    assert run(questions_path, output, "--lot", "dev", "--config", text) == 2

    assert "paramètre inconnu" in capsys.readouterr().err
    assert ollama.requests == []


def test_unreachable_ollama_is_recorded_as_a_technical_error(evaluation, monkeypatch):
    questions_path, output, _ = evaluation
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    monkeypatch.setattr(config, "OLLAMA_URL", f"http://127.0.0.1:{free_port}")

    assert run(questions_path, output, "--lot", "dev") == 0

    data = json.loads((output / "dev.json").read_text(encoding="utf-8"))
    assert [r["statut"] for r in data["questions"]] == ["erreur", "erreur"]
    assert "injoignable" in data["questions"][0]["erreur"]
    assert data["metriques"]["erreurs_techniques"]["nombre"] == 2
    assert data["metriques"]["abstentions_correctes"]["nombre"] == 0


# --- Mesure du contrôle de pertinence ---------------------------------------


def test_check_is_measured_on_the_same_generations(evaluation):
    questions_path, output, ollama = evaluation
    grounded = json.dumps({
        "extrait": "la bibliothèque est ouverte du lundi au samedi, de huit heures à vingt heures",
        "sources": ["S1"],
        "reponse": "Elle ferme à vingt heures.",
    })

    def reply(payload):
        if "repond" in payload["format"]["properties"]:
            return json.dumps({"repond": False})
        if "bibliothèque ?" in payload["messages"][1]["content"]:
            return grounded
        return json.dumps({"extrait": "", "sources": [], "reponse": ""})

    ollama.replies = [reply]

    assert run(questions_path, output, "--lot", "dev", "--mesurer-controle") == 0

    data = json.loads((output / "dev.json").read_text(encoding="utf-8"))
    first, second = data["questions"]
    assert first["statut"] == "reponse" and first["controle_repond"] is False
    assert first["temps_controle_s"] >= 0
    assert "controle_repond" not in second  # seules les réponses sont contrôlées
    assert data["reglage"]["mesure_controle"] is True
    without, with_ = data["metriques"], data["metriques_avec_controle"]
    assert without["abstentions_a_tort"]["nombre"] == 0
    assert with_["abstentions_a_tort"]["nombre"] == 1
    assert with_["abstentions_correctes"]["nombre"] == 1
    report = (output / "dev.md").read_text(encoding="utf-8")
    assert "## Avec le contrôle de pertinence" in report
    assert "| Abstentions à tort (questions avec réponse) | 0 / 1 (0 %) | 1 / 1 (100 %) |" in report
    line = next(l for l in report.splitlines() if l.startswith("| BIB1 |"))
    assert "| hors sujet |  |" in line
    assert config.RELEVANCE_CHECK is False


def test_with_check_turns_rejected_answers_into_abstentions():
    rows = [
        row(statut=evaluate.ANSWER, controle_repond=False, temps_s=10.0, temps_controle_s=2.0,
            reponse="Hors sujet."),
        row(statut=evaluate.ANSWER, controle_repond=True, temps_s=10.0, temps_controle_s=3.0),
        row(statut=evaluate.ABSTENTION, temps_s=8.0),
        row(statut=evaluate.ANSWER, controle_repond=None, erreur_controle="panne",
            temps_s=9.0, temps_controle_s=1.0, erreur=None),
    ]

    checked = evaluate.with_check(rows)

    assert [r["statut"] for r in checked] == ["abstention", "reponse", "abstention", "erreur"]
    assert checked[0]["reponse"] == config.INSUFFICIENT_MESSAGE
    assert checked[0]["references_valides"] is None
    assert [r["temps_s"] for r in checked] == [12.0, 13.0, 8.0, 10.0]
    assert rows[0]["statut"] == evaluate.ANSWER  # les lignes d'origine restent intactes
