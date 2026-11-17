import io
import json
import socket
import zlib
from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app
from rag import config
from rag.chunking import Chunk, load_tokenizer
from rag.embedding import Embedder
from rag.extraction import NoTextError
from rag.index import PassageIndex
from tests.conftest import build_pdf

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

LIBRARY = "La bibliothèque est ouverte du lundi au samedi, de huit heures à vingt heures."
PAGES = [
    f"Chapitre 1\n{LIBRARY}",
    "Chapitre 2\nLe contrat de location prend fin à l'échéance du bail.",
]
QUESTION = "À quelle heure ferme la bibliothèque ?"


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


@pytest.fixture(autouse=True)
def tokenizer_available():
    try:
        load_tokenizer()
    except Exception as error:
        pytest.skip(f"Tokenizer {config.EMBEDDING_MODEL} indisponible : {error}")


@pytest.fixture
def model_loads(monkeypatch):
    """Remplace le modèle d'embeddings par un faux et compte ses chargements."""
    loads = []

    def fake_load_model(*args, **kwargs):
        loads.append(1)
        return FakeModel()

    monkeypatch.setattr("rag.embedding.load_model", fake_load_model)
    st.cache_resource.clear()
    yield loads
    st.cache_resource.clear()


@pytest.fixture
def ollama(fake_ollama, monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_URL", fake_ollama.url)
    return fake_ollama


def grounded_reply(payload: dict) -> str:
    """Faux modèle de langage : recopie une phrase du document et cite S1."""
    return json.dumps(
        {
            "extrait": "la bibliothèque est ouverte du lundi au samedi, de huit heures à vingt heures",
            "sources": ["S1"],
            "reponse": "Elle ferme à vingt heures.",
        }
    )


def start() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=60).run()


def upload(at: AppTest, content: bytes, name: str = "guide.pdf") -> AppTest:
    return at.file_uploader[0].upload(name, content, "application/pdf").run()


def ready(pages=PAGES, name="guide.pdf") -> AppTest:
    """Application avec un document importé et préparé."""
    at = upload(start(), build_pdf(pages), name)
    assert not at.exception
    assert "index" in at.session_state
    return at


def ask(at: AppTest, question: str = QUESTION) -> AppTest:
    return at.chat_input[0].set_value(question).run()


def texts(elements) -> str:
    return "\n".join(str(element.value) for element in elements)


# --- Fonctions de l'interface -----------------------------------------------


def test_markdown_in_document_text_is_neutralised():
    assert app.plain("# Titre *gras* [lien](x) $1") == r"\# Titre \*gras\* \[lien\]\(x\) \$1"
    assert app.plain("Texte simple") == "Texte simple"


def test_preparation_reports_each_step_in_order():
    reports = []

    index, page_count = app.prepare_document(
        io.BytesIO(build_pdf(PAGES)),
        lambda: Embedder(FakeModel()),
        lambda value, label: reports.append((value, label)),
    )

    assert page_count == 2
    assert len(index) == 1
    values = [value for value, _ in reports]
    assert values == sorted(values) and values[0] > 0 and values[-1] == 1.0
    assert [label.split()[0] for _, label in reports] == [
        "Lecture", "Découpage", "Chargement", "Indexation", "Document",
    ]


def test_preparation_does_not_load_the_model_for_an_unusable_pdf():
    loaded = []

    with pytest.raises(NoTextError):
        app.prepare_document(
            io.BytesIO(build_pdf(["", ""])), lambda: loaded.append(1), lambda *_: None
        )

    assert loaded == []


def test_ollama_failure_is_an_error_exchange_not_an_abstention(monkeypatch):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    monkeypatch.setattr(config, "OLLAMA_URL", f"http://127.0.0.1:{free_port}")
    chunk = Chunk(id=0, text=LIBRARY, pages=(1,), token_count=20)
    index = PassageIndex([chunk], embedder=Embedder(FakeModel()))

    exchange = app.answer_question(index, QUESTION)

    assert exchange.kind == app.ERROR
    assert "injoignable" in exchange.text
    assert exchange.text != config.INSUFFICIENT_MESSAGE
    assert exchange.seconds is None


# --- Import -----------------------------------------------------------------


def test_app_starts_on_the_import_step():
    at = start()

    assert not at.exception
    assert at.title[0].value == "Assistant documentaire"
    assert [header.value for header in at.subheader] == ["1. Importer un document"]
    assert len(at.file_uploader) == 1
    assert at.file_uploader[0].allowed_type == [".pdf"]
    assert len(at.chat_input) == 0


def test_unreadable_file_shows_a_clear_message(model_loads):
    at = upload(start(), b"ceci n'est pas un PDF")

    assert not at.exception
    assert "illisible" in at.error[0].value
    assert "index" not in at.session_state
    assert len(at.chat_input) == 0


def test_pdf_without_text_shows_a_clear_message(model_loads):
    at = upload(start(), build_pdf(["", ""]))

    assert not at.exception
    assert "Aucun texte exploitable" in at.error[0].value
    assert "index" not in at.session_state


def test_protected_pdf_shows_a_clear_message(model_loads):
    protected = build_pdf(["secret"], user_password="motdepasse", owner_password="proprio")

    at = upload(start(), protected)

    assert not at.exception
    assert "mot de passe" in at.error[0].value
    assert "index" not in at.session_state


def test_unusable_file_does_not_load_the_embedding_model(model_loads):
    upload(start(), b"ceci n'est pas un PDF")

    assert model_loads == []


# --- Préparation ------------------------------------------------------------


def test_valid_pdf_is_prepared_and_opens_the_conversation(model_loads):
    at = ready()

    assert at.session_state["document_name"] == "guide.pdf"
    assert at.session_state["page_count"] == 2
    assert len(at.session_state["index"]) == 1
    assert at.session_state["exchanges"] == []
    assert [header.value for header in at.main.subheader] == ["3. Interroger le document"]
    assert [header.value for header in at.sidebar.subheader] == ["Document actif"]
    assert len(at.chat_input) == 1
    assert len(at.file_uploader) == 0
    assert "prêt" in at.info[0].value


def test_sidebar_names_the_active_document(model_loads):
    at = ready(name="rapport annuel.pdf")

    sidebar = texts(at.sidebar.markdown) + texts(at.sidebar.caption)
    assert "rapport annuel" in sidebar
    assert "2 pages · 1 passages indexés" in sidebar


def test_embedding_model_is_loaded_only_once(model_loads):
    at = ready()
    at = at.sidebar.button[0].click().run()
    at = upload(at, build_pdf(PAGES), "second.pdf")

    assert at.session_state["document_name"] == "second.pdf"
    assert model_loads == [1]


# --- Conversation -----------------------------------------------------------


def test_answer_shows_question_answer_verified_excerpt_and_pages(model_loads, ollama):
    ollama.replies = [grounded_reply]

    at = ask(ready())

    assert not at.exception
    shown = texts(at.markdown)
    assert app.plain(QUESTION) in shown
    assert app.plain("Elle ferme à vingt heures.") in shown
    assert "**Extrait vérifié dans le document**" in shown
    assert f"> « {app.plain(LIBRARY)} »" in shown
    assert [expander.label for expander in at.expander] == [
        "Source 1 · pages 1, 2 — voir le passage complet"
    ]
    assert any(caption.value.startswith("Temps de réponse : ") for caption in at.caption)
    assert len(at.warning) == 0 and len(at.error) == 0


def test_retrieved_passages_and_question_are_sent_to_ollama(model_loads, ollama):
    ollama.replies = [grounded_reply]

    ask(ready())

    user = ollama.requests[0]["messages"][1]["content"]
    assert LIBRARY in user
    assert user.rstrip().endswith(f"Question : {QUESTION}")


def test_abstention_shows_the_insufficiency_message_without_excerpt(model_loads, ollama):
    ollama.replies = [json.dumps({"extrait": "", "sources": [], "reponse": ""})]

    at = ask(ready(), "Quel est le prix du billet de train ?")

    assert not at.exception
    assert [warning.value for warning in at.warning] == [config.INSUFFICIENT_MESSAGE]
    assert "Extrait vérifié" not in texts(at.markdown)
    assert len(at.expander) == 0
    assert len(at.error) == 0


def test_invented_excerpt_is_never_displayed(model_loads, ollama):
    ollama.replies = [
        json.dumps(
            {
                "extrait": "La bibliothèque reste ouverte toute la nuit pendant les examens.",
                "sources": ["S1"],
                "reponse": "Elle ne ferme jamais.",
            }
        )
    ]

    at = ask(ready())

    assert [warning.value for warning in at.warning] == [config.INSUFFICIENT_MESSAGE]
    shown = texts(at.markdown)
    assert "toute la nuit" not in shown and "ne ferme jamais" not in shown


def test_unverifiable_excerpt_with_empty_answer_shows_the_insufficiency_message(
    model_loads, ollama
):
    ollama.replies = [
        json.dumps({"extrait": "Extrait non fourni", "sources": ["S1"], "reponse": ""})
    ]

    at = ask(ready(), "Quel est le budget financier du projet ?")

    assert not at.exception
    assert [warning.value for warning in at.warning] == [config.INSUFFICIENT_MESSAGE]
    assert len(at.error) == 0
    assert len(ollama.requests) == 1


def test_unreachable_ollama_shows_a_different_message(model_loads, monkeypatch):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    monkeypatch.setattr(config, "OLLAMA_URL", f"http://127.0.0.1:{free_port}")

    at = ask(ready())

    assert not at.exception
    assert len(at.warning) == 0
    message = at.error[0].value
    assert message.startswith("Erreur technique : ")
    assert "injoignable" in message
    assert config.INSUFFICIENT_MESSAGE not in message


def test_ollama_error_is_reported_as_technical(model_loads, ollama):
    ollama.replies = [(500, {"error": "panne interne"})]

    at = ask(ready())

    assert "panne interne" in at.error[0].value
    assert len(at.warning) == 0


# --- Historique -------------------------------------------------------------


def test_history_keeps_every_exchange_of_the_session(model_loads, ollama):
    ollama.replies = [grounded_reply, json.dumps({"extrait": "", "sources": [], "reponse": ""})]

    at = ask(ready(), QUESTION)
    at = ask(at, "Quel est le prix du billet de train ?")

    exchanges = at.session_state["exchanges"]
    assert [exchange.question for exchange in exchanges] == [
        QUESTION, "Quel est le prix du billet de train ?",
    ]
    assert [exchange.kind for exchange in exchanges] == [app.ANSWER, app.INSUFFICIENT]
    shown = texts(at.markdown)
    assert app.plain(QUESTION) in shown
    assert app.plain("Elle ferme à vingt heures.") in shown
    assert app.plain("Quel est le prix du billet de train ?") in shown
    assert [warning.value for warning in at.warning] == [config.INSUFFICIENT_MESSAGE]
    assert len(at.chat_message) == 4


def test_history_survives_a_rerun(model_loads, ollama):
    ollama.replies = [grounded_reply]
    at = ask(ready())

    at = at.run()

    assert len(at.session_state["exchanges"]) == 1
    assert app.plain("Elle ferme à vingt heures.") in texts(at.markdown)
    assert len(ollama.requests) == 1


def test_technical_error_is_kept_in_the_history(model_loads, ollama):
    ollama.replies = [(500, {"error": "panne interne"}), grounded_reply]

    at = ask(ready())
    at = ask(at)

    assert [exchange.kind for exchange in at.session_state["exchanges"]] == [app.ERROR, app.ANSWER]
    assert len(at.error) == 1


# --- Nouveau document -------------------------------------------------------


def test_new_document_clears_index_exchanges_and_uploaded_file(model_loads, ollama):
    ollama.replies = [grounded_reply]
    at = ask(ready())
    assert len(at.session_state["exchanges"]) == 1

    at = at.sidebar.button[0].click().run()

    assert not at.exception
    assert len(at.sidebar.button) == 0
    for key in ("index", "document_name", "page_count", "exchanges"):
        assert key not in at.session_state
    assert [header.value for header in at.subheader] == ["1. Importer un document"]
    assert len(at.file_uploader) == 1
    assert not at.file_uploader[0].value
    assert len(at.chat_input) == 0
    assert app.plain("Elle ferme à vingt heures.") not in texts(at.markdown)


def test_button_is_labelled_nouveau_document(model_loads):
    at = ready()

    assert [button.label for button in at.sidebar.button] == ["Nouveau document"]


def test_second_document_starts_with_an_empty_history(model_loads, ollama):
    ollama.replies = [grounded_reply]
    at = ask(ready())

    at = at.sidebar.button[0].click().run()
    at = upload(at, build_pdf(["Autre document\nLe serveur est redémarré chaque nuit."]), "autre.pdf")

    assert at.session_state["document_name"] == "autre.pdf"
    assert at.session_state["page_count"] == 1
    assert at.session_state["exchanges"] == []
    assert len(at.chat_message) == 0
