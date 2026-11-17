"""Interface de l'assistant documentaire : import d'un PDF, préparation, questions.

Lancement :
    streamlit run app.py

Le service Ollama doit être démarré pour obtenir des réponses.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import BinaryIO, Callable

import streamlit as st

from rag.chunking import Chunk, chunk_pages
from rag.embedding import Embedder, load_model
from rag.extraction import ExtractionError, extract_pages
from rag.generation import GenerationError, generate_answer
from rag.index import PassageIndex
from search import format_pages

# Clés de l'état de session propres au document en cours.
DOCUMENT_KEYS = ("index", "document_name", "page_count", "exchanges")

ANSWER, INSUFFICIENT, ERROR = "answer", "insufficient", "error"


@dataclass(frozen=True)
class Exchange:
    """Une question et ce qui a été affiché en retour."""

    question: str
    kind: str  # ANSWER, INSUFFICIENT ou ERROR
    text: str
    excerpt: str = ""
    sources: tuple[Chunk, ...] = ()
    seconds: float | None = None


@st.cache_resource(show_spinner=False)
def get_embedder() -> Embedder:
    """Modèle d'embeddings, chargé une seule fois pour toutes les sessions."""
    return Embedder(load_model())


def prepare_document(
    file: BinaryIO,
    embedder_factory: Callable[[], Embedder],
    report: Callable[[float, str], None],
) -> tuple[PassageIndex, int]:
    """Extrait, découpe et indexe le PDF. `report(avancement, libellé)` est
    appelé à chaque étape. Renvoie l'index et le nombre de pages."""
    report(0.05, "Lecture du PDF…")
    pages = extract_pages(file)
    report(0.30, "Découpage en passages…")
    chunks = chunk_pages(pages)
    report(0.45, "Chargement du modèle de recherche…")
    embedder = embedder_factory()
    report(0.60, f"Indexation de {len(chunks)} passages…")
    index = PassageIndex(chunks, embedder=embedder)
    report(1.0, "Document prêt.")
    return index, len(pages)


def answer_question(index: PassageIndex, question: str) -> Exchange:
    """Recherche les passages, génère la réponse et la met en forme pour
    l'historique. Une panne du service de génération donne un échange de type
    ERROR, distinct d'une abstention."""
    started = time.perf_counter()
    results = index.search(question)
    try:
        answer = generate_answer(question, [result.chunk for result in results])
    except GenerationError as error:
        return Exchange(question=question, kind=ERROR, text=str(error))
    return Exchange(
        question=question,
        kind=ANSWER if answer.sufficient else INSUFFICIENT,
        text=answer.text,
        excerpt=answer.excerpt,
        sources=answer.sources,
        seconds=time.perf_counter() - started,
    )


def reset_session() -> None:
    """Oublie le document, son index et les échanges. Le fichier importé
    n'est jamais écrit sur le disque : changer la clé du sélecteur suffit à
    le libérer de la mémoire."""
    for key in DOCUMENT_KEYS:
        st.session_state.pop(key, None)
    st.session_state["uploader_version"] = st.session_state.get("uploader_version", 0) + 1


def plain(text: str) -> str:
    """Neutralise la mise en forme Markdown : le texte du document et celui
    du modèle sont affichés tels quels."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>~$<])", r"\\\1", text)


def format_seconds(seconds: float) -> str:
    return f"{seconds:.1f}".replace(".", ",") + " s"


def render_reply(exchange: Exchange) -> None:
    if exchange.kind == ERROR:
        st.error(
            f"Erreur technique : {exchange.text}\n\n"
            "La question n'a pas pu être traitée. Cela ne dit rien du contenu du document."
        )
        return
    if exchange.kind == INSUFFICIENT:
        st.warning(exchange.text)
    else:
        st.markdown(plain(exchange.text))
        st.markdown("**Extrait vérifié dans le document**")
        st.markdown(f"> « {plain(exchange.excerpt)} »")
        for rank, chunk in enumerate(exchange.sources, start=1):
            label = f"Source {rank} · {format_pages(chunk.pages)}"
            with st.expander(f"{label} — voir le passage complet"):
                st.text(chunk.text)
    if exchange.seconds is not None:
        st.caption(f"Temps de réponse : {format_seconds(exchange.seconds)}")


def render_exchange(exchange: Exchange) -> None:
    with st.chat_message("user"):
        st.markdown(plain(exchange.question))
    with st.chat_message("document", avatar="📄"):
        render_reply(exchange)


def render_import() -> None:
    st.subheader("1. Importer un document")
    uploaded = st.file_uploader(
        "Fichier PDF",
        type=["pdf"],
        key=f"uploader-{st.session_state['uploader_version']}",
    )
    st.caption(
        "PDF contenant du texte uniquement (les documents scannés ne sont pas pris en "
        "charge). Le fichier est traité sur cette machine et n'est pas conservé."
    )
    if uploaded is None:
        return

    st.subheader("2. Préparation du document")
    bar = st.progress(0.0, text="Préparation…")
    try:
        index, page_count = prepare_document(
            uploaded, get_embedder, lambda value, label: bar.progress(value, text=label)
        )
    except ExtractionError as error:
        bar.empty()
        st.error(str(error))
        return
    except Exception as error:  # modèle de recherche indisponible, par exemple
        bar.empty()
        st.error(f"La préparation du document a échoué : {error}")
        return

    st.session_state["index"] = index
    st.session_state["document_name"] = uploaded.name
    st.session_state["page_count"] = page_count
    st.session_state["exchanges"] = []
    st.rerun()


def render_conversation() -> None:
    state = st.session_state
    index: PassageIndex = state["index"]

    with st.sidebar:
        st.subheader("Document actif")
        st.markdown(f"**{plain(state['document_name'])}**")
        st.caption(f"{state['page_count']} pages · {len(index)} passages indexés")
        if st.button("Nouveau document", type="primary", width="stretch"):
            reset_session()
            st.rerun()
        st.caption("Efface le document, son index et les échanges de la session.")

    st.subheader("3. Interroger le document")
    if not state["exchanges"]:
        st.info("Le document est prêt. Posez votre première question ci-dessous.")
    for exchange in state["exchanges"]:
        render_exchange(exchange)

    question = st.chat_input("Posez une question sur le document")
    if question and question.strip():
        with st.chat_message("user"):
            st.markdown(plain(question))
        with st.chat_message("document", avatar="📄"):
            with st.spinner("Recherche des passages et rédaction de la réponse…"):
                exchange = answer_question(index, question.strip())
            render_reply(exchange)
        state["exchanges"].append(exchange)


def main() -> None:
    st.set_page_config(page_title="Assistant documentaire", page_icon="📄")
    # Les avertissements internes du lecteur PDF n'aident pas l'utilisateur.
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    st.session_state.setdefault("uploader_version", 0)

    st.title("Assistant documentaire")
    st.caption(
        "Importez un PDF, puis posez vos questions. Chaque réponse est accompagnée "
        "de l'extrait du document qui la justifie."
    )
    if "index" in st.session_state:
        render_conversation()
    else:
        render_import()


if __name__ == "__main__":
    main()
