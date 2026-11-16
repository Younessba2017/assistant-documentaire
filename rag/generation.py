"""Génération de la réponse par le modèle de langage, puis contrôle des sources."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Sequence

from rag import config
from rag.chunking import Chunk


class GenerationError(Exception):
    """Échec technique de la génération : service injoignable, modèle absent
    ou sortie inexploitable. À ne pas confondre avec une réponse d'abstention,
    qui signale seulement que les passages ne suffisent pas."""


@dataclass(frozen=True)
class Answer:
    """Réponse contrôlée. `sources` contient les passages cités, tous issus
    des passages transmis au modèle. `attempts` est le nombre de générations
    effectuées (0 si le modèle n'a pas été sollicité)."""

    text: str
    sources: tuple[Chunk, ...]
    sufficient: bool
    attempts: int


class OllamaClient:
    """Appelle l'API native d'Ollama (`/api/chat`) sur la machine locale."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ):
        self.base_url = (base_url or config.OLLAMA_URL).rstrip("/")
        self.model = model or config.LLM_MODEL
        self.timeout = timeout or config.LLM_TIMEOUT_SECONDS
        # Le service est local : aucun proxy ne doit s'interposer.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def chat(self, messages: Sequence[dict], response_format: dict) -> str:
        """Envoie la conversation et renvoie le texte produit par le modèle."""
        body = self._post(
            {
                "model": self.model,
                "messages": list(messages),
                "stream": False,
                "format": response_format,
                "options": {
                    "num_ctx": config.LLM_NUM_CTX,
                    "temperature": config.LLM_TEMPERATURE,
                    "num_predict": config.LLM_MAX_OUTPUT_TOKENS,
                },
            }
        )
        try:
            return body["message"]["content"]
        except (KeyError, TypeError) as error:
            raise GenerationError("La réponse d'Ollama ne contient aucun message.") from error

    def _post(self, payload: dict) -> dict:
        """Envoie la requête à `/api/chat` et renvoie le corps JSON de la réponse."""
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            raise GenerationError(
                f"Ollama a refusé la requête (HTTP {error.code}) : {_error_detail(error)}"
            ) from error
        except OSError as error:  # connexion refusée, délai dépassé…
            raise GenerationError(
                f"Le service Ollama est injoignable à l'adresse {self.base_url}. "
                "Vérifiez qu'il est démarré."
            ) from error
        except ValueError as error:
            raise GenerationError("La réponse d'Ollama n'est pas du JSON valide.") from error


def generate_answer(question: str, chunks: Sequence[Chunk], client=None) -> Answer:
    """Rédige une réponse à partir des seuls passages `chunks`.

    Les passages sont présentés au modèle sous des étiquettes locales à la
    question (S1, S2…), reconverties ici vers les passages d'origine. Après
    chaque génération, les étiquettes citées sont comparées aux passages
    transmis. Une référence invalide (ou une réponse sans aucune source)
    déclenche une nouvelle génération, dans la limite fixée en configuration ;
    si le défaut persiste, le message d'insuffisance est renvoyé.

    `client` doit exposer `chat(messages, response_format)` ; par défaut, le
    service Ollama configuré est utilisé. Lève `GenerationError` en cas
    d'échec technique.
    """
    if not question.strip():
        raise ValueError("La question est vide.")
    if not chunks:
        return _insufficient(attempts=0)
    if client is None:
        client = OllamaClient()

    labelled = label_chunks(chunks)
    schema = answer_schema(list(labelled))
    messages = build_messages(question, chunks)
    attempts = config.LLM_MAX_REGENERATIONS + 1
    malformed: _MalformedOutput | None = None

    for attempt in range(1, attempts + 1):
        raw = client.chat(messages, schema)
        try:
            text, labels, sufficient = _parse(raw)
        except _MalformedOutput as error:
            malformed = error
            correction = (
                f"Ta sortie est inexploitable ({error}). Réponds de nouveau en "
                "respectant exactement le format JSON demandé."
            )
        else:
            malformed = None
            if not sufficient:
                return _insufficient(attempts=attempt)
            correction = _citation_problem(labels, labelled)
            if correction is None:
                sources = tuple(labelled[label] for label in labels)
                return Answer(text=text, sources=sources, sufficient=True, attempts=attempt)
        messages = messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": correction},
        ]

    if malformed is not None:
        raise GenerationError(f"La sortie du modèle est inexploitable : {malformed}.")
    return _insufficient(attempts=attempts)


def label_chunks(chunks: Sequence[Chunk]) -> dict[str, Chunk]:
    """Associe à chaque passage transmis une étiquette S1, S2… dans l'ordre.

    Cette numérotation est locale à une question. Elle évite que le modèle
    confonde l'identifiant d'un passage avec un numéro présent dans le texte,
    par exemple un renvoi bibliographique « [2] ».
    """
    return {f"S{rank}": chunk for rank, chunk in enumerate(chunks, start=1)}


def answer_schema(labels: Sequence[str]) -> dict:
    """Forme imposée à la sortie du modèle (sortie structurée d'Ollama).
    Le champ `sources` ne peut contenir que les étiquettes des passages
    transmis."""
    return {
        "type": "object",
        "properties": {
            "reponse": {"type": "string"},
            "sources": {
                "type": "array",
                "items": {"type": "string", "enum": list(labels)},
            },
            "suffisant": {"type": "boolean"},
        },
        "required": ["reponse", "sources", "suffisant"],
    }


def build_messages(question: str, chunks: Sequence[Chunk]) -> list[dict]:
    """Construit la conversation : la consigne, puis les passages étiquetés
    et la question."""
    passages = "\n\n".join(
        f'<passage id="{label}">\n{chunk.text}\n</passage>'
        for label, chunk in label_chunks(chunks).items()
    )
    return [
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": f"{passages}\n\nQuestion : {question.strip()}"},
    ]


class _MalformedOutput(Exception):
    """La sortie du modèle ne respecte pas le format attendu."""


def _parse(raw: str) -> tuple[str, list[str], bool]:
    """Lit la sortie JSON du modèle : (réponse, étiquettes citées sans
    doublon et dans l'ordre, drapeau de suffisance)."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        raise _MalformedOutput("JSON invalide") from None
    if not isinstance(data, dict):
        raise _MalformedOutput("un objet JSON est attendu")

    text = data.get("reponse")
    labels = data.get("sources")
    sufficient = data.get("suffisant")
    if not isinstance(sufficient, bool):
        raise _MalformedOutput("le champ « suffisant » doit être un booléen")
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise _MalformedOutput("le champ « sources » doit être une liste d'identifiants")
    if not isinstance(text, str) or (sufficient and not text.strip()):
        raise _MalformedOutput("le champ « reponse » doit être un texte non vide")
    return text.strip(), list(dict.fromkeys(labels)), sufficient


def _citation_problem(labels: Sequence[str], labelled: dict[str, Chunk]) -> str | None:
    """Renvoie la correction à demander au modèle si les références ne sont
    pas recevables, ou None si elles le sont."""
    valid = ", ".join(labelled)
    unknown = [label for label in labels if label not in labelled]
    if unknown:
        return (
            f"Ces identifiants ne correspondent à aucun passage fourni : "
            f"{', '.join(unknown)}. Identifiants valides : {valid}. Réponds de "
            "nouveau, ou mets « suffisant » à false si les passages ne suffisent pas."
        )
    if not labels:
        return (
            "Ta réponse ne cite aucun passage. Indique dans « sources » les "
            f"identifiants qui la justifient, parmi : {valid}, ou mets "
            "« suffisant » à false si les passages ne suffisent pas."
        )
    return None


def _insufficient(attempts: int) -> Answer:
    return Answer(
        text=config.INSUFFICIENT_MESSAGE, sources=(), sufficient=False, attempts=attempts
    )


def _error_detail(error: urllib.error.HTTPError) -> str:
    """Extrait le message d'erreur renvoyé par Ollama, s'il y en a un."""
    try:
        return str(json.loads(error.read().decode("utf-8"))["error"])
    except Exception:
        return error.reason or "erreur inconnue"
