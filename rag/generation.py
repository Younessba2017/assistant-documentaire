"""Génération de la réponse par le modèle de langage, puis contrôle des sources."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Sequence

from rag import config
from rag.chunking import Chunk
from rag.verification import find_excerpt


class GenerationError(Exception):
    """Échec technique de la génération : service injoignable, modèle absent
    ou sortie inexploitable. À ne pas confondre avec une réponse d'abstention,
    qui signale seulement que les passages ne suffisent pas."""


@dataclass(frozen=True)
class Answer:
    """Réponse contrôlée.

    `excerpt` est la phrase du document qui appuie la réponse, telle qu'elle
    figure dans le passage ; `sources` contient les passages cités où elle a
    été retrouvée. `sufficient` vaut False en cas d'abstention : il est décidé
    par le code, jamais par le modèle. `attempts` est le nombre de générations
    effectuées (0 si le modèle n'a pas été sollicité). `relevance_rejected`
    indique une abstention décidée par le contrôle de pertinence."""

    text: str
    excerpt: str
    sources: tuple[Chunk, ...]
    sufficient: bool
    attempts: int
    relevance_rejected: bool = False


# Forme imposée à la sortie du contrôle de pertinence.
RELEVANCE_SCHEMA = {
    "type": "object",
    "properties": {"repond": {"type": "boolean"}},
    "required": ["repond"],
}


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
    question (S1, S2…), reconverties ici vers les passages d'origine. Le
    modèle doit d'abord recopier la phrase qui répond à la question, puis
    citer son passage, puis répondre.

    L'abstention est décidée ici et non par le modèle : le message
    d'insuffisance est renvoyé si l'extrait est vide ou s'il ne se retrouve
    dans aucun des passages cités. Une étiquette inconnue déclenche une
    nouvelle génération, dans la limite fixée en configuration ; si le défaut
    persiste, le message d'insuffisance est renvoyé.

    Si le contrôle de pertinence est activé, un second appel court demande au
    modèle si l'extrait vérifié répond à la question ; sinon, le message
    d'insuffisance est renvoyé.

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

    answer = _generate(question, chunks, client)
    if (
        answer.sufficient
        and config.RELEVANCE_CHECK
        and not check_relevance(question, answer.excerpt, client)
    ):
        return _insufficient(attempts=answer.attempts, relevance_rejected=True)
    return answer


def check_relevance(question: str, excerpt: str, client) -> bool:
    """Demande au modèle si l'extrait répond à la question. Le modèle ne voit
    que la question et l'extrait, pas les passages ni sa propre réponse.
    Lève `GenerationError` si sa sortie est inexploitable."""
    messages = [
        {"role": "system", "content": config.RELEVANCE_PROMPT},
        {"role": "user", "content": f"Question : {question.strip()}\n\nExtrait :\n{excerpt}"},
    ]
    raw = client.chat(messages, RELEVANCE_SCHEMA)
    try:
        verdict = json.loads(raw).get("repond")
    except (TypeError, ValueError, AttributeError):
        verdict = None
    if not isinstance(verdict, bool):
        raise GenerationError("La sortie du contrôle de pertinence est inexploitable.")
    return verdict


def _generate(question: str, chunks: Sequence[Chunk], client) -> Answer:
    """Génération et contrôle de l'extrait, avec régénération éventuelle."""
    labelled = label_chunks(chunks)
    schema = answer_schema(list(labelled))
    messages = build_messages(question, chunks)
    attempts = config.LLM_MAX_REGENERATIONS + 1
    malformed: _MalformedOutput | None = None

    for attempt in range(1, attempts + 1):
        raw = client.chat(messages, schema)
        try:
            excerpt, labels, text = _parse(raw)
            if not excerpt:
                return _insufficient(attempts=attempt)
            correction = _unknown_labels_problem(labels, labelled)
            if correction is None:
                # L'extrait est vérifié avant tout examen de la réponse : s'il
                # est introuvable, c'est une abstention, quelle que soit la réponse.
                return _checked_answer(excerpt, labels, text, labelled, attempt)
            malformed = None
        except _MalformedOutput as error:
            malformed = error
            correction = (
                f"Ta sortie est inexploitable ({error}). Réponds de nouveau en "
                "respectant exactement le format JSON demandé."
            )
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

    L'ordre des champs compte : le modèle recopie d'abord l'extrait, cite
    ensuite son passage, et ne rédige la réponse qu'à la fin. Le champ
    `sources` ne peut contenir que les étiquettes des passages transmis.
    """
    return {
        "type": "object",
        "properties": {
            "extrait": {"type": "string"},
            "sources": {
                "type": "array",
                "items": {"type": "string", "enum": list(labels)},
            },
            "reponse": {"type": "string"},
        },
        "required": ["extrait", "sources", "reponse"],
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


def _parse(raw: str) -> tuple[str, list[str], str]:
    """Lit la sortie JSON du modèle : (extrait, étiquettes citées sans
    doublon et dans l'ordre, réponse). Un extrait vide est admis : c'est la
    façon pour le modèle de signaler qu'aucune phrase ne répond. Une réponse
    vide l'est aussi à ce stade : elle n'est exigée qu'une fois l'extrait
    vérifié."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        raise _MalformedOutput("JSON invalide") from None
    if not isinstance(data, dict):
        raise _MalformedOutput("un objet JSON est attendu")

    excerpt = data.get("extrait")
    labels = data.get("sources")
    text = data.get("reponse")
    if not isinstance(excerpt, str):
        raise _MalformedOutput("le champ « extrait » doit être un texte")
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise _MalformedOutput("le champ « sources » doit être une liste d'identifiants")
    if not isinstance(text, str):
        raise _MalformedOutput("le champ « reponse » doit être un texte")
    return excerpt.strip(), list(dict.fromkeys(labels)), text.strip()


def _unknown_labels_problem(labels: Sequence[str], labelled: dict[str, Chunk]) -> str | None:
    """Renvoie la correction à demander au modèle s'il cite une étiquette qui
    ne correspond à aucun passage transmis, ou None sinon."""
    unknown = [label for label in labels if label not in labelled]
    if not unknown:
        return None
    return (
        f"Ces identifiants ne correspondent à aucun passage fourni : "
        f"{', '.join(unknown)}. Identifiants valides : {', '.join(labelled)}. "
        "Réponds de nouveau, ou laisse « extrait » vide si aucune phrase ne répond."
    )


def _checked_answer(
    excerpt: str, labels: Sequence[str], text: str, labelled: dict[str, Chunk], attempt: int
) -> Answer:
    """Garde la réponse seulement si l'extrait se retrouve dans un passage
    cité ; sinon, renvoie le message d'insuffisance, quelle que soit la
    réponse. Seuls les passages cités qui contiennent l'extrait sont conservés
    comme sources. Un extrait vérifié sans réponse est une sortie
    inexploitable."""
    found = [
        (labelled[label], match)
        for label in labels
        if (match := find_excerpt(excerpt, labelled[label].text)) is not None
    ]
    if not found:
        return _insufficient(attempts=attempt)
    if not text:
        raise _MalformedOutput("le champ « reponse » est vide alors qu'un extrait est cité")
    return Answer(
        text=text,
        excerpt=found[0][1],
        sources=tuple(chunk for chunk, _ in found),
        sufficient=True,
        attempts=attempt,
    )


def _insufficient(attempts: int, relevance_rejected: bool = False) -> Answer:
    return Answer(
        text=config.INSUFFICIENT_MESSAGE,
        excerpt="",
        sources=(),
        sufficient=False,
        attempts=attempts,
        relevance_rejected=relevance_rejected,
    )


def _error_detail(error: urllib.error.HTTPError) -> str:
    """Extrait le message d'erreur renvoyé par Ollama, s'il y en a un."""
    try:
        return str(json.loads(error.read().decode("utf-8"))["error"])
    except Exception:
        return error.reason or "erreur inconnue"
