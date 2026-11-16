"""Outils communs aux tests : PDF de test, modèle réel et faux service Ollama."""

from __future__ import annotations

import http.server
import io
import json
import threading

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def _escape(line: str) -> bytes:
    raw = line.encode("cp1252")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def build_pdf(pages: list[str], user_password: str | None = None,
              owner_password: str | None = None) -> bytes:
    """Construit un PDF dont chaque page contient le texte donné (une ligne
    de texte par ligne de la chaîne). Une chaîne vide donne une page blanche."""
    writer = PdfWriter()
    font = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
                NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
            }
        )
    )
    for text in pages:
        page = writer.add_blank_page(width=595, height=842)
        if not text:
            continue
        commands = [b"BT", b"/F1 11 Tf", b"14 TL", b"56 780 Td"]
        for line in text.split("\n"):
            commands.append(b"(" + _escape(line) + b") Tj T*")
        commands.append(b"ET")
        stream = DecodedStreamObject()
        stream.set_data(b"\n".join(commands))
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
    if user_password is not None:
        writer.encrypt(user_password=user_password, owner_password=owner_password)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.fixture(scope="session")
def real_embedder():
    """Embedder branché sur le vrai modèle E5. Les tests qui en dépendent sont
    ignorés si le modèle n'est ni en cache ni téléchargeable."""
    from rag import config
    from rag.embedding import Embedder, load_model

    try:
        return Embedder(load_model())
    except Exception as error:
        pytest.skip(f"Modèle {config.EMBEDDING_MODEL} indisponible : {error}")


class FakeOllama:
    """Serveur HTTP local qui imite `/api/chat` d'Ollama.

    `replies` est la file des réponses à renvoyer ; chaque élément est soit le
    texte du message produit par le « modèle », soit un couple (code HTTP,
    corps JSON) pour simuler une erreur, soit une fonction recevant la requête
    et renvoyant l'un des deux. La dernière réponse est réutilisée une fois la
    file épuisée. Les requêtes reçues sont conservées dans `requests`.
    """

    def __init__(self):
        self.requests: list[dict] = []
        self.paths: list[str] = []
        self.replies: list = []
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                fake.paths.append(self.path)
                fake.requests.append(payload)
                status, body = fake._next_reply(payload)
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()

    def _next_reply(self, payload: dict) -> tuple[int, dict]:
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(reply):
            reply = reply(payload)
        if isinstance(reply, tuple):
            return reply
        return 200, {
            "model": payload.get("model"),
            "message": {"role": "assistant", "content": reply},
            "done": True,
        }

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def fake_ollama():
    server = FakeOllama()
    yield server
    server.close()


@pytest.fixture
def make_pdf(tmp_path):
    """Écrit un PDF de test sur disque et renvoie son chemin."""

    def _make(pages: list[str], name: str = "document.pdf", **options):
        path = tmp_path / name
        path.write_bytes(build_pdf(pages, **options))
        return path

    return _make
