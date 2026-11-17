import re
from types import SimpleNamespace

import pytest

from rag import config
from rag.chunking import Chunk, chunk_pages, load_tokenizer
from rag.extraction import Page, extract_pages


class WordTokenizer:
    """Tokenizer de test : un token par mot. Il rend les fenêtres prévisibles
    et permet de vérifier la logique de découpage au token près."""

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(offsets=[m.span() for m in re.finditer(r"\S+", text)])


def words(prefix: str, count: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(count))


def chunk_words(pages, **options) -> list[Chunk]:
    return chunk_pages(pages, tokenizer=WordTokenizer(), **options)


# --- Logique de découpage (tokenizer de test) ------------------------------


def test_no_pages_gives_no_chunks():
    assert chunk_words([]) == []


def test_pages_without_text_give_no_chunks():
    assert chunk_words([Page(1, ""), Page(2, "   \n ")]) == []


def test_short_document_fits_in_a_single_chunk():
    chunks = chunk_words([Page(1, words("m", 12))], chunk_size=350, overlap=50)

    assert chunks == [Chunk(id=0, text=words("m", 12), pages=(1,), token_count=12)]


def test_document_of_exactly_chunk_size_is_not_split():
    chunks = chunk_words([Page(1, words("m", 10))], chunk_size=10, overlap=3)

    assert len(chunks) == 1
    assert chunks[0].token_count == 10


def test_one_extra_token_opens_a_second_chunk():
    chunks = chunk_words([Page(1, words("m", 11))], chunk_size=10, overlap=3, snap_window=0)

    assert [chunk.text.split() for chunk in chunks] == [
        [f"m{i}" for i in range(0, 10)],
        [f"m{i}" for i in range(7, 11)],
    ]


def test_regular_windows_with_exact_overlap():
    chunks = chunk_words([Page(1, words("m", 25))], chunk_size=10, overlap=3, snap_window=0)

    spans = [(chunk.text.split()[0], chunk.text.split()[-1]) for chunk in chunks]
    assert spans == [("m0", "m9"), ("m7", "m16"), ("m14", "m23"), ("m21", "m24")]
    assert [chunk.token_count for chunk in chunks] == [10, 10, 10, 4]
    for previous, following in zip(chunks, chunks[1:]):
        assert previous.text.split()[-3:] == following.text.split()[:3]


def test_default_parameters_are_200_tokens_with_30_overlap():
    chunks = chunk_words([Page(1, words("m", 1000))], snap_window=0)

    assert (config.CHUNK_SIZE, config.CHUNK_OVERLAP) == (200, 30)
    assert [chunk.token_count for chunk in chunks] == [200, 200, 200, 200, 200, 150]
    assert chunks[1].text.split()[0] == "m170"
    assert chunks[2].text.split()[0] == "m340"


def test_size_and_overlap_follow_the_configuration(monkeypatch):
    monkeypatch.setattr(config, "CHUNK_SIZE", 200)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 30)
    monkeypatch.setattr(config, "CHUNK_SNAP_WINDOW", 0)

    chunks = chunk_words([Page(1, words("m", 500))])

    assert [chunk.token_count for chunk in chunks] == [200, 200, 160]
    assert chunks[1].text.split()[0] == "m170"


def test_explicit_arguments_take_precedence_over_the_configuration(monkeypatch):
    monkeypatch.setattr(config, "CHUNK_SIZE", 200)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 30)

    chunks = chunk_words([Page(1, words("m", 25))], chunk_size=10, overlap=3, snap_window=0)

    assert [chunk.token_count for chunk in chunks] == [10, 10, 10, 4]


def test_ids_are_sequential_from_zero():
    chunks = chunk_words([Page(1, words("m", 60))], chunk_size=10, overlap=2)

    assert [chunk.id for chunk in chunks] == list(range(len(chunks)))


def test_no_word_is_lost_and_no_chunk_exceeds_the_limit():
    text = ". ".join(words(f"p{n}_", 13) for n in range(40))
    pages = [Page(1, text[:900]), Page(2, text[900:])]
    expected = set(" ".join(page.text for page in pages).split())

    chunks = chunk_words(pages, chunk_size=30, overlap=5, snap_window=8)

    assert {word for chunk in chunks for word in chunk.text.split()} == expected
    assert all(chunk.token_count <= 30 for chunk in chunks)


# --- Rattachement aux pages -------------------------------------------------


def test_each_chunk_lists_the_pages_it_comes_from():
    pages = [Page(1, words("a", 6)), Page(2, words("b", 6)), Page(3, words("c", 6))]

    chunks = chunk_words(pages, chunk_size=10, overlap=2, snap_window=0)

    assert [chunk.pages for chunk in chunks] == [(1, 2), (2, 3)]
    assert chunks[0].text.split() == [f"a{i}" for i in range(6)] + [f"b{i}" for i in range(4)]


def test_chunk_inside_one_page_lists_only_that_page():
    pages = [Page(1, words("a", 10)), Page(2, words("b", 10))]

    chunks = chunk_words(pages, chunk_size=10, overlap=0, snap_window=0)

    assert [chunk.pages for chunk in chunks] == [(1,), (2,)]


def test_file_page_numbers_are_kept_when_a_page_is_empty():
    pages = [Page(1, words("a", 3)), Page(2, ""), Page(3, words("c", 3))]

    chunks = chunk_words(pages, chunk_size=10, overlap=2)

    assert len(chunks) == 1
    assert chunks[0].pages == (1, 3)


def test_page_numbers_are_taken_from_the_pages_not_from_their_position():
    pages = [Page(7, words("a", 5)), Page(8, words("b", 5))]

    chunks = chunk_words(pages, chunk_size=20, overlap=2)

    assert chunks[0].pages == (7, 8)


# --- Ajustement des coupes --------------------------------------------------


def test_cut_moves_back_to_the_end_of_a_sentence():
    text = "a1 a2 a3 a4 a5 a6. b1 b2 b3 b4 b5 b6 b7 b8"

    chunks = chunk_words([Page(1, text)], chunk_size=8, overlap=2, snap_window=3)

    assert chunks[0].text == "a1 a2 a3 a4 a5 a6."


def test_end_of_paragraph_is_preferred_to_end_of_sentence():
    text = "p1 p2 p3 p4 p5. p6 p7\n\nq1 q2 q3 q4 q5 q6 q7 q8"

    chunks = chunk_words([Page(1, text)], chunk_size=10, overlap=2, snap_window=5)

    assert chunks[0].text == "p1 p2 p3 p4 p5. p6 p7"


def test_page_break_counts_as_a_paragraph_break():
    pages = [Page(1, "a1 a2 a3 a4 a5 a6 a7"), Page(2, words("b", 10))]

    chunks = chunk_words(pages, chunk_size=10, overlap=2, snap_window=5)

    assert chunks[0].text == "a1 a2 a3 a4 a5 a6 a7"
    assert chunks[0].pages == (1,)


def test_cut_stays_at_the_limit_when_no_better_boundary_is_in_reach():
    text = "a1 a2. " + words("b", 20)

    chunks = chunk_words([Page(1, text)], chunk_size=10, overlap=2, snap_window=3)

    assert chunks[0].token_count == 10


# --- Paramètres invalides ---------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        {"chunk_size": 0},
        {"chunk_size": 10, "overlap": 10},
        {"chunk_size": 10, "overlap": -1},
        {"chunk_size": 10, "overlap": 2, "snap_window": -1},
    ],
)
def test_invalid_parameters_are_rejected(options):
    with pytest.raises(ValueError):
        chunk_words([Page(1, words("m", 30))], **options)


def test_oversized_snap_window_still_terminates():
    chunks = chunk_words(
        [Page(1, ". ".join(words(f"s{n}_", 2) for n in range(30)))],
        chunk_size=10,
        overlap=8,
        snap_window=500,
    )

    assert chunks
    assert all(1 <= chunk.token_count <= 10 for chunk in chunks)


# --- Tokenizer E5 réel ------------------------------------------------------

SENTENCES = [
    "L'application permet d'importer un document PDF et de l'interroger en langage naturel.",
    "Chaque réponse est accompagnée des passages qui la justifient, avec leur numéro de page.",
    "La recherche sémantique retrouve des extraits proches du sens de la question posée.",
    "Lorsque les preuves sont insuffisantes, le système l'indique au lieu d'inventer une réponse.",
    "Le découpage conserve un léger chevauchement afin de préserver le contexte aux frontières.",
    "Les paramètres restent configurables pour faciliter les corrections et les évolutions.",
]


def french_page(page_number: int, sentence_count: int) -> str:
    lines = []
    for i in range(sentence_count):
        sentence = SENTENCES[i % len(SENTENCES)]
        lines.append(f"Page {page_number}, point {i + 1}. {sentence}")
        if i % 5 == 4:
            lines.append("")
    return "\n".join(lines)


@pytest.fixture(scope="module")
def e5():
    try:
        return load_tokenizer()
    except Exception as error:  # modèle absent du cache et réseau indisponible
        pytest.skip(f"Tokenizer {config.EMBEDDING_MODEL} indisponible : {error}")


@pytest.fixture(scope="module")
def french_pages():
    return [Page(number, french_page(number, 30)) for number in range(1, 6)]


def count_tokens(tokenizer, text: str, special: bool = False) -> int:
    return len(tokenizer.encode(text, add_special_tokens=special).ids)


def test_e5_tokenizer_neither_truncates_nor_pads(e5):
    assert e5.truncation is None
    assert e5.padding is None
    assert count_tokens(e5, "mot " * 2000) >= 2000


def test_e5_chunks_respect_the_configured_token_limit(e5, french_pages):
    chunks = chunk_pages(french_pages)

    assert len(chunks) > 5
    for chunk in chunks:
        assert chunk.token_count <= config.CHUNK_SIZE
        assert count_tokens(e5, chunk.text) <= config.CHUNK_SIZE


def test_e5_token_count_matches_the_tokenizer(e5, french_pages):
    for chunk in chunk_pages(french_pages):
        assert chunk.token_count == count_tokens(e5, chunk.text)


def test_e5_chunks_are_not_needlessly_small(e5, french_pages):
    chunks = chunk_pages(french_pages)

    for chunk in chunks[:-1]:
        assert chunk.token_count >= config.CHUNK_SIZE - config.CHUNK_SNAP_WINDOW


def test_e5_input_with_prefix_and_special_tokens_fits_the_model(e5, french_pages):
    for chunk in chunk_pages(french_pages):
        total = count_tokens(e5, config.PASSAGE_PREFIX + chunk.text, special=True)
        assert total <= config.EMBEDDING_MAX_TOKENS


def test_e5_consecutive_chunks_overlap_by_about_50_tokens(e5, french_pages):
    text = "\n\n".join(page.text.strip() for page in french_pages)
    chunks = chunk_pages(french_pages)

    positions = [text.index(chunk.text) for chunk in chunks]
    for (previous, start), (following, next_start) in zip(
        zip(chunks, positions), zip(chunks[1:], positions[1:])
    ):
        previous_end = start + len(previous.text)
        assert start < next_start < previous_end
        shared = count_tokens(e5, text[next_start:previous_end])
        assert config.CHUNK_OVERLAP <= shared <= config.CHUNK_OVERLAP + 10


def test_e5_chunks_start_and_end_on_whole_words(e5, french_pages):
    text = "\n\n".join(page.text.strip() for page in french_pages)

    for chunk in chunk_pages(french_pages):
        start = text.index(chunk.text)
        end = start + len(chunk.text)
        assert start == 0 or text[start - 1].isspace()
        assert end == len(text) or text[end].isspace()


def test_e5_chunks_end_on_sentence_boundaries(e5, french_pages):
    chunks = chunk_pages(french_pages)

    assert all(chunk.text.endswith(".") for chunk in chunks)


def test_e5_pages_follow_the_document(e5, french_pages):
    chunks = chunk_pages(french_pages)

    assert {number for chunk in chunks for number in chunk.pages} == {1, 2, 3, 4, 5}
    for chunk in chunks:
        assert list(chunk.pages) == sorted(chunk.pages)
        for number in chunk.pages:
            assert f"Page {number}, point" in chunk.text
        mentioned = {int(n) for n in re.findall(r"Page (\d+), point", chunk.text)}
        assert mentioned <= set(chunk.pages)
    firsts = [chunk.pages[0] for chunk in chunks]
    assert firsts == sorted(firsts)


def test_e5_whole_text_is_covered(e5, french_pages):
    chunks = chunk_pages(french_pages)
    covered = " ".join(chunk.text for chunk in chunks)

    for page in french_pages:
        for line in page.text.split("\n"):
            assert line in covered


# --- Du PDF aux passages ----------------------------------------------------


def test_pdf_to_chunks_keeps_page_numbers(e5, make_pdf):
    path = make_pdf([french_page(number, 12) for number in range(1, 4)])

    chunks = chunk_pages(extract_pages(path))

    assert {number for chunk in chunks for number in chunk.pages} == {1, 2, 3}
    for chunk in chunks:
        assert count_tokens(e5, chunk.text) <= config.CHUNK_SIZE
        mentioned = {int(n) for n in re.findall(r"Page (\d+), point", chunk.text)}
        assert mentioned <= set(chunk.pages)
