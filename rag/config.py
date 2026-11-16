"""Paramètres du pipeline, regroupés ici pour rester faciles à ajuster."""

# Modèle d'embeddings : son tokenizer sert à compter les tokens des passages.
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_MAX_TOKENS = 512
# Préfixes attendus par E5 : un pour les extraits indexés, un pour les questions.
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "

# Découpage en passages (valeurs exprimées en tokens E5).
CHUNK_SIZE = 350
CHUNK_OVERLAP = 50
# Marge dans laquelle une coupe peut reculer pour tomber sur une fin de
# paragraphe ou de phrase plutôt qu'au milieu d'une phrase.
CHUNK_SNAP_WINDOW = 60

# Recherche : nombre de passages renvoyés pour une question.
TOP_K = 5
