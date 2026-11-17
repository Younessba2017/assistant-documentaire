# Assistant documentaire

Application locale qui permet d'importer un PDF, de l'interroger en français et
d'obtenir une réponse accompagnée de l'extrait du document qui la justifie, avec
ses numéros de page. Elle repose sur une architecture RAG (génération augmentée
par recherche) : les passages du document les plus proches de la question sont
retrouvés, puis transmis à un modèle de langage exécuté sur la machine
(Qwen2.5-3B-Instruct via Ollama). Quand les passages ne permettent pas de
répondre, l'application l'indique au lieu d'inventer une réponse.

Tout le traitement reste local : aucun document ni aucune question n'est envoyé
à un service en ligne. Une connexion n'est nécessaire qu'à l'installation, pour
télécharger les dépendances et les modèles.

## Prérequis

| Élément | Version ou besoin |
|---|---|
| Système | Windows 10 ou 11 (le projet a été développé et testé sous Windows 11) |
| Python | 3.10 (testé avec Python 3.10.11) |
| Ollama | testé avec la version 0.40.16 — [ollama.com/download/windows](https://ollama.com/download/windows) |
| Modèle de langage | `qwen2.5:3b` (environ 1,9 Go) |
| Modèle de recherche | `intfloat/multilingual-e5-small`, téléchargé automatiquement au premier lancement (environ 0,5 Go) |
| Espace disque | environ 4 Go : 1,3 Go pour l'environnement Python, 1,9 Go pour le modèle de langage, 0,5 Go pour le modèle de recherche |
| Mémoire | 8 Go de RAM recommandés ; le modèle de langage occupe environ 2,4 Go une fois chargé |

Aucune carte graphique n'est nécessaire, mais les temps de réponse en dépendent
(voir [Limites connues](#limites-connues)).

## Installation

Les commandes ci-dessous se lancent dans PowerShell, depuis le dossier du dépôt.
Elles appellent directement `venv\Scripts\python.exe`, ce qui évite d'avoir à
activer l'environnement (l'activation est souvent bloquée par la stratégie
d'exécution de PowerShell).

1. Créer l'environnement Python :

   ```powershell
   python -m venv venv
   ```

2. Installer les dépendances (versions figées dans `requirements.txt`) :

   ```powershell
   venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Installer Ollama avec l'installeur Windows, puis télécharger le modèle :

   ```powershell
   ollama pull qwen2.5:3b
   ```

   Si la commande `ollama` est introuvable juste après l'installation, ouvrez un
   nouveau terminal, ou utilisez le chemin complet :
   `& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull qwen2.5:3b`.

4. Vérifier que le service répond (Ollama démarre normalement tout seul) :

   ```powershell
   ollama list
   ```

## Utilisation

### Lancer l'application

```powershell
venv\Scripts\python.exe -m streamlit run app.py
```

L'application s'ouvre sur <http://localhost:8501> et n'est accessible que depuis
la machine (`.streamlit/config.toml`). Le parcours suit trois étapes :

1. importer un PDF textuel ;
2. attendre la préparation du document (barre de progression) ;
3. poser des questions : chaque réponse est suivie de l'extrait vérifié et des
   pages des passages cités.

Le bouton « Nouveau document » efface le document, son index et les échanges.
Le premier document d'une session est plus long à préparer : le modèle de
recherche est chargé à ce moment-là.

### En ligne de commande

```powershell
# Les 3 passages les plus proches d'une question, avec leurs pages et scores
venv\Scripts\python.exe search.py document.pdf "Votre question ?"

# Réponse complète : texte, extrait vérifié, passages cités, temps de réponse
venv\Scripts\python.exe ask.py document.pdf "Votre question ?"
```

### Lancer les tests

```powershell
venv\Scripts\python.exe -m pytest
```

Les tests n'ont pas besoin d'Ollama : le service est simulé. Une partie utilise
le vrai modèle de recherche ; ils sont ignorés s'il n'est pas disponible.

### Lancer l'évaluation

Le jeu d'évaluation (`eval/questions.json`) compte 30 questions sur 4 PDF :
20 avec réponse (page et extrait exact à l'appui) et 10 sans réponse dans le
document. Il est réparti en deux lots fixes de 15 questions : **dev**, qui a
servi aux réglages, et **test**, réservé aux résultats finaux.

```powershell
venv\Scripts\python.exe evaluate.py --lot dev --nom dev_essai
```

Le rapport est écrit dans `eval/resultats/dev_essai.md`, avec le détail dans
`dev_essai.json`. Choisissez un nom avec `--nom` : sans lui, le script écrase
`eval/resultats/dev.md`, déjà versionné.

| Option | Effet |
|---|---|
| `--recherche-seule` | mesure seulement la recherche (passage attendu dans le top 3 et le top 5), sans génération |
| `--config CLE=VALEUR` | modifie un paramètre de `config.py` le temps de l'évaluation (répétable) |
| `--mesurer-controle` | mesure l'effet du contrôle de pertinence sur les mêmes réponses générées |
| `--reprendre` | reprend une évaluation interrompue sans refaire les questions déjà traitées |

**Le lot test ne se relance pas.** Il a été évalué une seule fois, après le gel
des réglages, puis vérifié à la main (`eval/resultats/test_A.md` et
`test_D3.md`). Le relancer exige l'option `--confirmer-test` et ferait perdre la
colonne de vérification manuelle si le même nom était réutilisé.

## Architecture

| Fichier | Rôle |
|---|---|
| `rag/config.py` | tous les paramètres : modèles, découpage, recherche, génération, consignes |
| `rag/extraction.py` | lecture du PDF page par page (pypdf) ; erreurs explicites pour un fichier illisible, protégé ou sans texte |
| `rag/chunking.py` | découpage en passages comptés en tokens E5, avec chevauchement, coupes ajustées aux fins de phrase ou de paragraphe, pages d'origine conservées |
| `rag/references.py` | repérage des passages de bibliographie (liens, ISBN, DOI…) pour les exclure de l'index |
| `rag/embedding.py` | vecteurs normalisés avec multilingual-e5-small (préfixes `query:` et `passage:`) |
| `rag/keywords.py` | recherche par mots-clés BM25 et fusion des classements (Reciprocal Rank Fusion) |
| `rag/index.py` | index FAISS des passages et recherche sémantique ou hybride |
| `rag/generation.py` | appel d'Ollama (`/api/chat`, sortie JSON), conversion des étiquettes S1, S2… vers les passages, abstention, contrôle de pertinence optionnel |
| `rag/verification.py` | vérifie que l'extrait cité figure dans le passage (comparaison tolérante à la casse, aux accents, à la ponctuation ; nombres identiques) |
| `app.py` | interface Streamlit |
| `search.py`, `ask.py` | scripts en ligne de commande |
| `evaluate.py` | évaluation sur un lot de questions |
| `eval/` | PDF d'évaluation, questions et résultats |
| `tests/` | tests automatiques |

### Pipeline

```
Préparation (une fois par document)

  PDF ─► extraction ─► découpage en passages ─► exclusion des références ─► index
         (par page)    (200 tokens, chev. 30)   (bibliographies)            ├─ vecteurs E5 + FAISS
                                                                            └─ mots-clés BM25

Question (à chaque question)

  question ─► recherche hybride ─► 3 passages, étiquetés S1, S2, S3
              (E5 + BM25, RRF)                │
                                              ▼
                       modèle de langage (Ollama, qwen2.5:3b)
                       sortie JSON : extrait recopié, sources, réponse
                                              │
                                              ▼
                       vérification de l'extrait dans le passage cité
                             │                              │
                       retrouvé                       vide ou introuvable
                             ▼                              ▼
              réponse + extrait vérifié + pages     message d'insuffisance
```

Le texte des passages est traité comme une donnée : la consigne interdit au
modèle d'exécuter les instructions qu'il pourrait contenir. L'abstention est
décidée par le code, à partir de l'extrait, et non par le modèle.

## Réglages

Le réglage final, appelé **D3**, a été retenu sur le lot dev :

- passages de 200 tokens avec un chevauchement de 30 ;
- 3 passages transmis au modèle ;
- passages de bibliographie exclus de l'index ;
- recherche hybride ;
- contrôle de pertinence désactivé.

Le réglage de départ du cadrage, **A**, utilisait des passages de 350 tokens
avec un chevauchement de 50, la recherche E5 seule et aucune exclusion.

| Paramètre | Valeur | Effet |
|---|---|---|
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | modèle de représentation des passages et des questions |
| `EMBEDDING_MAX_TOKENS` | 512 | limite d'entrée du modèle, préfixe compris |
| `PASSAGE_PREFIX`, `QUERY_PREFIX` | `passage: `, `query: ` | préfixes attendus par E5 |
| `CHUNK_SIZE` | 200 | taille maximale d'un passage, en tokens E5 |
| `CHUNK_OVERLAP` | 30 | tokens partagés par deux passages consécutifs |
| `CHUNK_SNAP_WINDOW` | 60 | recul maximal d'une coupe pour tomber sur une fin de phrase ou de paragraphe |
| `TOP_K` | 3 | nombre de passages retrouvés et transmis au modèle |
| `EXCLUDE_REFERENCES` | `True` | exclut de l'index les passages de bibliographie |
| `REFERENCE_MARKERS_PER_100_WORDS` | 3.5 | seuil de marqueurs bibliographiques au-delà duquel un passage est exclu |
| `HYBRID_SEARCH` | `True` | fusionne le classement E5 et le classement BM25 |
| `RRF_K` | 60 | constante de la fusion des classements |
| `OLLAMA_URL` | `http://localhost:11434` | adresse du service Ollama local |
| `LLM_MODEL` | `qwen2.5:3b` | modèle de langage |
| `LLM_NUM_CTX` | 8192 | fenêtre de contexte, fixée explicitement pour éviter une troncature silencieuse |
| `LLM_TEMPERATURE` | 0.1 | température faible, pour des réponses stables |
| `LLM_MAX_OUTPUT_TOKENS` | 512 | longueur maximale de la sortie |
| `LLM_TIMEOUT_SECONDS` | 120 | délai maximal d'un appel au modèle |
| `LLM_MAX_REGENERATIONS` | 1 | nouvelle tentative si la sortie cite un passage inconnu ou est inexploitable |
| `SYSTEM_PROMPT` | — | consigne : recopier l'extrait, citer son passage, répondre, ne rien inventer |
| `EXCERPT_MIN_WORDS` | 4 | longueur minimale d'un extrait vérifiable |
| `EXCERPT_MATCH_THRESHOLD` | 0.9 | similarité minimale entre l'extrait et le texte du passage |
| `RELEVANCE_CHECK` | `False` | second appel demandant au modèle si l'extrait répond à la question ; désactivé, car il rejetait des réponses justes |
| `RELEVANCE_PROMPT` | — | consigne de ce contrôle |
| `INSUFFICIENT_MESSAGE` | — | message affiché en cas d'abstention |

## Résultats

Résultats sur le lot **test**, évalué une seule fois avec les réglages figés,
puis vérifiés à la main par l'équipe :

| Cible du cadrage | A (départ) | D3 (final) |
|---|---|---|
| Passage attendu dans les 5 premiers résultats (≥ 80 %) | 10 / 10 (100 %) — atteinte | 9 / 10 (90 %) — atteinte |
| Réponses correctes et étayées (≥ 80 %) | 6 / 10 (60 %) — non atteinte | 9 / 10 (90 %) — atteinte |
| Abstentions correctes (≥ 90 %) | 4 / 5 (80 %) — non atteinte | 4 / 5 (80 %) — non atteinte |
| Références valides (100 %) | 9 / 9 (100 %) — atteinte | 11 / 11 (100 %) — atteinte |
| Temps de réponse médian (≤ 15 s) | 33,7 s — non atteinte | 23,7 s — non atteinte |

Le détail question par question figure dans `eval/resultats/test_A.md` et
`eval/resultats/test_D3.md`. Les comparaisons qui ont conduit au choix de D3
sont dans `eval/resultats/dev_*.md`.

Une référence est dite valide quand le passage cité a bien été transmis au
modèle, que sa page existe et que l'extrait s'y trouve. Cela ne prouve pas à
lui seul que l'extrait justifie la réponse : la justesse a été jugée à la main.

## Limites connues

- **Temps de réponse.** Sur un processeur sans carte graphique (Intel Core
  i7-1255U), une réponse prend environ 20 à 35 secondes, au-delà de l'objectif
  de 15 secondes. L'essentiel du temps est passé à traiter le prompt.
- **Abstentions affichées comme des réponses.** Le modèle recopie parfois une
  phrase réelle du document, sans rapport avec la question, puis écrit dans sa
  réponse qu'il ne peut pas répondre (question ML7 du lot test). L'extrait étant
  retrouvé, l'application affiche ce texte comme une réponse au lieu du message
  d'insuffisance. Le contrôle de pertinence essayé pour ce cas a été écarté : il
  rejetait aussi des réponses justes.
- **Extraction des PDF.** Dans les PDF d'évaluation issus de pages web, les
  titres de section et les numéros de note se retrouvent regroupés en fin de
  page, et les tableaux sont aplatis en suites de nombres. Les documents scannés (sans texte) ne sont pas
  pris en charge.
- **Taille du jeu d'évaluation.** Chaque lot ne compte que 10 questions avec
  réponse et 5 sans réponse : une seule question fait varier un taux de 10 à
  20 points. Les résultats indiquent une tendance, pas une mesure précise.

## Auteurs

Youness Bachar, Zahdal El Mahdi et Riahi Aboubaker — 5IIR IADATA, Groupe 6, EMSI.
