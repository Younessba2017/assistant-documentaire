# Évaluation — lot test

Date : 2026-11-17 21:18 · commit : 76546dc

Réglage : passages de 200 tokens, chevauchement 30, recherche hybride (E5 + BM25, fusion RRF), passages de références exclues, 3 passages transmis, modèle qwen2.5:3b (num_ctx 8192, température 0.1).

## Documents

| Document | Pages | Passages indexés | Passages de références exclus | Préparation |
|---|---|---|---|---|
| ML | 27 | 110 | 71 | 50,1 s |
| MAR | 28 | 128 | 57 | 8,1 s |
| EAU | 5 | 32 | 14 | 2,0 s |
| CAD | 7 | 29 | 0 | 2,0 s |

## Mesures

| Mesure | Résultat |
|---|---|
| Passage attendu dans les 3 premiers résultats | 9 / 10 (90 %) |
| Passage attendu dans les 5 premiers résultats | 9 / 10 (90 %) |
| Abstentions correctes (questions sans réponse) | 4 / 5 (80 %) |
| Réponses données à des questions sans réponse | 1 / 5 (20 %) |
| Abstentions à tort (questions avec réponse) | 0 / 10 (0 %) |
| Références valides (réponses données) | 11 / 11 (100 %) |
| Passage attendu cité (réponses aux questions avec réponse) | 9 / 10 (90 %) |
| Erreurs techniques | 0 / 15 (0 %) |
| Temps de réponse médian (recherche et génération) | 23,7 s |
| Temps de réponse maximal | 34,8 s |
| Taille médiane du prompt (tokens comptés par Ollama) | 819 |

Justesse vérifiée à la main par le trinôme : colonne « Juste ? ».

## Questions

| Id | Type | Question | Réponse attendue | Réponse obtenue | Extrait vérifié | Pages citées | Rang du passage attendu | Passage attendu cité | Temps | Juste ? |
|---|---|---|---|---|---|---|---|---|---|---|
| ML2 | definition | Quelle forme d'apprentissage fabrique elle-même ses étiquettes à partir de données qui n'en ont pas ? | L'apprentissage auto-supervisé. (p. 6) | L'apprentissage auto-supervisé est la forme d'apprentissage qui fabrique elle-même ses étiquettes à partir de données qui n'en ont pas. | L'apprentissage auto-supervisé est une forme d'apprentissage non supervisé où l'on dispose de données non labellisées, à partir desquelles on fabrique des labels, se ramenant ainsi à un problème d'apprentissage supervisé. | 6 | 1 | oui | 24,8 s | oui |
| ML3 | chiffre | Combien d'images ont servi à entraîner le réseau VGG-16 ? | Environ 14 millions d'images. (p. 8) | Le modèle VGG-16 a été entraîné sur environ 14 millions d'images. | dispose déjà d'un modèle capable de repérer un chat parmi tout autre objet du quotidien, et que l'on Apprentissage par renforcement 33 34 35 36 Apprentissage par transfert 37 38, 39 souhaite classifier les chats par races, il est possible que réentraîner partiellement le modèle existant permette d'obtenir de meilleures performances et à moindre coût qu'en repartant de zéro . Un modèle souvent utilisé pour réaliser un apprentissage par transfert de ce type est VGG-16, un réseau de neurones conçu par l'Université d'Oxford, entraîné sur ~14 millions d'images, capable de classer avec ~93 % de précision mille objets du quotidien | 7, 8 | 1 | oui | 34,8 s | oui |
| ML7 | sans_reponse | En quelle année le modèle GPT-4 a-t-il été rendu public ? | Pas de réponse dans le document | Le passage indiqué mentionne que les transformeurs génératifs préentraînés sont rendus accessibles au grand public dans les années suivantes à partir de 2017. Cependant, il n'y a pas de mention de GPT-4, donc nous ne pouvons pas répondre à cette question. | À partir de 2017, le développement des transformeurs, basés sur le mécanisme d'attention , donne lieu à la naissance des grands modèles de langage. En particulier, les transformeurs génératifs préentraînés permettent d'effectuer de la génération de texte et sont rendus accessibles au grand public dans les années suivantes. | 3, 4 | — | — | 33,0 s | non |
| ML8 | sans_reponse | Quel chercheur a reçu le prix Turing pour ses travaux sur l'apprentissage profond ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 19,4 s | oui |
| MAR3 | chiffre | Quelle était la taille de la communauté juive de la ville en 1947 ? | Plus de 50 000 personnes. (p. 8) | La taille de la communauté juive de la ville en 1947 était de plus de 50 000 personnes. | Pendant sa période faste, Marrakech comptait plus de 50 000 Juifs au recensement de 1947 | 8 | 1 | oui | 23,7 s | oui |
| MAR4 | condition | À quelle période de l'année les sommets qui entourent la ville sont-ils sous la neige ? | De novembre à mai en moyenne. (p. 6) | Ces sommets sont enneigés en hiver. | Mais c'est surtout au Haut Atlas, dont les sommets enneigés en hiver sont bien visibles depuis la ville ocre, que Marrakech et son arrière-pays doivent leur richesse. | 5 | absent du top 5 | non | 25,3 s | partiel |
| MAR5 | explication | Pourquoi le sultan Mohammed III s'est-il installé à Marrakech ? | En raison de la proximité du port de Mogador (aujourd'hui Essaouira), qu'il faisait édifier. (p. 4) | Le sultan Mohammed III s'est installé à Marrakech en raison de la proximité du port de Mogador, qu'il faisait édifier sur les plans de l'architecte français Théodore Cornut. | Le sultan Mohammed III (1757-1790) choisit la ville comme lieu de résidence principale, en raison de la proximité du port de Mogador (actuelle ville d'Essaouira) qu'il faisait édifier sur les plans de l'architecte français Théodore Cornut. | 4 | 1 | oui | 26,7 s | oui |
| MAR8 | sans_reponse | Quel est le prix d'entrée du Jardin Majorelle ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 20,7 s | oui |
| EAU4 | condition | Dans quelle situation des nuages peuvent-ils apparaître ? | Lorsque l'atmosphère est saturée en vapeur d'eau, c'est-à-dire qu'elle atteint le point de rosée. (p. 2) | Des nuages peuvent se former lorsque l'atmosphère est saturée en vapeur d'eau, atteignant ainsi le point de rosée. | Des nuages peuvent se former lorsque l'atmosphère est saturée en vapeur d'eau (qu'elle atteint le point de rosée | 2 | 1 | oui | 21,7 s | oui |
| EAU5 | explication | Qu'est-ce qui met en mouvement l'ensemble des échanges d'eau sur Terre ? | L'énergie solaire, qui favorise l'évaporation de l'eau et entraîne tous les autres échanges. (p. 1) | C'est l'énergie solaire qui met en mouvement l'ensemble des échanges d'eau sur Terre, en favorisant l'évaporation de l'eau et en entraînant tous les autres échanges. | Le « moteur » de ce cycle est l'énergie solaire qui, en favorisant l'évaporation de l'eau, entraîne tous les autres échanges. | 1 | 1 | oui | 24,9 s | oui |
| EAU7 | sans_reponse | Quelle part de l'eau douce mondiale est utilisée par l'agriculture ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 21,9 s | oui |
| CAD1 | definition | Comment le document nomme-t-il une information vraisemblable mais sans fondement produite par le modèle ? | Une hallucination. (p. 2) | Le document nomme-t-il une information vraisemblable mais sans fondement produite par le modèle comme une hallucination. | Cette capacité de rédaction devra rester contrôlable. Un LLM peut produire une information plausible mais non étayée, appelée hallucination. | 2 | 1 | oui | 19,6 s | oui |
| CAD2 | chiffre | Quelle est la taille des vecteurs produits par le modèle de représentation ? | 384 dimensions. (p. 6) | Le modèle de représentation produit des vecteurs de 384 dimensions. | Multilingual-e5-small produira des embeddings de 384 dimensions. | 6 | 1 | oui | 20,7 s | oui |
| CAD5 | explication | Pourquoi une recherche par mots exacts ne suffit-elle pas pour interroger un document ? | Elle dépend du vocabulaire exact du texte : une reformulation ou un synonyme peut empêcher de retrouver le passage attendu. (p. 2) | Une recherche par mots exacts ne suffit pas pour interroger un document car une reformulation ou un synonyme peut empêcher de retrouver le passage attendu. | La recherche classique par mots-clés dépend du vocabulaire exact employé dans le texte : une reformulation ou un synonyme peut empêcher de retrouver le passage attendu. | 2 | 1 | oui | 24,4 s | oui |
| CAD7 | sans_reponse | Sous quelle licence le code source sera-t-il diffusé ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 18,1 s | oui |

## Vérification manuelle et cibles du cadrage

Colonne « Juste ? » remplie par le trinôme après relecture de chaque réponse et de son extrait. Les mesures automatiques ci-dessus ne sont pas modifiées.

| Cible du cadrage | Résultat | Cible atteinte |
|---|---|---|
| Passage attendu dans les 5 premiers résultats (≥ 80 %) | 9 / 10 (90 %) | oui |
| Réponses correctes et étayées (≥ 80 %) | 9 / 10 (90 %) | oui |
| Abstentions correctes (≥ 90 %) | 4 / 5 (80 %) | non |
| Références valides (100 %) | 11 / 11 (100 %) | oui |
| Temps de réponse médian (≤ 15 s) | 23,7 s | non |

- Réponses correctes et étayées : toutes les questions avec réponse sauf MAR4, jugée partielle (« en hiver » au lieu de « de novembre à mai »).
- Abstention manquée : ML7, affichée comme une réponse avec un extrait sans rapport, alors que le texte de la réponse indique ne pas pouvoir répondre.
- Ce rapport est réécrit si l'évaluation est relancée sous le même nom : la colonne « Juste ? » et cette section seraient alors perdues.
