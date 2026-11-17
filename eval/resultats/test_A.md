# Évaluation — lot test

Date : 2026-11-17 21:09 · commit : 76546dc

Réglage : passages de 350 tokens, chevauchement 50, recherche E5 seule, passages de références conservées, 3 passages transmis, modèle qwen2.5:3b (num_ctx 8192, température 0.1).

Paramètres modifiés pour cette évaluation : CHUNK_SIZE=350, CHUNK_OVERLAP=50, TOP_K=3, EXCLUDE_REFERENCES=False, HYBRID_SEARCH=False, RELEVANCE_CHECK=False.

## Documents

| Document | Pages | Passages indexés | Passages de références exclus | Préparation |
|---|---|---|---|---|
| ML | 27 | 94 | 0 | 19,8 s |
| MAR | 28 | 97 | 0 | 10,0 s |
| EAU | 5 | 25 | 0 | 3,1 s |
| CAD | 7 | 15 | 0 | 1,7 s |

## Mesures

| Mesure | Résultat |
|---|---|
| Passage attendu dans les 3 premiers résultats | 9 / 10 (90 %) |
| Passage attendu dans les 5 premiers résultats | 10 / 10 (100 %) |
| Abstentions correctes (questions sans réponse) | 4 / 5 (80 %) |
| Réponses données à des questions sans réponse | 1 / 5 (20 %) |
| Abstentions à tort (questions avec réponse) | 2 / 10 (20 %) |
| Références valides (réponses données) | 9 / 9 (100 %) |
| Passage attendu cité (réponses aux questions avec réponse) | 7 / 8 (88 %) |
| Erreurs techniques | 0 / 15 (0 %) |
| Temps de réponse médian (recherche et génération) | 33,7 s |
| Temps de réponse maximal | 49,5 s |
| Taille médiane du prompt (tokens comptés par Ollama) | 1318 |

Justesse vérifiée à la main par le trinôme : colonne « Juste ? ».

## Questions

| Id | Type | Question | Réponse attendue | Réponse obtenue | Extrait vérifié | Pages citées | Rang du passage attendu | Passage attendu cité | Temps | Juste ? |
|---|---|---|---|---|---|---|---|---|---|---|
| ML2 | definition | Quelle forme d'apprentissage fabrique elle-même ses étiquettes à partir de données qui n'en ont pas ? | L'apprentissage auto-supervisé. (p. 6) | L'apprentissage auto-supervisé est précisément la forme d'apprentissage qui fabrique elle-même ses étiquettes à partir de données qui n'en ont pas. | L'apprentissage auto-supervisé est une forme d'apprentissage non supervisé où l'on dispose de données non labellisées, à partir desquelles on fabrique des labels, se ramenant ainsi à un problème d'apprentissage supervisé. | 6 | 1 | oui | 32,4 s | oui |
| ML3 | chiffre | Combien d'images ont servi à entraîner le réseau VGG-16 ? | Environ 14 millions d'images. (p. 8) | Le réseau VGG-16 a été entraîné sur environ 14 millions d'images. | dispose déjà d'un modèle capable de repérer un chat parmi tout autre objet du quotidien, et que l'on Apprentissage par renforcement 33 34 35 36 Apprentissage par transfert 37 38, 39 souhaite classifier les chats par races, il est possible que réentraîner partiellement le modèle existant permette d'obtenir de meilleures performances et à moindre coût qu'en repartant de zéro . Un modèle souvent utilisé pour réaliser un apprentissage par transfert de ce type est VGG-16, un réseau de neurones conçu par l'Université d'Oxford, entraîné sur ~14 millions d'images, capable de classer avec ~93 % de précision mille objets du quotidien | 7, 8 | 1 | oui | 44,5 s | oui |
| ML7 | sans_reponse | En quelle année le modèle GPT-4 a-t-il été rendu public ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 31,3 s | oui |
| ML8 | sans_reponse | Quel chercheur a reçu le prix Turing pour ses travaux sur l'apprentissage profond ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 31,6 s | oui |
| MAR3 | chiffre | Quelle était la taille de la communauté juive de la ville en 1947 ? | Plus de 50 000 personnes. (p. 8) | La taille de la communauté juive de la ville en 1947 était de plus de 50 000 personnes. | Marrakech comptait plus de 50 000 Juifs au recensement de 1947 | 8 | 1 | oui | 37,3 s | oui |
| MAR4 | condition | À quelle période de l'année les sommets qui entourent la ville sont-ils sous la neige ? | De novembre à mai en moyenne. (p. 6) | *Abstention* | — | — | 2 | — | 33,7 s | non |
| MAR5 | explication | Pourquoi le sultan Mohammed III s'est-il installé à Marrakech ? | En raison de la proximité du port de Mogador (aujourd'hui Essaouira), qu'il faisait édifier. (p. 4) | Le sultan Mohammed III s'est installé à Marrakech en raison de la proximité du port de Mogador (actuelle ville d'Essaouira) qu'il faisait édifier sur les plans de l'architecte français Théodore Cornut. | C'est en outre à Marrakech que fut conclu en 1787 le premier traité d'amitié entre le Maroc et les États-Unis nouvellement indépendants . En 1792, Marrakech devint la capitale d'un fils de Mohammed III, Moulay Hicham, qui se fit reconnaître comme sultan par cette partie du pays, tandis que son frère Moulay Sulayman était reconnu sultan légitime à Fès par les oulémas | 4 | 1 | oui | 46,0 s | partiel |
| MAR8 | sans_reponse | Quel est le prix d'entrée du Jardin Majorelle ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 32,8 s | oui |
| EAU4 | condition | Dans quelle situation des nuages peuvent-ils apparaître ? | Lorsque l'atmosphère est saturée en vapeur d'eau, c'est-à-dire qu'elle atteint le point de rosée. (p. 2) | Des nuages peuvent se former lorsque l'atmosphère est saturée en vapeur d'eau, c'est-à-dire lorsque l'atmosphère atteint le point de rosée. | Ensuite, la transpiration des végétaux intervient, on parle d'évapotranspiration. Le cycle décrit ci-dessus est essentiellement géochimique. En réalité, les êtres vivants, et plus particulièrement les végétaux, ont une influence sur le cycle. Les racines des végétaux pompent l’eau du sol et en relâchent une partie dans l’atmosphère. De même, une partie de l’eau est retenue dans les plantes. Des nuages peuvent se former lorsque l'atmosphère est saturée en vapeur d'eau (qu'elle atteint le point de rosée | 2 | 1 | oui | 49,5 s | oui |
| EAU5 | explication | Qu'est-ce qui met en mouvement l'ensemble des échanges d'eau sur Terre ? | L'énergie solaire, qui favorise l'évaporation de l'eau et entraîne tous les autres échanges. (p. 1) | Le passage 'Effets du changement climatique sur le cycle de l'eau' de l'extrait S1 mentionne que le changement climatique a un impact sur le cycle de l'eau. Cela indique que le changement climatique met en mouvement l'ensemble des échanges d'eau sur Terre. | Effets du changement climatique sur le cycle de l'eau | 5 | 5 | non | 34,8 s | non |
| EAU7 | sans_reponse | Quelle part de l'eau douce mondiale est utilisée par l'agriculture ? | Pas de réponse dans le document | Selon les informations fournies, l'eau douce de surface, qui comprend des cours d'eau, des lacs, des étangs et des marais, est mentionnée. Cependant, il n'y a pas de données spécifiques sur la part de l'eau douce utilisée par l'agriculture dans ce passage. | l'eau douce liquide de surface : cours d'eau, lacs, étangs d'eau douce, marais | 1 | — | — | 34,8 s | non |
| CAD1 | definition | Comment le document nomme-t-il une information vraisemblable mais sans fondement produite par le modèle ? | Une hallucination. (p. 2) | *Abstention* | — | — | 1 | — | 33,3 s | non |
| CAD2 | chiffre | Quelle est la taille des vecteurs produits par le modèle de représentation ? | 384 dimensions. (p. 6) | Le modèle de représentation produit des vecteurs de 384 dimensions. | Multilingual-e5-small produira des embeddings de 384 dimensions. | 6 | 1 | oui | 33,5 s | oui |
| CAD5 | explication | Pourquoi une recherche par mots exacts ne suffit-elle pas pour interroger un document ? | Elle dépend du vocabulaire exact du texte : une reformulation ou un synonyme peut empêcher de retrouver le passage attendu. (p. 2) | Une recherche par mots exacts ne suffit pas pour interroger un document car elle dépend du vocabulaire exact employé dans le texte. Une reformulation ou un synonyme peut empêcher de retrouver le passage attendu. | La lecture manuelle permet une compréhension approfondie, mais elle mobilise du temps lorsqu’une question précise motive la consultation. La recherche classique par mots-clés dépend du vocabulaire exact employé dans le texte : une reformulation ou un synonyme peut empêcher de retrouver le passage attendu. | 2 | 2 | oui | 39,3 s | oui |
| CAD7 | sans_reponse | Sous quelle licence le code source sera-t-il diffusé ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 28,3 s | oui |

## Vérification manuelle et cibles du cadrage

Colonne « Juste ? » remplie par le trinôme après relecture de chaque réponse et de son extrait. Les mesures automatiques ci-dessus ne sont pas modifiées.

| Cible du cadrage | Résultat | Cible atteinte |
|---|---|---|
| Passage attendu dans les 5 premiers résultats (≥ 80 %) | 10 / 10 (100 %) | oui |
| Réponses correctes et étayées (≥ 80 %) | 6 / 10 (60 %) | non |
| Abstentions correctes (≥ 90 %) | 4 / 5 (80 %) | non |
| Références valides (100 %) | 9 / 9 (100 %) | oui |
| Temps de réponse médian (≤ 15 s) | 33,7 s | non |

- Réponses correctes et étayées : ML2, ML3, MAR3, EAU4, CAD2 et CAD5. MAR5 est juste mais non étayée (l'extrait affiché porte sur le traité de 1787, pas sur le port de Mogador). EAU5 est fausse. MAR4 et CAD1 sont des abstentions à tort.
- Abstention manquée : EAU7, affichée comme une réponse avec un extrait sans rapport, alors que le texte de la réponse indique ne pas pouvoir répondre.
- Ce rapport est réécrit si l'évaluation est relancée sous le même nom : la colonne « Juste ? » et cette section seraient alors perdues.
