# Évaluation — lot dev

Date : 2026-11-17 20:56 · commit : 7337ae9

Réglage : passages de 200 tokens, chevauchement 30, recherche hybride (E5 + BM25, fusion RRF), passages de références exclues, 3 passages transmis, modèle qwen2.5:3b (num_ctx 8192, température 0.1).

## Documents

| Document | Pages | Passages indexés | Passages de références exclus | Préparation |
|---|---|---|---|---|
| ML | 27 | 110 | 71 | 18,5 s |
| MAR | 28 | 128 | 57 | 7,8 s |
| EAU | 5 | 32 | 14 | 2,1 s |
| CAD | 7 | 29 | 0 | 1,8 s |

## Mesures

| Mesure | Résultat |
|---|---|
| Passage attendu dans les 3 premiers résultats | 7 / 10 (70 %) |
| Passage attendu dans les 5 premiers résultats | 8 / 10 (80 %) |
| Abstentions correctes (questions sans réponse) | 3 / 5 (60 %) |
| Réponses données à des questions sans réponse | 2 / 5 (40 %) |
| Abstentions à tort (questions avec réponse) | 3 / 10 (30 %) |
| Références valides (réponses données) | 9 / 9 (100 %) |
| Passage attendu cité (réponses aux questions avec réponse) | 5 / 7 (71 %) |
| Erreurs techniques | 0 / 15 (0 %) |
| Temps de réponse médian (recherche et génération) | 27,0 s |
| Temps de réponse maximal | 37,2 s |
| Taille médiane du prompt (tokens comptés par Ollama) | 831 |

La justesse des réponses se juge à la main : colonne « Juste ? » à remplir.

## Avec le contrôle de pertinence

Mêmes générations que ci-dessus ; une réponse dont l'extrait est jugé hors sujet devient une abstention, et le temps du contrôle s'ajoute.

| Mesure | Sans contrôle | Avec contrôle |
|---|---|---|
| Passage attendu dans les 3 premiers résultats | 7 / 10 (70 %) | 7 / 10 (70 %) |
| Passage attendu dans les 5 premiers résultats | 8 / 10 (80 %) | 8 / 10 (80 %) |
| Abstentions correctes (questions sans réponse) | 3 / 5 (60 %) | 5 / 5 (100 %) |
| Réponses données à des questions sans réponse | 2 / 5 (40 %) | 0 / 5 (0 %) |
| Abstentions à tort (questions avec réponse) | 3 / 10 (30 %) | 7 / 10 (70 %) |
| Références valides (réponses données) | 9 / 9 (100 %) | 3 / 3 (100 %) |
| Passage attendu cité (réponses aux questions avec réponse) | 5 / 7 (71 %) | 2 / 3 (67 %) |
| Erreurs techniques | 0 / 15 (0 %) | 0 / 15 (0 %) |
| Temps de réponse médian | 27,0 s | 29,2 s |

## Questions

| Id | Type | Question | Réponse attendue | Réponse obtenue | Extrait vérifié | Pages citées | Rang du passage attendu | Passage attendu cité | Temps | Contrôle | Juste ? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ML1 | definition | Comment appelle-t-on la tâche qui regroupe des observations ressemblantes sans connaître les groupes à l'avance ? | Le partitionnement de données (clustering). (p. 5) | Cette tâche est appelée le partitionnement de données ou clustering en anglais. | Le problème du partitionnement de données (clustering en anglais) est l'exemple le plus commun d'apprentissage non supervisé : il consiste à identifier des groupes d'observations similaires, sans que le nombre ni la nature de ces groupes n'aient été prédéterminés. | 5 | 1 | oui | 28,6 s | hors sujet |  |
| ML4 | condition | Dans quel cas les méthodes classiques font-elles souvent mieux que les réseaux profonds ? | Pour les petits jeux de données tabulaires (moins de 10 000 exemples). (p. 11) | Les méthodes classiques d'apprentissage sont souvent plus performantes que les réseaux profonds, notamment pour les jeux de données tabulaires avec moins de 10 000 exemples, et pour les données simples comme celles d'une feuille de calcul. | Dans d'autres domaines, les méthodes classiques d'apprentissage restent parfois plus performantes que l'apprentissage profond. C'est notamment souvent le cas pour les petits (moins de 10 000 exemples) jeux de données tabulaires, c'est-à-dire consistant en un nombre modéré de variables numériques ou catégoriques, à l'image d'une feuille de calcul de tableur. De telles données sont en effet plus « simples » que des images, des sons ou des textes, pour lesquels à l'inverse les approches d'apprentissage classiques souffrent plus vite du fléau de la dimension. | 11 | 2 | oui | 37,2 s | répond |  |
| ML5 | explication | Pourquoi une carte graphique calcule-t-elle plus vite qu'un processeur ordinaire pour ce type de modèles ? | Parce qu'un GPU est constitué de centaines voire de milliers d'unités de calcul parallèle, et que le calcul matriciel des réseaux de neurones est massivement parallélisable. (p. 12) | Les processeurs graphiques sont composés de multiples unités arithmétiques et logiques opérant en parallèle, ce qui permet de calculer plus rapidement ces opérations d'algèbre linéaire nécessaires aux réseaux de neurones. | ces opérations peuvent être effectuées plus rapidement sur des processeurs graphiques , qui sont composés de multiples unités arithmétiques et logiques opérant en parallèle. | 16 | absent du top 5 | non | 27,0 s | répond |  |
| ML6 | sans_reponse | Quel est le salaire moyen d'un ingénieur en apprentissage automatique ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 20,4 s | — |  |
| MAR1 | definition | À quoi reconnaît-on un riad ? | C'est une maison traditionnelle marocaine articulée autour d'une cour centrale. (p. 7) | Un riad est décrit comme un type de propriété privée possédée par des célébrités internationales en plein cœur de la Medina. | La ville a ainsi été qualifiée de « rêve des mille-et-une nuits » par Arielle Dombasle. De nombreuses stars internationales possèdent leur riad privé en plein cœur de la Médina ou une villa à la Palmeraie. | 15 | 5 | non | 23,5 s | hors sujet |  |
| MAR2 | chiffre | Combien de touristes se sont rendus dans la ville en 2019 ? | Près de trois millions de visiteurs. (p. 1) | *Abstention* | — | — | 3 | — | 29,4 s | — |  |
| MAR6 | sans_reponse | Combien de lignes de tramway desservent la ville ? | Pas de réponse dans le document | Le texte indique que Marrakech dispose d'un réseau de lignes classiques, ce qui implique qu'il y a plusieurs lignes de tramway desservant la ville. | Marrakech dispose d'un réseau de lignes classique qui la relie avec les villes de nord du pays (Casablanca, Rabat, Fès, Tanger. | 14 | — | — | 25,5 s | hors sujet |  |
| MAR7 | sans_reponse | Quelle est la hauteur du minaret de la Koutoubia ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 22,3 s | — |  |
| EAU1 | definition | Comment nomme-t-on la couche du sous-sol non gorgée d'eau située au-dessus des nappes ? | La zone vadose. (p. 2) | Cette couche est appelée la zone vadose. | partie du sous-sol non saturée, entre la surface et les nappes phréatiques. | 2 | 1 | oui | 19,4 s | répond |  |
| EAU2 | chiffre | Quelle proportion de son eau notre planète a-t-elle perdue depuis sa formation ? | Un quart. (p. 4) | *Abstention* | — | — | absent du top 5 | — | 24,6 s | — |  |
| EAU3 | condition | À quelle condition peut-on pomper dans une nappe sans dommage ? | Si le prélèvement respecte le quota d'eau apportée par les pluies qui atteindra la nappe. (p. 3) | On peut pomper dans une nappe sans dommage si on respecte le quota d'eau apportée par les pluies, qui atteindra la nappe, et si les nappes superficielles se rechargent en général très rapidement (quelques jours, quelques mois ou quelques années). | Il est à noter que les nappes profondes sont rechargées par la météo de plusieurs décennies voire de plusieurs siècles et que les nappes superficielles se rechargent en général très rapidement (quelques jours, quelques mois ou quelques années | 3 | 2 | oui | 31,4 s | hors sujet |  |
| EAU6 | sans_reponse | Quelle est la profondeur moyenne des océans ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 28,4 s | — |  |
| CAD3 | condition | Dans quel cas l'utilisateur doit-il être informé des données envoyées à l'extérieur ? | Si une API externe est retenue pour les embeddings ou le LLM. (p. 3) | Selon le passage S1, l'utilisateur doit être informé des données envoyées à l'extérieur si une API externe est utilisée pour les embeddings ou le LLM. Les données transmises seront indiquées avant le traitement. | Si une API externe est retenue pour les embeddings ou le LLM, les données transmises seront indiquées avant traitement ; les essais utiliseront des documents publics ou non sensibles. | 3 | 1 | oui | 27,4 s | hors sujet |  |
| CAD4 | explication | Pourquoi un nouveau document doit-il être préparé avant toute nouvelle question ? | Afin d'éviter un mélange de sources. (p. 5) | *Abstention* | — | — | 1 | — | 30,9 s | — |  |
| CAD6 | sans_reponse | Quelle carte graphique faut-il pour faire fonctionner l'application ? | Pas de réponse dans le document | L'extrait fourni ne contient aucune information sur une carte graphique nécessaire pour faire fonctionner l'application. | La présence d’une citation ne garantira pas, à elle seule, que la réponse respecte le sens de la source. | 2 | — | — | 22,9 s | hors sujet |  |
