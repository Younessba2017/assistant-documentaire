# Évaluation — lot dev

Date : 2026-11-17 20:36 · commit : 39f08e5

Réglage : passages de 200 tokens, chevauchement 30, recherche hybride (E5 + BM25, fusion RRF), passages de références exclues, 5 passages transmis, modèle qwen2.5:3b (num_ctx 8192, température 0.1).

Paramètres modifiés pour cette évaluation : EXCLUDE_REFERENCES=True, HYBRID_SEARCH=True, CHUNK_SIZE=200, CHUNK_OVERLAP=30, TOP_K=5.

## Documents

| Document | Pages | Passages indexés | Passages de références exclus | Préparation |
|---|---|---|---|---|
| ML | 27 | 110 | 71 | 22,0 s |
| MAR | 28 | 128 | 57 | 8,9 s |
| EAU | 5 | 32 | 14 | 2,2 s |
| CAD | 7 | 29 | 0 | 1,8 s |

## Mesures

| Mesure | Résultat |
|---|---|
| Passage attendu dans les 3 premiers résultats | 7 / 10 (70 %) |
| Passage attendu dans les 5 premiers résultats | 8 / 10 (80 %) |
| Abstentions correctes (questions sans réponse) | 3 / 5 (60 %) |
| Réponses données à des questions sans réponse | 2 / 5 (40 %) |
| Abstentions à tort (questions avec réponse) | 1 / 10 (10 %) |
| Références valides (réponses données) | 11 / 11 (100 %) |
| Passage attendu cité (réponses aux questions avec réponse) | 7 / 9 (78 %) |
| Erreurs techniques | 0 / 15 (0 %) |
| Temps de réponse médian (recherche et génération) | 22,1 s |
| Temps de réponse maximal | 33,6 s |
| Taille médiane du prompt (tokens comptés par Ollama) | 1249 |

La justesse des réponses se juge à la main : colonne « Juste ? » à remplir.

## Questions

| Id | Type | Question | Réponse attendue | Réponse obtenue | Extrait vérifié | Pages citées | Rang du passage attendu | Passage attendu cité | Temps | Juste ? |
|---|---|---|---|---|---|---|---|---|---|---|
| ML1 | definition | Comment appelle-t-on la tâche qui regroupe des observations ressemblantes sans connaître les groupes à l'avance ? | Le partitionnement de données (clustering). (p. 5) | Cette tâche est appelée le problème du partitionnement de données, ou clustering en anglais. | Le problème du partitionnement de données (clustering en anglais) est l'exemple le plus commun d'apprentissage non supervisé : il consiste à identifier des groupes d'observations similaires, sans que le nombre ni la nature de ces groupes n'aient été prédéterminés. | 5 | 1 | oui | 20,1 s |  |
| ML4 | condition | Dans quel cas les méthodes classiques font-elles souvent mieux que les réseaux profonds ? | Pour les petits jeux de données tabulaires (moins de 10 000 exemples). (p. 11) | Les méthodes classiques d'apprentissage restent parfois plus performantes que les réseaux profonds, notamment pour les jeux de données tabulaires avec un nombre modéré de variables numériques ou catégoriques, comme dans une feuille de calcul. | Dans d'autres domaines, les méthodes classiques d'apprentissage restent parfois plus performantes que l'apprentissage profond. C'est notamment souvent le cas pour les petits (moins de 10 000 exemples) jeux de données tabulaires, c'est-à-dire consistant en un nombre modéré de variables numériques ou catégoriques, à l'image d'une feuille de calcul de tableur. De telles données sont en effet plus « simples » que des images, des sons ou des textes, pour lesquels à l'inverse les approches d'apprentissage classiques souffrent plus vite du fléau de la dimension. | 11 | 2 | oui | 33,6 s |  |
| ML5 | explication | Pourquoi une carte graphique calcule-t-elle plus vite qu'un processeur ordinaire pour ce type de modèles ? | Parce qu'un GPU est constitué de centaines voire de milliers d'unités de calcul parallèle, et que le calcul matriciel des réseaux de neurones est massivement parallélisable. (p. 12) | Les processeurs graphiques sont composés de multiples unités arithmétiques et logiques qui opèrent en parallèle, ce qui permet de calculer plus rapidement ces opérations nécessaires aux réseaux de neurones. | ces opérations peuvent être effectuées plus rapidement sur des processeurs graphiques , qui sont composés de multiples unités arithmétiques et logiques opérant en parallèle. | 16 | absent du top 5 | non | 23,2 s |  |
| ML6 | sans_reponse | Quel est le salaire moyen d'un ingénieur en apprentissage automatique ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 22,7 s |  |
| MAR1 | definition | À quoi reconnaît-on un riad ? | C'est une maison traditionnelle marocaine articulée autour d'une cour centrale. (p. 7) | Un riad est décrit comme un lieu de luxe et de raffinement, souvent possédé par des célébrités, situé en plein cœur de la Medina de Marrakech. | La ville s'oriente désormais vers le tourisme de luxe. Marrakech est en effet devenue une des destinations favorites pour les célébrités françaises qui aiment son charme préservé qui sait allier luxe, raffinement et authenticité. La ville a ainsi été qualifiée de « rêve des mille-et-une nuits » par Arielle Dombasle. De nombreuses stars internationales possèdent leur riad privé en plein cœur de la Médina ou une villa à la Palmeraie. | 15 | 5 | non | 29,8 s |  |
| MAR2 | chiffre | Combien de touristes se sont rendus dans la ville en 2019 ? | Près de trois millions de visiteurs. (p. 1) | En 2019, près de trois millions de visiteurs ont été accueillis à Marrakech. | en 2019 près de trois millions de visiteurs. | 1 | 3 | oui | 17,1 s |  |
| MAR6 | sans_reponse | Combien de lignes de tramway desservent la ville ? | Pas de réponse dans le document | Le texte indique que Marrakech dispose d'un réseau de lignes classiques desservant les villes du nord du pays, ce qui implique qu'il y a au moins plusieurs lignes de tramway. | Marrakech dispose d'un réseau de lignes classique qui la relie avec les villes de nord du pays (Casablanca, Rabat, Fès, Tanger. | 14 | — | — | 20,6 s |  |
| MAR7 | sans_reponse | Quelle est la hauteur du minaret de la Koutoubia ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 16,8 s |  |
| EAU1 | definition | Comment nomme-t-on la couche du sous-sol non gorgée d'eau située au-dessus des nappes ? | La zone vadose. (p. 2) | La partie du sous-sol non saturée, entre la surface et les nappes phréatiques. | partie du sous-sol non saturée, entre la surface et les nappes phréatiques. | 2 | 1 | oui | 18,9 s |  |
| EAU2 | chiffre | Quelle proportion de son eau notre planète a-t-elle perdue depuis sa formation ? | Un quart. (p. 4) | *Abstention* | — | — | absent du top 5 | — | 20,2 s |  |
| EAU3 | condition | À quelle condition peut-on pomper dans une nappe sans dommage ? | Si le prélèvement respecte le quota d'eau apportée par les pluies qui atteindra la nappe. (p. 3) | Selon le passage S2, on peut pomper dans une nappe sans dommage si la rechargement de la nappe se fait de plusieurs décennies voire de plusieurs siècles, comme c'est le cas pour les nappes profondes. | Il est à noter que les nappes profondes sont rechargées par la météo de plusieurs décennies voire de plusieurs siècles et que les nappes superficielles se rechargent en général très rapidement (quelques jours, quelques mois ou quelques années | 3 | 2 | oui | 24,3 s |  |
| EAU6 | sans_reponse | Quelle est la profondeur moyenne des océans ? | Pas de réponse dans le document | Le temps de résidence de l'eau dans les océans est de 3 200 ans. | Le cycle naturel de l’eau. Le temps de résidence de l'eau est en moyenne de 9 jours dans l'atmosphère, de quelques mois dans les sols et dans le réseau hydrographique, de quelques dizaines d'années dans les lacs et les glaciers de montagne, de 3 200 ans dans les océans, de 10 000 ans dans les nappes d'eaux souterraines profondes et de 20 000 ans dans la calotte glaciaire antarctique | 1, 2 | — | — | 28,0 s |  |
| CAD3 | condition | Dans quel cas l'utilisateur doit-il être informé des données envoyées à l'extérieur ? | Si une API externe est retenue pour les embeddings ou le LLM. (p. 3) | Selon le passage S1, l'utilisateur doit être informé des données envoyées à l'extérieur si une API externe est utilisée pour les embeddings ou le LLM. Les données transmises seront indiquées avant le traitement. | Si une API externe est retenue pour les embeddings ou le LLM, les données transmises seront indiquées avant traitement ; les essais utiliseront des documents publics ou non sensibles. | 3 | 1 | oui | 22,4 s |  |
| CAD4 | explication | Pourquoi un nouveau document doit-il être préparé avant toute nouvelle question ? | Afin d'éviter un mélange de sources. (p. 5) | Un nouveau document doit être préparé avant toute nouvelle question pour éviter un mélange de sources, comme le précise le passage S1. | 9. Nouveau document et réinitialisation. Le chargement d’un autre PDF supprimera l’ancien index, les fichiers temporaires et les échanges associés. Le nouveau document sera préparé avant toute nouvelle interrogation, afin d’éviter un mélange de sources. | 5 | 1 | oui | 22,1 s |  |
| CAD6 | sans_reponse | Quelle carte graphique faut-il pour faire fonctionner l'application ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 20,9 s |  |
