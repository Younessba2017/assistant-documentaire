# Évaluation — lot dev

Date : 2026-11-17 20:19 · commit : 39f08e5

Réglage : passages de 350 tokens, chevauchement 50, recherche hybride (E5 + BM25, fusion RRF), passages de références exclues, 3 passages transmis, modèle qwen2.5:3b (num_ctx 8192, température 0.1).

Paramètres modifiés pour cette évaluation : EXCLUDE_REFERENCES=True, HYBRID_SEARCH=True.

## Documents

| Document | Pages | Passages indexés | Passages de références exclus | Préparation |
|---|---|---|---|---|
| ML | 27 | 57 | 37 | 54,0 s |
| MAR | 28 | 68 | 29 | 10,7 s |
| EAU | 5 | 16 | 9 | 2,2 s |
| CAD | 7 | 15 | 0 | 1,8 s |

## Mesures

| Mesure | Résultat |
|---|---|
| Passage attendu dans les 3 premiers résultats | 6 / 10 (60 %) |
| Passage attendu dans les 5 premiers résultats | 9 / 10 (90 %) |
| Abstentions correctes (questions sans réponse) | 3 / 5 (60 %) |
| Réponses données à des questions sans réponse | 2 / 5 (40 %) |
| Abstentions à tort (questions avec réponse) | 2 / 10 (20 %) |
| Références valides (réponses données) | 10 / 10 (100 %) |
| Passage attendu cité (réponses aux questions avec réponse) | 3 / 8 (38 %) |
| Erreurs techniques | 0 / 15 (0 %) |
| Temps de réponse médian (recherche et génération) | 36,3 s |
| Temps de réponse maximal | 57,8 s |
| Taille médiane du prompt (tokens comptés par Ollama) | 1314 |

La justesse des réponses se juge à la main : colonne « Juste ? » à remplir.

## Questions

| Id | Type | Question | Réponse attendue | Réponse obtenue | Extrait vérifié | Pages citées | Rang du passage attendu | Passage attendu cité | Temps | Juste ? |
|---|---|---|---|---|---|---|---|---|---|---|
| ML1 | definition | Comment appelle-t-on la tâche qui regroupe des observations ressemblantes sans connaître les groupes à l'avance ? | Le partitionnement de données (clustering). (p. 5) | Le problème du partitionnement de données est généralement appelé clustering en anglais. | Le problème du partitionnement de données (clustering en anglais) est l'exemple le plus commun d'apprentissage non supervisé : il consiste à identifier des groupes d'observations similaires, sans que le nombre ni la nature de ces groupes n'aient été prédéterminés. | 5 | 1 | oui | 38,8 s |  |
| ML4 | condition | Dans quel cas les méthodes classiques font-elles souvent mieux que les réseaux profonds ? | Pour les petits jeux de données tabulaires (moins de 10 000 exemples). (p. 11) | Les méthodes classiques d'apprentissage font souvent mieux que les réseaux profonds dans les cas où les données sont simples, comme dans les jeux de données tabulaires contenant des variables numériques ou catégoriques, contrairement aux images, sons ou textes où les approches classiques souffrent rapidement du problème de la dimension. | De telles données sont en effet plus « simples » que des images, des sons ou des textes, pour lesquels à l'inverse les approches d'apprentissage classiques souffrent plus vite du fléau de la dimension. | 11 | 3 | oui | 36,9 s |  |
| ML5 | explication | Pourquoi une carte graphique calcule-t-elle plus vite qu'un processeur ordinaire pour ce type de modèles ? | Parce qu'un GPU est constitué de centaines voire de milliers d'unités de calcul parallèle, et que le calcul matriciel des réseaux de neurones est massivement parallélisable. (p. 12) | Les processeurs graphiques sont composés de multiples unités arithmétiques et logiques qui opèrent en parallèle, ce qui permet de calculer plus rapidement les opérations nécessaires pour l'entraînement de réseaux de neurones. | ces opérations peuvent être effectuées plus rapidement sur des processeurs graphiques , qui sont composés de multiples unités arithmétiques et logiques opérant en parallèle. | 16 | 5 | non | 33,0 s |  |
| ML6 | sans_reponse | Quel est le salaire moyen d'un ingénieur en apprentissage automatique ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 33,3 s |  |
| MAR1 | definition | À quoi reconnaît-on un riad ? | C'est une maison traditionnelle marocaine articulée autour d'une cour centrale. (p. 7) | Un riad est décrit comme un lieu de luxe et de raffinement, souvent possédé par des célébrités internationales, en plein cœur de la Medina ou à la Palmeraie. | La ville est un haut-lieu touristique, plus de deux millions de touristes chaque année. Elle est également le point de départ de nombreuses excursions pour les randonneurs désireux de parcourir l'Atlas ou le désert plus au sud. La ville s'oriente désormais vers le tourisme de luxe. Marrakech est en effet devenue une des destinations favorites pour les célébrités françaises qui aiment son charme préservé qui sait allier luxe, raffinement et authenticité. La ville a ainsi été qualifiée de « rêve des mille-et-une nuits » par Arielle Dombasle. De nombreuses stars internationales possèdent leur riad privé en plein cœur de la Médina ou une villa à la Palmeraie. | 15 | 5 | non | 47,2 s |  |
| MAR2 | chiffre | Combien de touristes se sont rendus dans la ville en 2019 ? | Près de trois millions de visiteurs. (p. 1) | En 2019, il y avait environ 266 075 x 100 / 106 = 2520 touristes en mai, ce qui est une estimation basée sur l'augmentation de 63% en 2023. | Le nombre d'arrivées touristiques a atteint 266 075 en mai 2023, marquant une augmentation de 63% par rapport à mai 2019. | 15 | absent du top 5 | non | 38,2 s |  |
| MAR6 | sans_reponse | Combien de lignes de tramway desservent la ville ? | Pas de réponse dans le document | Le texte indique qu'il y a trois gares de RER à Marrakech : Marrakech-Guéliz et deux nouvelles gares. | Un réseau de RER (Réseau express régional) relie Marrakech et Ben Guerir et dispose de plusieurs gares dont trois à Marrakech: Marrakech-Guéliz et les deux nouvelles gares de Marrakech-Palmerie et Stade de Marrakech. | 14 | — | — | 37,3 s |  |
| MAR7 | sans_reponse | Quelle est la hauteur du minaret de la Koutoubia ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 32,2 s |  |
| EAU1 | definition | Comment nomme-t-on la couche du sous-sol non gorgée d'eau située au-dessus des nappes ? | La zone vadose. (p. 2) | *Abstention* | — | — | 1 | — | 30,7 s |  |
| EAU2 | chiffre | Quelle proportion de son eau notre planète a-t-elle perdue depuis sa formation ? | Un quart. (p. 4) | *Abstention* | — | — | 2 | — | 35,2 s |  |
| EAU3 | condition | À quelle condition peut-on pomper dans une nappe sans dommage ? | Si le prélèvement respecte le quota d'eau apportée par les pluies qui atteindra la nappe. (p. 3) | Selon le passage S2, il est possible de pomper dans une nappe sans dommage si l'irrigation est faite par des systèmes d'aspersion ou de goutte à goutte, qui consomment moins d'eau que l'irrigation par canaux. De plus, l'exemple donné de Provence montre que cette méthode peut non seulement apporter de l'eau dans des milieux en déficit, mais aussi réelimenter fortement des nappes phréatiques. | L'irrigation par des canaux ou par recouvrement est une méthode qui utilise le détournement de l'eau et l'apport d'eau en grande quantité sur une durée très courte. Cette méthode consomme beaucoup d'eau, contrairement à des systèmes d'aspersion (pivots, enrouleurs, quadrillage, etc.) ou de goutte à goutte qui apportent l'eau en plus faible quantité. Un exemple fort d'irrigation par canaux est celui qui a entraîné la baisse du débit des fleuves et l'assèchement de la mer d'Aral. Toutefois cette méthode d'irrigation a prouvé qu'elle peut apporter de l'eau dans des milieux en déficit naturel, voire de réalimenter fortement des nappes phréatiques comme en Provence ou ce système ancestral réalimente en permanence les masses d'eau souterraines. | 3 | 3 | non | 57,8 s |  |
| EAU6 | sans_reponse | Quelle est la profondeur moyenne des océans ? | Pas de réponse dans le document | L'extrait ne fournit aucune information sur la profondeur moyenne des océans. | l'eau salée liquide des océans, de loin le réservoir le plus important | 1 | — | — | 29,8 s |  |
| CAD3 | condition | Dans quel cas l'utilisateur doit-il être informé des données envoyées à l'extérieur ? | Si une API externe est retenue pour les embeddings ou le LLM. (p. 3) | Selon le passage S2, l'utilisateur doit être informé des données envoyées à l'extérieur lorsque la réponse est basée sur une citation, mais où cette citation ne suffit pas à garantir que la réponse respecte le sens de la source. Cela signifie qu'il doit être informé lorsque la réponse est plausible mais non étayée par des preuves documentaires suffisantes. | La présence d’une citation ne garantira pas, à elle seule, que la réponse respecte le sens de la source. | 2 | 4 | non | 37,9 s |  |
| CAD4 | explication | Pourquoi un nouveau document doit-il être préparé avant toute nouvelle question ? | Afin d'éviter un mélange de sources. (p. 5) | Un nouveau document doit être préparé avant toute nouvelle question pour éviter un mélange de sources, comme le précise l'extrait de S1. | Le chargement d’un autre PDF supprimera l’ancien index, les fichiers temporaires et les échanges associés. Le nouveau document sera préparé avant toute nouvelle interrogation, afin d’éviter un mélange de sources. | 5 | 1 | oui | 36,3 s |  |
| CAD6 | sans_reponse | Quelle carte graphique faut-il pour faire fonctionner l'application ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 31,6 s |  |
