# Évaluation — lot dev

Date : 2026-11-17 19:33 · commit : 7f80b34

Réglage : passages de 350 tokens, chevauchement 50, 3 passages transmis, modèle qwen2.5:3b (num_ctx 8192, température 0.1).

## Documents

| Document | Pages | Passages | Préparation |
|---|---|---|---|
| ML | 27 | 94 | 84,1 s |
| MAR | 28 | 97 | 20,5 s |
| EAU | 5 | 25 | 5,3 s |
| CAD | 7 | 15 | 3,1 s |

## Mesures

| Mesure | Résultat |
|---|---|
| Passage attendu dans les 3 premiers résultats | 4 / 10 (40 %) |
| Passage attendu dans les 5 premiers résultats | 7 / 10 (70 %) |
| Abstentions correctes (questions sans réponse) | 4 / 5 (80 %) |
| Réponses données à des questions sans réponse | 1 / 5 (20 %) |
| Abstentions à tort (questions avec réponse) | 0 / 10 (0 %) |
| Références valides (réponses données) | 11 / 11 (100 %) |
| Passage attendu cité (réponses aux questions avec réponse) | 4 / 10 (40 %) |
| Erreurs techniques | 0 / 15 (0 %) |
| Temps de réponse médian (recherche et génération) | 48,1 s |
| Temps de réponse maximal | 80,6 s |

La justesse des réponses se juge à la main : colonne « Juste ? » à remplir.

## Questions

| Id | Type | Question | Réponse attendue | Réponse obtenue | Extrait vérifié | Pages citées | Rang du passage attendu | Passage attendu cité | Temps | Juste ? |
|---|---|---|---|---|---|---|---|---|---|---|
| ML1 | definition | Comment appelle-t-on la tâche qui regroupe des observations ressemblantes sans connaître les groupes à l'avance ? | Le partitionnement de données (clustering). (p. 5) | La tâche qui regroupe des observations ressemblantes sans connaître les groupes à l'avance s'appelle le partitionnement de données. | Les problèmes les plus courants en apprentissage non supervisé sont le partitionnement de données, la réduction de dimensionnalité, et la détection d'anomalie. | 5 | 1 | oui | 54,1 s |  |
| ML4 | condition | Dans quel cas les méthodes classiques font-elles souvent mieux que les réseaux profonds ? | Pour les petits jeux de données tabulaires (moins de 10 000 exemples). (p. 11) | Les méthodes classiques font souvent mieux que les réseaux profonds lorsque les bases de données sont petites, car elles sont généralement beaucoup plus rapides à entraîner. | Les méthodes classiques sont usuellement beaucoup plus rapides à entraîner que les réseaux profonds (des facteurs 10, 100 ou 1 000 sont possibles), mais lorsque les bases de données sont petites, cet avantage n'est pas toujours significatif. | 12 | 5 | non | 54,7 s |  |
| ML5 | explication | Pourquoi une carte graphique calcule-t-elle plus vite qu'un processeur ordinaire pour ce type de modèles ? | Parce qu'un GPU est constitué de centaines voire de milliers d'unités de calcul parallèle, et que le calcul matriciel des réseaux de neurones est massivement parallélisable. (p. 12) | Une carte graphique (GPU) peut traiter plus de données par seconde que le processeur ordinaire (CPU), ce qui explique qu'elle puisse calculer plus vite pour ce type de modèles. | Les GPU sont également capables d'atteindre des bandes passantes (quantité de données traitées par seconde) bien supérieures à celles des CPU. | 12 | 1 | oui | 38,0 s |  |
| ML6 | sans_reponse | Quel est le salaire moyen d'un ingénieur en apprentissage automatique ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 46,9 s |  |
| MAR1 | definition | À quoi reconnaît-on un riad ? | C'est une maison traditionnelle marocaine articulée autour d'une cour centrale. (p. 7) | Un riad peut être reconnaissable en tant que propriété privée située en plein cœur de la Medina, comme le mentionne l'extrait. | La ville a ainsi été qualifiée de « rêve des mille-et-une nuits » par Arielle Dombasle. De nombreuses stars internationales possèdent leur riad privé en plein cœur de la Médina ou une villa à la Palmeraie. | 15 | 4 | non | 50,4 s |  |
| MAR2 | chiffre | Combien de touristes se sont rendus dans la ville en 2019 ? | Près de trois millions de visiteurs. (p. 1) | En 2019, environ 266 075 touristes se sont rendus dans la ville, ce qui représente une augmentation de 63% par rapport à mai 2019. | Le nombre d'arrivées touristiques a atteint 266 075 en mai 2023, marquant une augmentation de 63% par rapport à mai 2019. | 15 | absent du top 5 | non | 51,3 s |  |
| MAR6 | sans_reponse | Combien de lignes de tramway desservent la ville ? | Pas de réponse dans le document | L'extrait mentionne une ligne à grande vitesse en construction qui relie Marrakech avec d'autres villes principales, mais ne précise pas combien de lignes de tramway desservent la ville. Il est donc impossible de répondre à cette question uniquement à partir de cet extrait. | La ville possède aussi la Ligne à grande vitesse en construction qui la relie avec les villes principales: Casablanca, Rabat, Tanger et Agadir avec une nouvelle gare appelée Marrakech-Palmerie, la gare actuelle changera son nom à Gare Marrakech-Guéliz. | 14 | — | — | 56,2 s |  |
| MAR7 | sans_reponse | Quelle est la hauteur du minaret de la Koutoubia ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 44,3 s |  |
| EAU1 | definition | Comment nomme-t-on la couche du sous-sol non gorgée d'eau située au-dessus des nappes ? | La zone vadose. (p. 2) | La couche du sous-sol non gorgée d'eau située au-dessus des nappes est nommée cycle profond. | Ces deux cycles de l'eau solaire et magmatique, ou atmosphérique et souterrain profond, échangent des volumes d'eau par les geysers, les sources d'eau chaude et minérales qui sont des remontées « directes » du cycle profond dans le cycle atmosphérique. | 3 | 5 | non | 46,8 s |  |
| EAU2 | chiffre | Quelle proportion de son eau notre planète a-t-elle perdue depuis sa formation ? | Un quart. (p. 4) | Selon le passage, notre planète a perdu un quart de son eau depuis sa formation, car les molécules d'eau trop lourdes pour s'échapper dans l'espace peuvent se décomposer en hydrogène et d'oxygène. | Si les molécules d'eau, H2O, sont trop lourdes pour s'échapper directement dans l'espace (voir échappement atmosphérique), elles peuvent se décomposer sous diverses actions chimiques et bio-chimiques en molécules d'oxygène et d'hydrogène (voir méthanogenèse, photosynthèse). L'hydrogène, beaucoup plus léger, s'échappe facilement dans l'espace. La composition chimique de l'atmosphère joue donc un rôle important dans l'histoire de l'eau terrestre. Une nouvelle tendance émerge depuis que le réchauffement climatique est devenu une préoccupation majeure. | 3, 4 | 3 | oui | 66,0 s |  |
| EAU3 | condition | À quelle condition peut-on pomper dans une nappe sans dommage ? | Si le prélèvement respecte le quota d'eau apportée par les pluies qui atteindra la nappe. (p. 3) | Selon le passage S2, il est possible de pomper dans une nappe sans dommage si l'irrigation est faite par des systèmes d'aspersion ou de goutte à goutte, qui consomment moins d'eau, et si l'irrigation est réalisée sur des milieux en déficit naturel ou pour réalimenter fortement des nappes phréatiques. Un exemple est donné de Provence où une méthode ancestrale réalimente en permanence les masses d'eau souterraines. | L'irrigation par des canaux ou par recouvrement est une méthode qui utilise le détournement de l'eau et l'apport d'eau en grande quantité sur une durée très courte. Cette méthode consomme beaucoup d'eau, contrairement à des systèmes d'aspersion (pivots, enrouleurs, quadrillage, etc.) ou de goutte à goutte qui apportent l'eau en plus faible quantité. Un exemple fort d'irrigation par canaux est celui qui a entraîné la baisse du débit des fleuves et l'assèchement de la mer d'Aral. Toutefois cette méthode d'irrigation a prouvé qu'elle peut apporter de l'eau dans des milieux en déficit naturel, voire de réalimenter fortement des nappes phréatiques comme en Provence ou ce système ancestral réalimente en permanence les masses d'eau souterraines. | 3 | absent du top 5 | non | 80,6 s |  |
| EAU6 | sans_reponse | Quelle est la profondeur moyenne des océans ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 38,0 s |  |
| CAD3 | condition | Dans quel cas l'utilisateur doit-il être informé des données envoyées à l'extérieur ? | Si une API externe est retenue pour les embeddings ou le LLM. (p. 3) | L'utilisateur doit être informé des données envoyées à l'extérieur lorsque les passages retrouvés ne permettent pas de répondre. C'est mentionné dans le passage S3 qui indique que l'assistant doit indiquer explicitement si les passages retrouvés ne permettent pas de répondre. | Si les passages retrouvés ne permettent pas de répondre, l’assistant l’indiquera explicitement. | 3 | absent du top 5 | non | 47,4 s |  |
| CAD4 | explication | Pourquoi un nouveau document doit-il être préparé avant toute nouvelle question ? | Afin d'éviter un mélange de sources. (p. 5) | Un nouveau document doit être préparé avant toute nouvelle question pour éviter un mélange de sources, comme le précise l'extrait de S1. | Le chargement d’un autre PDF supprimera l’ancien index, les fichiers temporaires et les échanges associés. Le nouveau document sera préparé avant toute nouvelle interrogation, afin d’éviter un mélange de sources. | 5 | 1 | oui | 48,1 s |  |
| CAD6 | sans_reponse | Quelle carte graphique faut-il pour faire fonctionner l'application ? | Pas de réponse dans le document | *Abstention* | — | — | — | — | 40,4 s |  |
