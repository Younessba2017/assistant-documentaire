# Évaluation de la recherche — lot dev

Date : 2026-11-17 20:04 · commit : 58fb6d7

Réglage : passages de 350 tokens, chevauchement 50, recherche E5 seule, passages de références conservées, 3 passages transmis, modèle qwen2.5:3b (num_ctx 8192, température 0.1).

## Documents

| Document | Pages | Passages indexés | Passages de références exclus | Préparation |
|---|---|---|---|---|
| ML | 27 | 94 | 0 | 57,8 s |
| MAR | 28 | 97 | 0 | 24,5 s |
| EAU | 5 | 25 | 0 | 6,5 s |
| CAD | 7 | 15 | 0 | 3,9 s |

## Mesures

| Mesure | Résultat |
|---|---|
| Passage attendu dans les 3 premiers résultats | 4 / 10 (40 %) |
| Passage attendu dans les 5 premiers résultats | 7 / 10 (70 %) |
| Rang réciproque moyen (sur 5 résultats) | 0.398 |

## Questions

| Id | Question | Page attendue | Rang du passage attendu | Top 3 | Top 5 | 5 premiers résultats (passage : pages) |
|---|---|---|---|---|---|---|
| ML1 | Comment appelle-t-on la tâche qui regroupe des observations ressemblantes sans connaître les groupes à l'avance ? | 5 | 1 | oui | oui | 11 : 5, 82 : 24, 12 : 5, 91 : 26-27, 92 : 27 |
| ML4 | Dans quel cas les méthodes classiques font-elles souvent mieux que les réseaux profonds ? | 11 | 5 | non | oui | 31 : 12, 22 : 8, 30 : 11-12, 25 : 9-10, 29 : 11 |
| ML5 | Pourquoi une carte graphique calcule-t-elle plus vite qu'un processeur ordinaire pour ce type de modèles ? | 12 | 1 | oui | oui | 31 : 12, 46 : 16-17, 45 : 16, 40 : 14-15, 78 : 24 |
| MAR1 | À quoi reconnaît-on un riad ? | 7 | 4 | non | oui | 51 : 15, 28 : 8, 1 : 1, 24 : 7, 34 : 10 |
| MAR2 | Combien de touristes se sont rendus dans la ville en 2019 ? | 1 | absent du top 5 | non | non | 52 : 15, 53 : 15-16, 51 : 15, 17 : 5, 93 : 27 |
| EAU1 | Comment nomme-t-on la couche du sous-sol non gorgée d'eau située au-dessus des nappes ? | 2 | 5 | non | oui | 23 : 5, 22 : 5, 12 : 3, 21 : 5, 7 : 2 |
| EAU2 | Quelle proportion de son eau notre planète a-t-elle perdue depuis sa formation ? | 4 | 3 | oui | oui | 1 : 1, 21 : 5, 13 : 3-4, 20 : 4-5, 15 : 4 |
| EAU3 | À quelle condition peut-on pomper dans une nappe sans dommage ? | 3 | absent du top 5 | non | non | 10 : 3, 9 : 3, 12 : 3, 18 : 4, 21 : 5 |
| CAD3 | Dans quel cas l'utilisateur doit-il être informé des données envoyées à l'extérieur ? | 3 | absent du top 5 | non | non | 2 : 2-3, 6 : 4, 3 : 3, 8 : 5, 5 : 4 |
| CAD4 | Pourquoi un nouveau document doit-il être préparé avant toute nouvelle question ? | 5 | 1 | oui | oui | 9 : 5, 6 : 4, 5 : 4, 3 : 3, 2 : 2-3 |
