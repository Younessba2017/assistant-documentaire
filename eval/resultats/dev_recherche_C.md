# Évaluation de la recherche — lot dev

Date : 2026-11-17 20:07 · commit : 58fb6d7

Réglage : passages de 350 tokens, chevauchement 50, recherche hybride (E5 + BM25, fusion RRF), passages de références exclues, 3 passages transmis, modèle qwen2.5:3b (num_ctx 8192, température 0.1).

Paramètres modifiés pour cette évaluation : EXCLUDE_REFERENCES=True, HYBRID_SEARCH=True.

## Documents

| Document | Pages | Passages indexés | Passages de références exclus | Préparation |
|---|---|---|---|---|
| ML | 27 | 57 | 37 | 52,5 s |
| MAR | 28 | 68 | 29 | 19,5 s |
| EAU | 5 | 16 | 9 | 5,6 s |
| CAD | 7 | 15 | 0 | 3,9 s |

## Mesures

| Mesure | Résultat |
|---|---|
| Passage attendu dans les 3 premiers résultats | 6 / 10 (60 %) |
| Passage attendu dans les 5 premiers résultats | 9 / 10 (90 %) |
| Rang réciproque moyen (sur 5 résultats) | 0.482 |

## Questions

| Id | Question | Page attendue | Rang du passage attendu | Top 3 | Top 5 | 5 premiers résultats (passage : pages) |
|---|---|---|---|---|---|---|
| ML1 | Comment appelle-t-on la tâche qui regroupe des observations ressemblantes sans connaître les groupes à l'avance ? | 5 | 1 | oui | oui | 11 : 5, 12 : 5, 13 : 5-6, 8 : 4, 1 : 1-2 |
| ML4 | Dans quel cas les méthodes classiques font-elles souvent mieux que les réseaux profonds ? | 11 | 3 | oui | oui | 31 : 12, 22 : 8, 29 : 11, 25 : 9-10, 23 : 8 |
| ML5 | Pourquoi une carte graphique calcule-t-elle plus vite qu'un processeur ordinaire pour ce type de modèles ? | 12 | 5 | non | oui | 45 : 16, 40 : 14-15, 39 : 14, 35 : 13, 31 : 12 |
| MAR1 | À quoi reconnaît-on un riad ? | 7 | 5 | non | oui | 51 : 15, 44 : 13, 28 : 8, 1 : 1, 24 : 7 |
| MAR2 | Combien de touristes se sont rendus dans la ville en 2019 ? | 1 | absent du top 5 | non | non | 52 : 15, 53 : 15-16, 51 : 15, 17 : 5, 16 : 5 |
| EAU1 | Comment nomme-t-on la couche du sous-sol non gorgée d'eau située au-dessus des nappes ? | 2 | 1 | oui | oui | 7 : 2, 12 : 3, 6 : 2, 5 : 2, 13 : 3-4 |
| EAU2 | Quelle proportion de son eau notre planète a-t-elle perdue depuis sa formation ? | 4 | 2 | oui | oui | 1 : 1, 13 : 3-4, 14 : 4, 10 : 3, 0 : 1 |
| EAU3 | À quelle condition peut-on pomper dans une nappe sans dommage ? | 3 | 3 | oui | oui | 10 : 3, 9 : 3, 8 : 2-3, 12 : 3, 13 : 3-4 |
| CAD3 | Dans quel cas l'utilisateur doit-il être informé des données envoyées à l'extérieur ? | 3 | 4 | non | oui | 2 : 2-3, 1 : 2, 3 : 3, 4 : 3-4, 13 : 7 |
| CAD4 | Pourquoi un nouveau document doit-il être préparé avant toute nouvelle question ? | 5 | 1 | oui | oui | 9 : 5, 6 : 4, 5 : 4, 1 : 2, 8 : 5 |
