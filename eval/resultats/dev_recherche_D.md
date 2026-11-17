# Évaluation de la recherche — lot dev

Date : 2026-11-17 20:09 · commit : 58fb6d7

Réglage : passages de 200 tokens, chevauchement 30, recherche hybride (E5 + BM25, fusion RRF), passages de références exclues, 3 passages transmis, modèle qwen2.5:3b (num_ctx 8192, température 0.1).

Paramètres modifiés pour cette évaluation : EXCLUDE_REFERENCES=True, HYBRID_SEARCH=True, CHUNK_SIZE=200, CHUNK_OVERLAP=30.

## Documents

| Document | Pages | Passages indexés | Passages de références exclus | Préparation |
|---|---|---|---|---|
| ML | 27 | 110 | 71 | 51,0 s |
| MAR | 28 | 128 | 57 | 20,8 s |
| EAU | 5 | 32 | 14 | 6,0 s |
| CAD | 7 | 29 | 0 | 4,5 s |

## Mesures

| Mesure | Résultat |
|---|---|
| Passage attendu dans les 3 premiers résultats | 7 / 10 (70 %) |
| Passage attendu dans les 5 premiers résultats | 8 / 10 (80 %) |
| Rang réciproque moyen (sur 5 résultats) | 0.553 |

## Questions

| Id | Question | Page attendue | Rang du passage attendu | Top 3 | Top 5 | 5 premiers résultats (passage : pages) |
|---|---|---|---|---|---|---|
| ML1 | Comment appelle-t-on la tâche qui regroupe des observations ressemblantes sans connaître les groupes à l'avance ? | 5 | 1 | oui | oui | 22 : 5, 16 : 4, 23 : 5, 18 : 4, 39 : 7 |
| ML4 | Dans quel cas les méthodes classiques font-elles souvent mieux que les réseaux profonds ? | 11 | 2 | oui | oui | 58 : 11-12, 55 : 11, 49 : 9-10, 47 : 9, 48 : 9 |
| ML5 | Pourquoi une carte graphique calcule-t-elle plus vite qu'un processeur ordinaire pour ce type de modèles ? | 12 | absent du top 5 | non | non | 86 : 16, 76 : 14, 67 : 13, 55 : 11, 66 : 13 |
| MAR1 | À quoi reconnaît-on un riad ? | 7 | 5 | non | oui | 98 : 15, 97 : 15, 83 : 13, 84 : 13, 46 : 7 |
| MAR2 | Combien de touristes se sont rendus dans la ville en 2019 ? | 1 | 3 | oui | oui | 100 : 15, 31 : 5, 2 : 1, 97 : 15, 3 : 1 |
| EAU1 | Comment nomme-t-on la couche du sous-sol non gorgée d'eau située au-dessus des nappes ? | 2 | 1 | oui | oui | 13 : 2, 14 : 2, 12 : 2, 9 : 2, 23 : 3 |
| EAU2 | Quelle proportion de son eau notre planète a-t-elle perdue depuis sa formation ? | 4 | absent du top 5 | non | non | 3 : 1, 26 : 4, 29 : 4, 1 : 1, 19 : 3 |
| EAU3 | À quelle condition peut-on pomper dans une nappe sans dommage ? | 3 | 2 | oui | oui | 18 : 3, 16 : 3, 36 : 4, 23 : 3, 17 : 3 |
| CAD3 | Dans quel cas l'utilisateur doit-il être informé des données envoyées à l'extérieur ? | 3 | 1 | oui | oui | 8 : 3, 26 : 7, 4 : 2-3, 5 : 3, 0 : 1-2 |
| CAD4 | Pourquoi un nouveau document doit-il être préparé avant toute nouvelle question ? | 5 | 1 | oui | oui | 17 : 5, 11 : 4, 15 : 5, 13 : 4, 5 : 3 |
