# Model card — modèle final Tâche 5

## Usage prévu
- Prévision du niveau d'eau à Ablon à J+1.
- Entrées : niveau Ablon J, débit amont J, pluie précédente.
- Modalité satellite optionnelle : indicateur scalaire Sentinel s.

## Modèle sélectionné
- Modèle : `fusion_retenue`
- Score de sélection : 0.7840
- RMSE test : 0.0576 m
- Nombre de paramètres : 1242

## Données
- Train : 2007-2019.
- Validation : 2020-2022.
- Test : 2023-2024, n=687.
- 15 jours image dans le train uniquement.

## Performances

| Modèle | RMSE test (m) | Paramètres | p50 CPU (ms) | p95 CPU (ms) |
|---|---:|---:|---:|---:|
| unimodal_a | 0.0585 | 1217 | 0.0273 | 0.0294 |
| fusion_simple | 0.0578 | 1284 | 0.0814 | 0.0988 |
| fusion_retenue | 0.0576 | 1242 | 0.0593 | 0.0621 |

## Robustesse
- Bruit normalisé sur la modalité A testé à 0-100 %.
- Masquage A/B testé à 0-100 %.
- Aucun jour image dans le test : robustesse B limitée.
- Décalage annuel analysé entre 2023 et 2024.

## Explicabilité
- Valeurs de Shapley exactes sur les 15 jours image du train.
- Importance par permutation sur la modalité A.
- Tests de fidélité et sanity check inclus dans les rapports T5.

## Limites et risques
- Une seule station.
- Peu de scènes réelles et forte rareté des images.
- Évaluation B hors test.
- Risque de dégradation sous distributions hydrologiques nouvelles.
- Le modèle ne remplace pas l'avis d'un opérateur.

## Recommandation de déploiement
- Déployer uniquement avec surveillance des données, seuils de dérive et bascule vers le modèle unimodal A si la modalité B devient instable.
