# Optimisation des hyperparamètres — Tâche 5 (Partie B)

## Protocole

- Outil : Optuna 5.1.0, échantillonneur TPE (2 essais d'initialisation), élagage MedianPruner (2 essais d'initialisation, 5 époques de chauffe).
- Budget fixe : 8 essais par configuration × 3 configurations = 24 essais ; au plus 25 époques par essai, patience 8, graine de recherche 42.
- Données utilisées : train uniquement pour l'entraînement, validation uniquement pour l'objectif et l'early stopping. Le split test n'est jamais chargé dans cette étape.
- Train : 4595 jours dont 15 jours image ; validation : 1096 jours dont 0 jours image.
- Confirmation du meilleur essai : ré-entraînement sur les graines [42, 43, 44] en validation.

## Espace de recherche

| Hyperparamètre | Type | Domaine |
|---|---|---|
| learning_rate | log_uniform | [0.0001 ; 0.005] |
| learning_rate_encodeur | log_uniform | [1e-05 ; 0.002] |
| taille_lot | catégoriel | [32, 64, 128] |
| weight_decay | log_uniform | [1e-06 ; 0.01] |
| dropout_a | uniform | [0.0 ; 0.4] |
| cache_a | catégoriel | [16, 32, 64] |
| epoques_gel_encodeurs | catégoriel | [0, 3, 5, 10] |
| modality_dropout (fusion_simple) | uniform | [0.0 ; 0.4] |
| poids_perte_auxiliaire (fusion_simple) | catégoriel | [0.0, 0.1, 0.3, 1.0] |

Justification : les taux d'apprentissage des têtes/fusion et des encodeurs sont séparés ; la taille de lot, la dimension de la représentation A, le dropout, le weight decay et la durée de gel des encodeurs sont communs. La fusion simple ajoute le modality dropout et le poids de la perte auxiliaire. La fusion retenue n'a pas de paramètre de fusion appris (beta est calibré sur les jours image du train) et aucun jour image n'est présent en validation : ses hyperparamètres propres à B ne sont donc pas optimisés sur la validation.

## Résultats par configuration

### Unimodal A

- Essais : 8 (3 complétés, 5 élagués).
- Meilleur essai : n° 0, RMSE validation 0.0526 m.
- Confirmation validation : RMSE 0.0527 ± 0.0016 m ; MAE 0.0335 ± 0.0017 m.
- Run MLflow parent : `9dd610576373472f8bd660bb2120c9b5`.

Meilleurs hyperparamètres :

| Hyperparamètre | Valeur |
|---|---|
| learning_rate | 0.00043284502212938834 |
| learning_rate_encodeur | 0.0015403596595019247 |
| taille_lot | 32 |
| weight_decay | 4.207053950287936e-06 |
| dropout_a | 0.023233444867279785 |
| cache_a | 16 |
| epoques_gel_encodeurs | 3 |

Importance des hyperparamètres (Optuna) :

| Hyperparamètre | Importance |
|---|---:|
| learning_rate_encodeur | 0.3924 |
| dropout_a | 0.2902 |
| learning_rate | 0.1644 |
| weight_decay | 0.1495 |
| taille_lot | 0.0014 |
| cache_a | 0.0014 |
| epoques_gel_encodeurs | 0.0007 |

Sensibilité observée (essais complétés) :

- `learning_rate_encodeur` : valeur la plus favorable observée `0.0015403596595019247` (RMSE moyen validation 0.0526 m sur 1 essai(s)).
- `dropout_a` : valeur la plus favorable observée `0.023233444867279785` (RMSE moyen validation 0.0526 m sur 1 essai(s)).
- `learning_rate` : valeur la plus favorable observée `0.00043284502212938834` (RMSE moyen validation 0.0526 m sur 1 essai(s)).

Historique complet : voir `reports/optimisation_t5.json` et les figures de `reports/optimisation_plots`.

| Essai | État | RMSE validation (m) | Meilleure époque | Durée (s) |
|---:|---|---:|---:|---:|
| 0 | COMPLETE | 0.052570 | 23 | 26.99 |
| 1 | COMPLETE | 0.805595 | 25 | 11.51 |
| 2 | COMPLETE | 0.056213 | 22 | 19.50 |
| 3 | PRUNED | n/a | n/a | n/a |
| 4 | PRUNED | n/a | n/a | n/a |
| 5 | PRUNED | n/a | n/a | n/a |
| 6 | PRUNED | n/a | n/a | n/a |
| 7 | PRUNED | n/a | n/a | n/a |

Lecture : seuls 3 essais sur 8 sont allés au bout (les autres ont été élagués tôt par MedianPruner). L'importance et la sensibilité ci-dessus sont donc indicatives et ne suffisent pas à conclure sur les hyperparamètres les plus influents ; pour les paramètres continus, chaque essai complété a en outre une valeur unique, d'où des groupes de taille 1.

### Fusion simple

- Essais : 8 (3 complétés, 5 élagués).
- Meilleur essai : n° 2, RMSE validation 0.0520 m.
- Confirmation validation : RMSE 0.0518 ± 0.0008 m ; MAE 0.0341 ± 0.0017 m.
- Run MLflow parent : `2e54f393b1524b76bba05ebda9d96ebb`.

Meilleurs hyperparamètres :

| Hyperparamètre | Valeur |
|---|---|
| learning_rate | 0.00020543780856482544 |
| learning_rate_encodeur | 0.0012500060878010931 |
| taille_lot | 32 |
| weight_decay | 4.2172054034814335e-06 |
| dropout_a | 0.10462368443034362 |
| cache_a | 16 |
| epoques_gel_encodeurs | 3 |
| modality_dropout | 0.08414523760587769 |
| poids_perte_auxiliaire | 0.3 |

Importance des hyperparamètres (Optuna) :

| Hyperparamètre | Importance |
|---|---:|
| modality_dropout | 0.2896 |
| dropout_a | 0.2624 |
| weight_decay | 0.1590 |
| learning_rate | 0.1451 |
| learning_rate_encodeur | 0.1403 |
| poids_perte_auxiliaire | 0.0011 |
| taille_lot | 0.0010 |
| cache_a | 0.0010 |
| epoques_gel_encodeurs | 0.0005 |

Sensibilité observée (essais complétés) :

- `modality_dropout` : valeur la plus favorable observée `0.08414523760587769` (RMSE moyen validation 0.0520 m sur 1 essai(s)).
- `dropout_a` : valeur la plus favorable observée `0.10462368443034362` (RMSE moyen validation 0.0520 m sur 1 essai(s)).
- `weight_decay` : valeur la plus favorable observée `4.2172054034814335e-06` (RMSE moyen validation 0.0520 m sur 1 essai(s)).

Historique complet : voir `reports/optimisation_t5.json` et les figures de `reports/optimisation_plots`.

| Essai | État | RMSE validation (m) | Meilleure époque | Durée (s) |
|---:|---|---:|---:|---:|
| 0 | COMPLETE | 0.054271 | 25 | 31.44 |
| 1 | COMPLETE | 0.135937 | 25 | 9.24 |
| 2 | COMPLETE | 0.051979 | 24 | 31.56 |
| 3 | PRUNED | n/a | n/a | n/a |
| 4 | PRUNED | n/a | n/a | n/a |
| 5 | PRUNED | n/a | n/a | n/a |
| 6 | PRUNED | n/a | n/a | n/a |
| 7 | PRUNED | n/a | n/a | n/a |

Lecture : seuls 3 essais sur 8 sont allés au bout (les autres ont été élagués tôt par MedianPruner). L'importance et la sensibilité ci-dessus sont donc indicatives et ne suffisent pas à conclure sur les hyperparamètres les plus influents ; pour les paramètres continus, chaque essai complété a en outre une valeur unique, d'où des groupes de taille 1.

### Fusion retenue

- Essais : 8 (3 complétés, 5 élagués).
- Meilleur essai : n° 0, RMSE validation 0.0526 m.
- Confirmation validation : RMSE 0.0527 ± 0.0016 m ; MAE 0.0335 ± 0.0017 m.
- Run MLflow parent : `3782eb7bf48947669c69bf14daf41f49`.

Meilleurs hyperparamètres :

| Hyperparamètre | Valeur |
|---|---|
| learning_rate | 0.00043284502212938834 |
| learning_rate_encodeur | 0.0015403596595019247 |
| taille_lot | 32 |
| weight_decay | 4.207053950287936e-06 |
| dropout_a | 0.023233444867279785 |
| cache_a | 16 |
| epoques_gel_encodeurs | 3 |

Importance des hyperparamètres (Optuna) :

| Hyperparamètre | Importance |
|---|---:|
| learning_rate_encodeur | 0.3924 |
| dropout_a | 0.2902 |
| learning_rate | 0.1644 |
| weight_decay | 0.1495 |
| taille_lot | 0.0014 |
| cache_a | 0.0014 |
| epoques_gel_encodeurs | 0.0007 |

Sensibilité observée (essais complétés) :

- `learning_rate_encodeur` : valeur la plus favorable observée `0.0015403596595019247` (RMSE moyen validation 0.0526 m sur 1 essai(s)).
- `dropout_a` : valeur la plus favorable observée `0.023233444867279785` (RMSE moyen validation 0.0526 m sur 1 essai(s)).
- `learning_rate` : valeur la plus favorable observée `0.00043284502212938834` (RMSE moyen validation 0.0526 m sur 1 essai(s)).

Historique complet : voir `reports/optimisation_t5.json` et les figures de `reports/optimisation_plots`.

| Essai | État | RMSE validation (m) | Meilleure époque | Durée (s) |
|---:|---|---:|---:|---:|
| 0 | COMPLETE | 0.052570 | 23 | 28.98 |
| 1 | COMPLETE | 0.805595 | 25 | 23.54 |
| 2 | COMPLETE | 0.056213 | 22 | 29.54 |
| 3 | PRUNED | n/a | n/a | n/a |
| 4 | PRUNED | n/a | n/a | n/a |
| 5 | PRUNED | n/a | n/a | n/a |
| 6 | PRUNED | n/a | n/a | n/a |
| 7 | PRUNED | n/a | n/a | n/a |

Lecture : seuls 3 essais sur 8 sont allés au bout (les autres ont été élagués tôt par MedianPruner). L'importance et la sensibilité ci-dessus sont donc indicatives et ne suffisent pas à conclure sur les hyperparamètres les plus influents ; pour les paramètres continus, chaque essai complété a en outre une valeur unique, d'où des groupes de taille 1.

## Lecture, équité et limites

- Aucun jour image en validation (0) : la fusion retenue se réduit à y_A (a = 0, beta inactif) et la fusion simple n'utilise que son jeton d'absence pour B. Les scores de validation ne mesurent donc pas l'apport de la modalité B ; Unimodal A et Fusion retenue partagent le même espace commun, le même objectif et la même graine, ce qui explique qu'ils retrouvent les mêmes essais et les mêmes scores de validation.
- Équité : les configurations optimisées (Unimodal A, Fusion simple, Fusion retenue) ont reçu exactement le même budget (même nombre d'essais, mêmes époques max, même patience, même graine, même échantillonneur TPE et même élagueur), sur les mêmes données de train et de validation. Les baselines sans hyperparamètre (persistance) ou résolues par moindres carrés (régression linéaire exacte) ne demandent pas de réglage ; la régression linéaire torch conserve les réglages T4.
- L'optimisation porte uniquement sur la validation ; aucun score de test n'est calculé dans cette étape.
- Unimodal B n'est pas optimisé ici : il n'y a aucun jour image en validation et son protocole T4 est un leave-one-out sur les jours image du train (15 jours).
- La modalité B étant absente de la validation, les essais ne permettent pas de sélectionner des hyperparamètres propres à B ; seuls les hyperparamètres de A et de la fusion évaluables sur la validation sont recherchés.
