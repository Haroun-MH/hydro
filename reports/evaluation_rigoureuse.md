# Évaluation rigoureuse — Tâche 5 (Partie A)

## Protocole

- Jeu d'évaluation : test officiel, 2023-01-01 → 2024-12-30, n = 687 jours.
- Les scores par graine sont résumés par moyenne ± écart-type (ddof=0, comme en Tâche 4). Les IC 95 % bootstrap, les métriques par sous-groupe et les tests de Wilcoxon portent sur la prédiction moyennée sur les graines, jour par jour.
- Bootstrap : 2000 rééchantillonnages des jours de test (graine 20261221, IC 95 % par percentiles, même tirage pour tous les modèles).
- Test statistique : test de Wilcoxon bilatéral sur les erreurs absolues appariées par jour de test (seuil 0.05).
- Métriques complémentaires : Biais, R², résultats par régime de niveau et par année. Matrice de confusion, ROC et ECE non applicables à une régression continue sans probabilités.

## Métriques globales sur le test

| Modèle | RMSE par graine (moy. ± é.-t.) | MAE par graine (moy. ± é.-t.) | RMSE prédiction moyennée | IC 95 % RMSE | MAE prédiction moyennée | IC 95 % MAE | Biais (m) | R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unimodal A | 0.0643 ± 0.0020 | 0.0462 ± 0.0017 | 0.0585 | [0.0530 ; 0.0645] | 0.0410 | [0.0379 ; 0.0443] | -0.0113 | 0.7108 |
| Fusion simple | 0.0628 ± 0.0031 | 0.0447 ± 0.0030 | 0.0578 | [0.0520 ; 0.0640] | 0.0394 | [0.0363 ; 0.0430] | -0.0058 | 0.7177 |
| Fusion retenue | 0.0628 ± 0.0014 | 0.0444 ± 0.0005 | 0.0576 | [0.0523 ; 0.0636] | 0.0396 | [0.0365 ; 0.0430] | -0.0055 | 0.7193 |
| Persistance | 0.0596 ± 0.0000 | 0.0383 ± 0.0000 | 0.0596 | [0.0532 ; 0.0667] | 0.0383 | [0.0350 ; 0.0420] | -0.0001 | 0.6999 |
| Régression linéaire exacte | 0.0575 ± 0.0000 | 0.0381 ± 0.0000 | 0.0575 | [0.0514 ; 0.0640] | 0.0381 | [0.0350 ; 0.0417] | -0.0013 | 0.7209 |

## Comparaisons appariées (Wilcoxon)

| Comparaison | Paires | Paires non nulles | W | p-value | Significatif | Diff. moyenne erreurs absolues (m) | Gain MAE (m) | Gain relatif (%) | Sens |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| Fusion retenue vs Unimodal A | 687 | 687 | 105811.5000 | 0.0176 | oui | -0.0014 | 0.0014 | 3.36 | modèle de référence plus précis |
| Fusion retenue vs Fusion simple | 687 | 687 | 114584.0000 | 0.4915 | non | 0.0002 | -0.0002 | -0.48 | modèle comparé plus précis |
| Fusion retenue vs Régression linéaire exacte | 687 | 687 | 107790.0000 | 0.0462 | oui | 0.0015 | -0.0015 | -3.81 | modèle comparé plus précis |

Lecture : une différence moyenne négative signifie que le modèle de référence a des erreurs absolues plus faibles que le modèle comparé ; un gain MAE positif va dans le même sens.

## Métriques par régime de niveau

| Modèle | Régime | n | Part (%) | RMSE | MAE | Biais |
|---|---|---:|---:|---:|---:|---:|
| Unimodal A | bas | 243 | 35.4 | 0.0574 | 0.0413 | 0.0051 |
| Unimodal A | moyen | 141 | 20.5 | 0.0530 | 0.0394 | -0.0159 |
| Unimodal A | haut | 303 | 44.1 | 0.0618 | 0.0414 | -0.0224 |
| Fusion simple | bas | 243 | 35.4 | 0.0583 | 0.0388 | 0.0120 |
| Fusion simple | moyen | 141 | 20.5 | 0.0512 | 0.0381 | -0.0165 |
| Fusion simple | haut | 303 | 44.1 | 0.0603 | 0.0405 | -0.0152 |
| Fusion retenue | bas | 243 | 35.4 | 0.0589 | 0.0401 | 0.0138 |
| Fusion retenue | moyen | 141 | 20.5 | 0.0547 | 0.0405 | -0.0131 |
| Fusion retenue | haut | 303 | 44.1 | 0.0579 | 0.0387 | -0.0174 |
| Persistance | bas | 243 | 35.4 | 0.0637 | 0.0398 | 0.0191 |
| Persistance | moyen | 141 | 20.5 | 0.0532 | 0.0361 | -0.0069 |
| Persistance | haut | 303 | 44.1 | 0.0590 | 0.0381 | -0.0124 |
| Régression linéaire exacte | bas | 243 | 35.4 | 0.0622 | 0.0407 | 0.0269 |
| Régression linéaire exacte | moyen | 141 | 20.5 | 0.0472 | 0.0327 | -0.0054 |
| Régression linéaire exacte | haut | 303 | 44.1 | 0.0579 | 0.0386 | -0.0220 |

## Métriques par année

| Modèle | Année | n | Part (%) | RMSE | MAE | Biais |
|---|---|---:|---:|---:|---:|---:|
| Unimodal A | 2023 | 365 | 53.1 | 0.0515 | 0.0374 | -0.0092 |
| Unimodal A | 2024 | 322 | 46.9 | 0.0656 | 0.0451 | -0.0138 |
| Fusion simple | 2023 | 365 | 53.1 | 0.0514 | 0.0371 | -0.0033 |
| Fusion simple | 2024 | 322 | 46.9 | 0.0643 | 0.0420 | -0.0086 |
| Fusion retenue | 2023 | 365 | 53.1 | 0.0499 | 0.0356 | -0.0064 |
| Fusion retenue | 2024 | 322 | 46.9 | 0.0653 | 0.0441 | -0.0045 |
| Persistance | 2023 | 365 | 53.1 | 0.0521 | 0.0356 | -0.0003 |
| Persistance | 2024 | 322 | 46.9 | 0.0671 | 0.0414 | 0.0001 |
| Régression linéaire exacte | 2023 | 365 | 53.1 | 0.0505 | 0.0353 | -0.0068 |
| Régression linéaire exacte | 2024 | 322 | 46.9 | 0.0645 | 0.0413 | 0.0050 |

## Limites de l'évaluation

- La cible est continue : pas de matrice de confusion, de courbes ROC / précision-rappel ni d'ECE ; les sous-groupes de niveau et l'analyse des résidus remplacent les résultats par classe.
- Les prédictions du test sont gelées et aucune décision de modèle ne les utilise ; elles servent uniquement à cette évaluation.
- Voir `reports/analyse_erreurs_t5.md` pour l'analyse des pires erreurs et les limites de la modalité B.
