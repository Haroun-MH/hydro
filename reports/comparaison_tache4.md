# Comparaison des modèles — Tâche 4 (Partie E)

## Test officiel (2023-2024, n = 687)

| Modèle | Modalités | RMSE test (m) | MAE test (m) | Paramètres | Temps / époque (s) |
|---|---|---:|---:|---:|---:|
| persistance | niveau J | 0.0596 | 0.0383 | 0 | — |
| regression_lineaire | A | 0.0607 | 0.0401 | 4 | — |
| regression_lineaire_exacte | A | 0.0575 | 0.0381 | 4 | — |
| Unimodal A | A | 0.0643 ± 0.0020 | 0.0462 ± 0.0017 | 1217 | 0.3716 |
| Fusion simple | A + B | 0.0628 ± 0.0031 | 0.0447 ± 0.0030 | 1284 | 0.5106 |
| Fusion retenue | A + B | 0.0643 ± 0.0020 | 0.0462 ± 0.0017 | 1242 | 0.3710 |

## Unimodal B (hors test : 0 jour image en validation et test)

- Protocole : leave-one-out sur 15 jours image du train (0 en val/test)
- RMSE LOO : 0.4526 ± 0.0042 m (MAE : 0.4144 ± 0.0028 m)
- Persistance sur ces mêmes 15 jours : 0.0646 m
- Moyenne des autres jours : 0.4651 m

## Fusion retenue et étude de masquage

- `beta` calibré (borné [0, 1]) : 0.129760 ± 0.060277
- `beta` libre (OLS) : 0.129760 ± 0.060277
- Écart max au test en masquant B (`a = 0`) : 0.000000 m
- RMSE test en masquant A (`x_A = 0`) : 0.1123 ± 0.0045 m

## Graphiques

- `reports/plots/comparaison_test_rmse.png`
- `reports/plots/courbes_apprentissage.png`
- `reports/plots/masquage_modalites.png`
