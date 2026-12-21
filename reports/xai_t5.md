# Explicabilité — Tâche 5 (Partie E)

## Contributions des modalités
- Moyenne absolue Shapley sur 15 jours image — A : 2.2710
- Moyenne absolue Shapley sur 15 jours image — B : 2.3963

## Modalité A — importance par permutation

- ablon_level_today_m : +0.0765 RMSE
- upstream_flow_today_m3s : +0.0071 RMSE
- orly_rain_previous_period_mm : +0.0031 RMSE

## Tests d'explication
- Fidélité : attr. important ablon_level_today_m = 0.0992 RMSE ; attr. aléatoire = 0.0622 RMSE.
- Sanity check : corrélation Spearman des rangs entraîné/aléatoire = -1.000.

## Galerie
- Bien classés :
  - {'date': '2023-03-31', 'y_vrai': 4.326000213623047, 'prediction': 4.326050281524658, 'erreur_absolue': 5.0067901611328125e-05}
  - {'date': '2023-08-27', 'y_vrai': 4.2820000648498535, 'prediction': 4.2821221351623535, 'erreur_absolue': 0.0001220703125}
  - {'date': '2024-06-14', 'y_vrai': 4.13100004196167, 'prediction': 4.130757808685303, 'erreur_absolue': 0.0002422332763671875}
  - {'date': '2024-09-08', 'y_vrai': 4.039000034332275, 'prediction': 4.038730621337891, 'erreur_absolue': 0.0002694129943847656}
  - {'date': '2024-09-23', 'y_vrai': 4.046999931335449, 'prediction': 4.047445297241211, 'erreur_absolue': 0.00044536590576171875}
- Mal classés :
  - {'date': '2024-04-03', 'y_vrai': 4.354000091552734, 'prediction': 4.019506931304932, 'erreur_absolue': 0.33449316024780273}
  - {'date': '2024-04-07', 'y_vrai': 3.992000102996826, 'prediction': 4.30087423324585, 'erreur_absolue': 0.30887413024902344}
  - {'date': '2024-03-15', 'y_vrai': 4.195000171661377, 'prediction': 3.943939208984375, 'erreur_absolue': 0.25106096267700195}
  - {'date': '2024-03-04', 'y_vrai': 4.329999923706055, 'prediction': 4.087325572967529, 'erreur_absolue': 0.2426743507385254}
  - {'date': '2023-03-21', 'y_vrai': 4.306000232696533, 'prediction': 4.091492176055908, 'erreur_absolue': 0.214508056640625}

## Limites
- Aucune image n'est disponible dans le test officiel.
- B est donc expliquée seulement sur les 15 jours image du train.

- `reports/xai_plots/importance_modalite_a.png`
