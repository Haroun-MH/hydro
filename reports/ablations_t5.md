# Ablations — Tâche 5 (Partie C)

Définition commune du RMSE test : RMSE de la prédiction moyennée sur les graines jour par jour (prediction_agregee.metriques.rmse de reports/evaluation_rigoureuse.json). Définition unique partagée avec l'évaluation rigoureuse (Partie A), la sélection du modèle final (Partie F) et toutes les lignes test de cette table (Partie C).

| Configuration | Protocole | RMSE test agrégé (m) | RMSE par graine (moy. ± é.-t.) | MAE test agrégé (m) | Écart RMSE agrégé vs complet (m) | Statut |
|---|---|---:|---:|---:|---:|---|
| Modèle complet (fusion retenue) | test officiel (n=687), RMSE prédiction moyennée sur les graines | 0.0576 | 0.0628 ± 0.0014 | 0.0396 | — | mesuré |
| Sans modalité A (B seule) | LOO sur 15 jours image du train (hors test) | — | 0.4526 ± 0.0042 | — | — (autre protocole) | mesuré sur autre protocole |
| Sans modalité B (A seule) | test officiel (n=687), RMSE prédiction moyennée sur les graines | 0.0585 | 0.0643 ± 0.0020 | 0.0410 | +0.0009 | mesuré |
| Fusion retenue -> concaténation | test officiel (n=687), RMSE prédiction moyennée sur les graines | 0.0578 | 0.0628 ± 0.0031 | 0.0394 | +0.0002 | mesuré |
| Fusion retenue -> fusion tardive | test officiel (n=687), RMSE prédiction moyennée sur les graines | 0.0585 | 0.0643 ± 0.0020 | 0.0410 | +0.0009 | mesuré par modèle A (beta=0) |
| Sans modality dropout | test officiel (n=687), RMSE prédiction moyennée sur les graines | 0.0578 | 0.0628 ± 0.0031 | 0.0394 | +0.0002 | proxy T4 (non ré-entraîné isolément) |
| Sans pertes auxiliaires | test officiel (n=687), RMSE prédiction moyennée sur les graines | 0.0578 | 0.0628 ± 0.0031 | 0.0394 | +0.0002 | proxy T4 (non ré-entraîné isolément) |
| Encodeurs figés vs affinés | test officiel (n=687), RMSE prédiction moyennée sur les graines | 0.0578 | 0.0628 ± 0.0031 | 0.0394 | +0.0002 | proxy T4 (deux variantes non isolées) |

## Lecture

- Toutes les comparaisons sur le test officiel utilisent le même RMSE agrégé que les Parties A et F (prédiction moyennée sur les graines) ; la moyenne ± écart-type par graine reste fournie comme indicateur de variabilité.
- Sans modalité B, le meilleur score disponible sur le test est celui du modèle unimodal A ; l'écart est calculé avec la même définition.
- La comparaison sans modalité A utilise le leave-one-out sur les 15 jours image du train, pas le test officiel : aucun écart chiffré n'est donc affiché face au modèle complet.
- La fusion tardive avec beta 0 est strictement équivalente à A dans l'implémentation existante.
- Sans modality dropout, sans perte auxiliaire et encodeurs figés vs affinés sont des proxys issus des configurations T4 : des ré-entraînements d'ablation dédiés sont requis pour devenir des preuves indépendantes.

- Graphique : `reports/ablations_plots/ablations_rmse_test.png` (B seule exclue du graphique : autre protocole).
