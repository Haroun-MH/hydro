# Ablations — Tâche 5 (Partie C)

| Configuration | Protocole | RMSE moyen ± é.-t. | MAE moyen ± é.-t. | Écart RMSE vs complet | Statut |
|---|---|---:|---:|---:|---|
| Modèle complet (fusion retenue) | test officiel, 687 jours | 0.0628 ± 0.0014 | 0.0444 ± 0.0005 | — | mesuré |
| Sans modalité A (B seule) | LOO sur 15 jours image du train | 0.4526 ± 0.0042 | 0.4144 ± 0.0028 | +0.3898 | mesuré sur autre protocole |
| Sans modalité B (A seule) | test officiel, 687 jours | 0.0643 ± 0.0020 | 0.0462 ± 0.0017 | +0.0015 | mesuré |
| Fusion retenue -> concaténation | test officiel, 687 jours | 0.0628 ± 0.0031 | 0.0447 ± 0.0030 | -0.0001 | mesuré |
| Fusion retenue -> fusion tardive | équivalent fusion tardive beta=0 | 0.0643 ± 0.0020 | 0.0462 ± 0.0017 | +0.0015 | mesuré par modèle A |
| Sans modality dropout | fusion simple T4, dropout=0 | 0.0628 ± 0.0031 | 0.0447 ± 0.0030 | -0.0001 | configuration par défaut T4 |
| Sans pertes auxiliaires | fusion simple T4, poids auxiliaire=0 | 0.0628 ± 0.0031 | 0.0447 ± 0.0030 | -0.0001 | configuration par défaut T4 |
| Encodeurs figés vs affinés | fusion retenue figée vs fusion simple affinée | 0.0628 ± 0.0031 | 0.0447 ± 0.0030 | -0.0001 | deux variantes mesurées |

## Lecture

- Sans modalité B, le meilleur score disponible est celui du modèle unimodal A.
- La comparaison sans modalité A utilise le leave-one-out sur les 15 jours image du train, pas le test officiel.
- La fusion tardive avec beta 0 est strictement équivalente à A dans l'implémentation existante.
- Sans modality dropout et sans perte auxiliaire nécessitent des ré-entraînements d'ablation explicitement configurés pour devenir des preuves indépendantes.
- Encodeurs figés : fusion retenue, dont les encodeurs A/B sont chargés après entraînement séparé. Encodeurs affinés : fusion simple entraînée en joint.

- Graphique : `reports/ablations_plots/ablations_rmse_test.png`
