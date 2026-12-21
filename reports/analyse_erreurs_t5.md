# Analyse des erreurs — Tâche 5 (Partie A)

Modèle analysé : **Fusion retenue** (prédictions moyennées sur les graines, comparées à la cible observée jour par jour).

## Résumé quantitatif

- RMSE globale : 0.0576 m.
- MAE globale : 0.0396 m.
- Biais global (prédiction - vérité) : -0.0055 m.
- Erreur absolue médiane : 0.0252 m ; p90 : 0.0910 m ; p95 : 0.1153 m ; p99 : 0.1956 m.

## Erreurs par régime de niveau

| Régime | n | RMSE | MAE | Biais |
|---|---:|---:|---:|---:|
| bas | 243 | 0.0589 | 0.0401 | 0.0138 |
| moyen | 141 | 0.0547 | 0.0405 | -0.0131 |
| haut | 303 | 0.0579 | 0.0387 | -0.0174 |

- Le régime avec la MAE la plus élevée est « moyen » (0.0405 m sur 141 jours).
- Le biais absolu le plus élevé est dans le régime « haut » (-0.0174 m).
- L'année avec la MAE la plus élevée est 2024 (0.0441 m sur 322 jours).

## Pires erreurs

Les 20 plus grandes erreurs absolues (11 surestimations, 9 sous-estimations) :

| Rang | Date | Niveau observé (m) | Prédiction (m) | Erreur (m) | |Erreur| (m) | Régime | Année |
|---:|---|---:|---:|---:|---:|---|---:|
| 1 | 2024-04-03 | 4.3540 | 4.0195 | -0.3345 | 0.3345 | haut | 2024 |
| 2 | 2024-04-07 | 3.9920 | 4.3009 | 0.3089 | 0.3089 | bas | 2024 |
| 3 | 2024-03-15 | 4.1950 | 3.9439 | -0.2511 | 0.2511 | haut | 2024 |
| 4 | 2024-03-04 | 4.3300 | 4.0873 | -0.2427 | 0.2427 | haut | 2024 |
| 5 | 2023-03-21 | 4.3060 | 4.0915 | -0.2145 | 0.2145 | haut | 2023 |
| 6 | 2024-09-05 | 4.0170 | 4.2307 | 0.2137 | 0.2137 | bas | 2024 |
| 7 | 2024-03-07 | 3.9740 | 4.1742 | 0.2002 | 0.2002 | bas | 2024 |
| 8 | 2023-03-14 | 4.0830 | 4.2778 | 0.1948 | 0.1948 | bas | 2023 |
| 9 | 2024-05-06 | 4.1530 | 4.3324 | 0.1794 | 0.1794 | moyen | 2024 |
| 10 | 2023-02-05 | 4.2000 | 4.0217 | -0.1783 | 0.1783 | haut | 2023 |
| 11 | 2024-01-19 | 4.0120 | 4.1893 | 0.1773 | 0.1773 | bas | 2024 |
| 12 | 2024-06-24 | 4.1430 | 3.9689 | -0.1741 | 0.1741 | moyen | 2024 |
| 13 | 2024-07-02 | 4.0090 | 4.1789 | 0.1699 | 0.1699 | bas | 2024 |
| 14 | 2024-07-12 | 4.0450 | 4.2144 | 0.1694 | 0.1694 | bas | 2024 |
| 15 | 2024-02-12 | 4.0160 | 4.1846 | 0.1686 | 0.1686 | bas | 2024 |
| 16 | 2024-09-24 | 4.1820 | 4.0191 | -0.1629 | 0.1629 | haut | 2024 |
| 17 | 2024-05-04 | 4.3050 | 4.1529 | -0.1521 | 0.1521 | haut | 2024 |
| 18 | 2023-11-16 | 4.0830 | 4.2333 | 0.1503 | 0.1503 | bas | 2023 |
| 19 | 2023-02-14 | 4.3140 | 4.1638 | -0.1502 | 0.1502 | haut | 2023 |
| 20 | 2023-12-11 | 4.0990 | 4.2461 | 0.1471 | 0.1471 | bas | 2023 |

- Régime le plus fréquent parmi ces pires erreurs : « bas » (10 cas sur 20).

## Limites de la modalité B

- Jours avec image dans le test officiel : 0 ; jours avec s non nul : 0.
- La modalité B est encodée par un scalaire `s` par jour, ce qui résume fortement l'information image et ne permet pas d'analyser la qualité spatiale des scènes ni un désaccord fin entre modalités.
- L'évaluation de Unimodal B est un leave-one-out sur 15 jours image du train (3 dates avec `s` suspect), protocole : leave-one-out sur les jours image du train ; elle ne constitue pas une évaluation sur le test officiel.
- Motif d'exclusion du test : 0 jour(s) avec image (a=1) dans le test officiel ; évaluation leave-one-out sur les jours image du train uniquement (voir reports/unimodal_b.json).

## Limites générales

- L'analyse porte sur le test officiel 2023-2024 uniquement ; les conclusions sur les sous-groupes doivent tenir compte de leurs effectifs respectifs.
- Les erreurs ne peuvent pas être reliées à la qualité d'une image ou à un désaccord A/B sur le test, faute d'images dans ce split ; les expériences de robustesse de la Partie D sont nécessaires pour explorer ces mécanismes.
