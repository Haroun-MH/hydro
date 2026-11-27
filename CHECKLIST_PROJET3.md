# Checklist — Projet 3 « Prévision de crues »

## Réalisé et vérifié

- [x] Sources et modalités documentées dans `docs/sources.md`.
- [x] Collecte Hub'Eau automatisée avec pagination et reprises sur erreurs temporaires.
- [x] Nettoyage des dates, doublons et valeurs invalides.
- [x] Conversion de H en mètres et de Q en m³/s.
- [x] Rééchantillonnage à 10 minutes, interpolation limitée et indicateurs de données manquantes.
- [x] Génération de `data/processed/timeseries_clean.csv`.
- [x] Configuration externalisée dans `configs/params.yaml`.
- [x] Rapport de qualité JSON et validations hydrométriques.
- [x] Étape pipeline déclarée dans `dvc.yaml`, avec lock `dvc.lock`.
- [x] DVC initialisé avec un remote local; `dvc repro` et `dvc push` vérifiés localement.
- [x] CI GitHub : compilation, tests et exécution DVC; dernier workflow réussi.
- [x] Six tests unitaires passent dans `tests/test_pipeline.py`.
- [x] README et fiche de données disponibles dans `README.md` et `DATA_CARD.md`.
- [x] Étude bibliographique dans `docs/partie_b_fusion.md`.
- [x] Proposition d'architecture et d'algorithme dans `docs/partie_b3_algorithme.md`.
- [x] Prototype NumPy de concaténation masquée et test de dimensions dans `src/fusion.py`.
- [x] Guide détaillé PDF et générateur dans `rapport_tache3_guide.pdf` et `docs/generate_report.py`.

## Implémenté, mais dépendant des données ou accès externes

- [ ] Recherche OAuth2 et téléchargement Sentinel-1/2 codés dans `src/satellite.py`, mais non validés sur un compte Copernicus réel.
- [ ] Index intermodal produit par `src/alignment.py`; il marque les images absentes. Aucun produit réel n'a encore été aligné.
- [ ] Le remote DVC configuré dans `.dvc/config` est local. Un stockage partagé (Drive, S3 ou dossier partagé) doit être configuré pour le partage entre collaborateurs.

## Non réalisé à ce stade

- [ ] Collecte de produits Copernicus réels (nécessite `CDSE_CLIENT_ID` et `CDSE_CLIENT_SECRET`).
- [ ] Traitement géospatial des produits bruts, masquage nuages/qualité, recadrage et génération d'images 128 × 128.
- [ ] Indexation/alignement validé avec de vraies images et une tolérance temporelle adaptée.
- [ ] Implémentation PyTorch des encodeurs GRU/ResNet et de la tête de prédiction.
- [ ] Entraînement, baselines, évaluation chronologique et études d'ablation sur des données multimodales.
- [ ] Remote DVC distant configuré et testé depuis une seconde machine.
- [ ] Démonstration complète de la collecte et de la fusion sur des données satellite réelles.
