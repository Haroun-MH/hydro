# Projet de prévision de crues — Tâche 3

Ce dépôt DataOps prépare les données hydrométriques Hub'Eau en vue d'une
fusion avec des observations satellite Sentinel-1/2.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Sous Linux/macOS, remplacer `.venv\Scripts\activate` par
`.venv/bin/activate`.

## Configuration

Les chemins et seuils sont dans `configs/params.yaml`. La station et la période
peuvent être surchargées localement par `.env` :

```text
HYDRO_STATION_CODE=F700000103
HYDRO_DAYS=30
```

Le pipeline ne nécessite aucune clé API pour Hub'Eau. Les identifiants
Copernicus sont réservés à la future collecte satellite :

```text
CDSE_CLIENT_ID=...
CDSE_CLIENT_SECRET=...
```

## Exécution

Windows PowerShell :

```powershell
python -m src.pipeline
# ou
python -m dvc repro
```

Sur Linux/macOS :

```bash
make pipeline
# ou
dvc repro
```

La sortie principale est `data/processed/timeseries_clean.csv`. Les statistiques
sont écrites dans `data/processed/quality_report.json`.

Le guide détaillé de la Tâche 3, avec la carte des fichiers et les limites
actuelles, est disponible dans `rapport_tache3_guide.pdf`. Pour le régénérer :

```bash
python docs/generate_report.py
```

## Qualité et tests

```bash
python -m unittest discover -s tests -v
python -m compileall -q src tests
```

Les tests vérifient le schéma, les timestamps dupliqués, la fréquence, les
valeurs négatives, les clés inter-modales et les frontières temporelles des
ensembles.

## Données

Les données et artefacts sont ignorés par Git. DVC doit être initialisé une fois
sur une machine tierce avec un stockage distant choisi :

```bash
dvc init
dvc remote add -d storage <URL_DU_STOCKAGE>
dvc add data/raw data/processed
dvc push
```

Pour récupérer les données après clonage :

```bash
git clone <DEPOT>
dvc pull
python -m src.pipeline
```

Chaque utilisateur doit avoir accès au stockage distant configuré dans
`.dvc/config`.

## Architecture de fusion

La stratégie retenue est une fusion intermédiaire par concaténation enrichie :
encodeur GRU pour H/Q, ResNet-18 gelé pour l'image, projection commune à
64 dimensions, masque pour les images absentes et tête MLP. Les équations,
baselines, ablations et intégration sont détaillées dans
`docs/partie_b3_algorithme.md`.
