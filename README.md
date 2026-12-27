# hydro — Seine à Ablon

## But du projet

Deux objectifs :

1. **Prévoir le niveau de la Seine à Ablon pour le lendemain**, à partir du
   niveau du jour, du débit en amont et de la pluie de la veille.
2. **Repérer les zones inondées** sur des images satellite (Sentinel-1 et
   Sentinel-2) et comparer avec les cartes officielles de crue (Copernicus).

Le projet est **reproductible** : les données lourdes sont versionnées par
DVC, le pipeline est décrit dans `dvc.yaml`, les tests tournent en local et
en intégration continue (GitHub Actions).

## Arborescence

```
configs/          réglages du projet : params.yaml (chemins, seuils, périodes)
data/
  raw/            données brutes téléchargées (niveaux d'eau, météo, images, cartes)
  interim/        données intermédiaires (images préparées, manifeste)
  processed/      données prêtes pour le modèle (tableau de prévision 2007-2024)
src/
  ingestion/      téléchargement des 4 sources (un module par source)
  validation/     contrôle qualité, lanceur de validation, rapport HTML/JSON
  preprocessing/  préparation des données
  alignment/      alignement quotidien et cache des indicateurs satellite
  data/           Dataset multimodal PyTorch et fonction collate
  models/         encodeurs, têtes, fusions (concat, tardive, retenue)
  training/       boucle d'entraînement, baselines, unimodaux A/B, fusions
  evaluation/     métriques RMSE/MAE, tableau comparatif et graphiques
  journal.py      journaux structurés (un fichier JSON par jour et par étape)
  suivi.py        suivi local des expériences avec MLflow (mlruns/)
tests/            tests automatiques (sans réseau)
docs/             fiche de données, études de fusion, démo
logs/             journaux d'exécution (ignoré par Git)
reports/          rapport de données et métriques générés (HTML/JSON)
notebooks/        carnets d'essai (exploration)
.github/workflows/ vérifications automatiques (CI)
dvc.yaml, dvc.lock, *.dvc   pipeline et pointeurs de données
```

## Installation

1. Installer **Python 3.11**.
2. Créer et activer un environnement virtuel :

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   (Sous Git Bash ou Linux/macOS : `source .venv/bin/activate`.)

3. Installer les dépendances :

   ```powershell
   pip install -r requirements.txt
   ```

`requirements.txt` contient pandas, numpy, geopandas, rasterio, pyyaml,
pytest, ruff, dvc, requests, pystac-client, planetary-computer et mlflow.

## Récupérer les données

Les données ne sont **pas dans Git** (trop lourdes). Git contient seulement
les petits fichiers pointeurs `*.dvc`. Les vraies données sont dans un
stockage DVC.

```powershell
dvc pull
```

`dvc pull` lit les pointeurs et replace dans `data/` les fichiers versionnés
(données sources téléchargées, données intermédiaires, tableau de prévision).
Il ne restaure **pas** les dossiers `data/**/pipeline/` : ce sont des sorties
reproductibles, non mises en cache DVC (`cache: false`).

Sur un clone neuf, après `dvc pull`, **lancer `dvc repro` (avec Internet)**
pour régénérer ces dossiers `pipeline/`. C'est aussi la façon de
**retélécharger les données par le code** : les modules de `src/ingestion/`
retéléchargent les sources, reconstruisent les sorties `pipeline/`, puis
enchaînent `validation` et `rapport`. Sans cette étape, seuls les tests qui
ne lisent pas `data/**/pipeline/` passent (voir « Tests »).

## Récupérer le stockage DVC

Sur la machine du projet, les données lourdes sont dans un dossier local :
`C:\hydro-dvc-storage`. Pour la remise, ce dossier est fourni sous forme
d'archive.

1. Télécharger l'archive `hydro-dvc-storage.zip` :
   <https://drive.google.com/file/d/1jhwxvxwJADUHgP204k3CGTvi31mUGM5r/view?usp=sharing>.
2. La dézipper, par exemple à la racine `C:\` : on obtient le dossier
   `C:\hydro-dvc-storage` (archive d'environ 253 Mo, 207 fichiers).
3. Indiquer ce dossier comme stockage DVC **local**. Le chemin reste sur la
   machine et n'est pas commité (`--local` écrit dans `.dvc/config.local`,
   ignoré par Git) :

   ```powershell
   dvc remote modify --local storage url C:\hydro-dvc-storage
   ```

   Si l'archive est dézippée ailleurs, mettre ce chemin à la place.

4. Récupérer les données, puis reconstruire les sorties `pipeline/` :

   ```powershell
   dvc pull
   dvc repro
   ```

`dvc pull` remplit `data/` à partir des pointeurs `*.dvc`. `dvc repro`
relance ensuite les 4 ingestions (Internet), la validation et le rapport.
Sans `dvc repro`, les dossiers `data/**/pipeline/` manquent et les tests de
qualité réels échouent (voir « Tests »).

Pour vérifier que le stockage est bien configuré et que tout est à jour :

```powershell
dvc status
```

## Exécuter le pipeline

```powershell
dvc repro
```

ou, si `make` est installé :

```powershell
make pipeline
```

Étapes exécutées par `dvc repro` :

1. `niveau_eau` : niveau d'eau Hub'Eau à Ablon ;
2. `pluie` : pluie quotidienne Météo-France à Orly ;
3. `images_satellite` : images Sentinel-1 et Sentinel-2 (Planetary Computer) ;
4. `cartes_crue` : cartes de crue Copernicus ;
5. `validation` : tests de qualité des données réelles ;
6. `rapport` : génère `reports/data_report.html` et
   `reports/data_report.json` ;
7. `fusion` : construit `data/processed/fusion/index.csv` et le cache
   `data/processed/fusion/embeddings_B.npz` ;
8. `baselines` : génère `reports/baselines_simples.json` (persistance,
   régression linéaire entraînée, régression linéaire exacte) ;
9. `unimodal_a` : entraîne le modèle unimodal A (3 graines) avec suivi MLflow ;
10. `unimodal_b` : évalue le modèle unimodal B (leave-one-out sur les 15 jours
    image du train, 3 graines) avec suivi MLflow ;
11. `fusion_simple` : entraîne la fusion par concaténation (3 graines) avec
    suivi MLflow ;
12. `fusion_retenue` : calibre `beta` sur les 15 jours image du train, évalue
    la fusion retenue et le masquage de modalités (3 graines) avec suivi MLflow ;
13. `comparaison` : génère `reports/comparaison_tache4.json`,
    `reports/comparaison_tache4.md` et les graphiques dans `reports/plots/`.

Les étapes d'ingestion demandent Internet. Les journaux sont écrits dans
`logs/` (ignoré par Git). Les réglages (chemins, seuils, périodes) sont dans
`configs/params.yaml` et `configs/model.yaml`.

## Entraînement et suivi MLflow (Tâche 4)

Exécuter une étape individuelle (sans Internet si les données sont présentes) :

```powershell
.venv\Scripts\python.exe -m src.training.baselines configs\params.yaml
.venv\Scripts\python.exe -m src.training.unimodal configs\params.yaml
.venv\Scripts\python.exe -m src.training.unimodal_b configs\params.yaml
.venv\Scripts\python.exe -m src.training.fusion_simple configs\params.yaml
.venv\Scripts\python.exe -m src.training.fusion_retenue configs\params.yaml
.venv\Scripts\python.exe -m src.evaluation.comparaison configs\params.yaml
```

Consulter l'interface locale MLflow pour comparer les exécutions (métriques,
courbes train/validation par époque, tags Git/DVC et artefacts `.pt` /
`model.yaml`) :

```powershell
.venv\Scripts\mlflow.exe ui --backend-store-uri mlruns
```

Puis ouvrir `http://127.0.0.1:5000` dans le navigateur.

## Tests

```powershell
pytest
ruff check .
```

- `pytest` lance toute la suite (37 tests) : tests d'ingestion avec fausses
  requêtes (sans réseau), tests de qualité sur les vraies données, tests des
  modèles, du dataset, de l'entraînement, du rapport et du suivi MLflow local.
- Les tests de qualité ont besoin des dossiers `data/**/pipeline/`. Sur un
  clone neuf, après `dvc pull`, ces dossiers n'existent pas encore : il faut
  lancer `dvc repro` (Internet requis) avant `pytest`. Vérifié sur un clone
  neuf : sans `dvc repro`, 10 tests de qualité échouent (fichiers
  `pipeline/` introuvables) et 11 tests passent ; ruff passe.
- `ruff check .` vérifie le style et les erreurs simples.
- En intégration continue, seuls les tests qui ne dépendent pas des vraies
  données tournent : ingestion, échantillon, rapport et suivi.

## Documentation

- `docs/data_card.md` : fiche de données (sources, licences, volumes,
  limites connues).
- `docs/demo_tache5.md` : script de démonstration de la Tâche 5.
- `docs/corrections_tache5.md` : corrections post-audit (branche
  `fix/task5-completion`), ordre de régénération des artefacts, durées
  estimées et checklist de validation avant merge.
- `docs/fusion_etude.md` : étude bibliographique de la fusion multimodale.
- `docs/fusion_choix.md` : choix argumenté de l'approche de fusion.
- `docs/fusion_architecture.md` : architecture, équations et algorithmes.
- `docs/demo.md` : script de démonstration (pipeline, échec contrôlé,
  rapport).

## Limites connues

- **Stockage DVC local** : le remote DVC est un dossier de la machine du
  projet (`C:\hydro-dvc-storage`, voir `.dvc/config`). Sur une autre machine,
  il faut copier ce dossier au même endroit ou changer de remote (voir
  `dvc remote`). Sans ce dossier, `dvc pull` échoue. De plus, ce stockage
  ne contient pas les sorties `data/**/pipeline/` (`cache: false`) : sur un
  clone neuf, il faut `dvc pull` puis `dvc repro` (Internet) pour avoir
  toutes les données des tests de qualité.
- **Images satellite rares** : 28 scènes sur 17 jours (2016-2018), dont
  **15 jours utilisables** dans le tableau d'entraînement (`2016-06-04` a une
  image mais aucune ligne hydrométrique) ; aucune image en validation ni en
  test.
- **Nodata** : 4 images sur 28 ont 60 à 66 % de pixels sans donnée.
- **Pas de GPU dédié** : la machine du projet calcule sur processeur.
- **Ablon seul** : une seule station pluie (Orly) ; l'amont Sainte-Assise
  sert de débit.
- **MLflow local** : les expériences sont stockées dans `mlruns/`, ignoré
  par Git.
