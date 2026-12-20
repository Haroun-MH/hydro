# Démo du pipeline — script pas à pas

Ce script montre le pipeline en action : exécution complète, échec contrôlé
d'un seuil de qualité, retour à la normale, puis ouverture du rapport.

Les commandes sont données pour PowerShell (Windows), depuis la racine du
dépôt. Adapter si besoin (`source .venv/bin/activate` sous Linux/macOS).

Sur un clone neuf : faire d'abord `dvc pull` puis `dvc repro` (Internet requis)
pour reconstruire les dossiers `data/**/pipeline/` et le rapport, comme
expliqué dans le README.

## 0. Préparation

```powershell
cd <dossier-du-depot>   # par exemple : cd C:\Users\HP\hydro
.venv\Scripts\Activate.ps1
dvc status
```

État attendu : `Data and pipelines are up to date.`

## 1. Lancer le pipeline complet

```powershell
dvc repro
```

Attendu : les étapes déjà à jour sont sautées ; les étapes `niveau_eau`,
`pluie`, `images_satellite`, `cartes_crue`, `validation` et `rapport`
tournent si nécessaire. Le pipeline se termine sans erreur.

- Les journaux sont écrits dans `logs/` (un fichier JSON par jour et par
  étape).
- Le rapport est écrit dans `reports/data_report.html` et
  `reports/data_report.json`.

Vérifier l'état :

```powershell
dvc status
```

Attendu : `Data and pipelines are up to date.`

## 2. Échec contrôlé : seuil de nodata trop strict

Le seuil de pixels sans donnée toléré est dans `configs/params.yaml`,
section `validation.satellite` :

```yaml
max_ratio_nodata: 0.85
```

Le passer temporairement à **0.5** (50 %). Cette valeur est trop stricte :
4 images satellite sur 28 ont entre 60 et 66 % de nodata (maximum 66,39 %).

Modifier la ligne dans `configs/params.yaml` :

```yaml
max_ratio_nodata: 0.5
```

Relancer :

```powershell
dvc repro
```

Attendu :

- l'étape `validation` est relancée (le paramètre a changé) ;
- le test `test_satellite_images_vides_seuil_nodata` échoue et cite les
  images trop remplies de nodata ;
- `dvc repro` s'arrête en erreur (code de sortie non nul) ;
- l'étape `rapport` n'est **pas** relancée : le rapport reste celui d'avant ;
- le bilan est visible dans `logs/` (fichier `*_validation.log`, échecs
  comptés).

C'est le comportement voulu : aucune donnée de mauvaise qualité ne passe
inaperçue.

## 3. Retour à la normale

Remettre le seuil d'origine dans `configs/params.yaml` :

```yaml
max_ratio_nodata: 0.85
```

Relancer :

```powershell
dvc repro
```

Attendu :

- `validation` repasse : 11 tests de qualité réussis (1 avertissement sur
  le code qualité pluie du 2026-12-18, sans erreur) ;
- `rapport` se relance et régénère `reports/data_report.html` et
  `reports/data_report.json` ;
- `dvc status` affiche `Data and pipelines are up to date.`

## 4. Ouvrir le rapport

```powershell
Start-Process reports\data_report.html
```

Le rapport HTML s'ouvre dans le navigateur. Il présente :

- les avertissements (code qualité pluie douteuse) ;
- le niveau d'eau (lignes, colonnes, période, manquants) ;
- la pluie (lignes, période, manquants) ;
- les images satellite (nombre, périodes, nodata par image) ;
- les cartes de crue (nombre de fichiers, tailles) ;
- le tableau d'entraînement (lignes, période).

Le même contenu est disponible en JSON dans `reports/data_report.json`.

## Résumé des commandes

```powershell
.venv\Scripts\Activate.ps1
dvc status
dvc repro

# modifier configs/params.yaml : max_ratio_nodata 0.85 -> 0.5
dvc repro
# attendu : échec de l'étape validation, code de sortie non nul

# remettre configs/params.yaml : max_ratio_nodata 0.5 -> 0.85
dvc repro
# attendu : validation OK (11 tests), rapport régénéré, code 0

Start-Process reports\data_report.html
```
