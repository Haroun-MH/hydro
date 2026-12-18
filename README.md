# hydro — Seine à Ablon

## But du projet

Deux objectifs :

1. **Prévoir le niveau de la Seine à Ablon** pour le lendemain, à partir du niveau du jour, du débit en amont et de la pluie de la veille.
2. **Repérer les zones inondées** sur des images satellite (Sentinel-1 et Sentinel-2), et comparer avec les cartes officielles de crue (Copernicus).

## Structure des dossiers

```
configs/    réglages du projet (params.yaml)
data/
  raw/      données brutes téléchargées (niveaux d'eau, météo, images, cartes de crue)
  interim/  données intermédiaires (images préparées, masques d'eau)
  processed/ données prêtes pour le modèle (tableau de prévision 2007-2024)
src/
  ingestion/     téléchargement des données (une source par module)
  validation/    vérification de la qualité des données
  preprocessing/ préparation des données
  alignment/     mise en commun des données par date
  fusion/        assemblage final pour le modèle
tests/      tests automatiques
notebooks/  carnets d'essai (exploration)
.github/workflows/  vérifications automatiques (CI)
```

## Comment installer

*(À compléter plus tard — squelette.)*

Idée générale :

1. Installer Python 3.11 ou plus récent.
2. Créer un environnement virtuel.
3. Installer les outils : `pip install -r requirements.txt`.

## Comment utiliser

*(À compléter plus tard.)*

## Données principales

- Niveau de la Seine à Ablon : Hub'Eau (depuis 1991).
- Débit amont : Hub'Eau, station Sainte-Assise.
- Pluie : Orly (Météo-France, depuis 1950).
- Images satellite : Sentinel-1 et Sentinel-2 (Microsoft Planetary Computer) — crues de 2016 et 2018.
- Cartes officielles de crue : Copernicus (EMSN-028 pour 2016, EMSR265 pour 2018).
