# Fiche de données — Seine à Ablon

Cette fiche décrit les données du projet, leurs sources, leurs licences,
leurs volumes mesurés et leurs limites connues. Les chiffres viennent des
sorties du pipeline et du rapport de statistiques (`reports/data_report.html`
et `reports/data_report.json`).

## 1. À quoi servent les données ?

Le projet poursuit deux buts :

1. Prédire le niveau de la Seine à Ablon le lendemain, à partir du niveau du
   jour, du débit en amont et de la pluie de la veille.
2. Repérer les zones inondées sur des images satellite (Sentinel-1 et
   Sentinel-2), puis les comparer aux cartes officielles de crue
   (Copernicus).

## 2. Sources et licences

Les licences ci-dessous ont été vérifiées le 20 décembre 2026 sur les pages
officielles. En cas de réutilisation, toujours vérifier la page d'origine :
une licence peut évoluer.

### Niveau d'eau à Ablon — Hub'Eau (API Hydrométrie)

- **Source** : Hub'Eau, service public de l'eau (Eaufrance). On utilise l'API
  Hydrométrie, ressource `obs_elab`, pour la station d'Ablon
  (`F468000101`, grandeur `HIXnJ`).
- **URL** : <https://hubeau.eaufrance.fr/page/api-hydrometrie>
- **Conditions d'utilisation** : <https://hubeau.eaufrance.fr/page/conditions-generales>
- **Licence** : **Licence Ouverte Etalab** (LO). La page des conditions
  générales indique que la réutilisation des jeux de données est régie par la
  licence ouverte Etalab : utilisation libre et gratuite, y compris à des fins
  commerciales, sous réserve de mentionner la source.
- **Texte de licence** : <https://www.etalab.gouv.fr/licence-ouverte-open-licence>

### Pluie quotidienne à Orly — Météo-France (data.gouv.fr)

- **Source** : Météo-France, jeu « Données climatologiques de base —
  quotidiennes », archives départementales `Q_91_*` et `Q_94_*`. Seule la
  station d'Orly (`91027002`) est gardée.
- **URL du jeu** : <https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-quotidiennes>
- **Licence** : **Licence Ouverte / Open Licence version 2.0** (Etalab). La
  fiche data.gouv.fr indique le code de licence `lov2`.
- **Texte de licence** : <https://www.etalab.gouv.fr/licence-ouverte-open-licence>

### Images satellite Sentinel-1 et Sentinel-2 — Microsoft Planetary Computer

- **Source** : catalogue STAC de Microsoft Planetary Computer. Les scènes
  Sentinel-1 utilisent la collection `sentinel-1-rtc` (produit RTC dérivé des
  images ESA) ; les scènes Sentinel-2 utilisent la collection `sentinel-2-l2a`.
- **URL du catalogue** : <https://planetarycomputer.microsoft.com/api/stac/v1>
- **Conditions d'utilisation du service** : <https://planetarycomputer.microsoft.com/terms>
- **Licences indiquées dans les métadonnées STAC** (consultées le
  20 décembre 2026) :
  - collection `sentinel-1-rtc` : `CC-BY-4.0`. Traitement RTC par Catalyst ;
    hébergement et licence par Microsoft.
  - collection `sentinel-2-l2a` : `proprietary`. Producteur et licencier : ESA ;
    traitement : Esri ; hébergement : Microsoft.
- **Remarque** : les données Sentinel de base sont fournies par l'ESA et le
  programme Copernicus selon une politique d'accès libre, complet et ouvert
  (<https://sentinels.copernicus.eu/web/sentinel/terms-conditions>). Mais la
  collection traitée et redistribuée par Planetary Computer porte sa propre
  mention (`CC-BY-4.0` ou `proprietary`). Pour un autre usage que la
  recherche, vérifier ces conditions auprès de Microsoft et de l'ESA.

### Cartes officielles de crue — Copernicus Emergency Management Service

- **Source** : Copernicus EMS On-Demand Mapping. Deux activations sont
  utilisées : `EMSR265` (crue de janvier 2018, zones Draveil, Créteil, Paris)
  et `EMSN028` (crue de juin 2016, zone France).
- **Conditions d'utilisation** : <https://mapping.emergency.copernicus.eu/terms-and-conditions>
- **Page Copernicus (droits et licences)** : <https://www.copernicus.eu/en/access-data/copyright-and-licences>
- **Licence / régime** : accès **libre, complet et ouvert** au titre du
  règlement (UE) 2021/696. La page des conditions CEMS autorise notamment la
  reproduction, la distribution et la communication au public des données
  CEMS On-Demand Mapping, dans le respect des conditions et sans garantie
  d'absence d'erreur. Citer la source Copernicus EMS lors d'une réutilisation.

## 3. Volumes et qualité mesurés

Dernières mesures sur les sorties locales du pipeline (voir le rapport
`reports/data_report.json` pour les valeurs exactes).

| Données | Sortie | Volume | Période couverte | Valeurs manquantes |
| --- | --- | --- | --- | --- |
| Niveau d'eau Ablon (Hub'Eau) | `data/raw/hydrometry/pipeline/ablon_hixnj_raw.csv` | 12 533 lignes × 14 colonnes | 1991-10-11 → 2026-12-19 | 2 valeurs `resultat_obs_elab` (0,016 %) ; 14 cellules sur 175 462 (0,008 %) |
| Pluie quotidienne Orly (Météo-France) | `data/raw/weather/pipeline/orly_daily_precipitation.csv` | 28 111 lignes × 7 colonnes | 1950-01-01 → 2026-12-18 | 8 valeurs `precipitation_mm` (0,028 %) et 8 codes qualité absents ; 16 cellules sur 196 777 (0,008 %) |
| Images satellite (Sentinel-1 / Sentinel-2) | `data/interim/satellite/pipeline/` | 28 images GeoTIFF + manifeste | 2016-05-31T17:40:18Z → 2018-02-01T17:48:08Z | Voir les pixels nodata ci-dessous |
| Cartes de crue (Copernicus) | `data/raw/flood_extent/pipeline/` | 9 fichiers, 192 209 233 octets | Événements 2016-05-28 → 2016-06-15 et 2018-01-24 → 2018-02-06 | Non applicable |
| Tableau d'entraînement aligné | `data/processed/alignment/seine_next_day_training_20070101_20241230.csv` | 6 378 lignes × 7 colonnes | 2007-01-01 → 2024-12-30 | 0 |

Détails complémentaires :

- **Pluie** : codes qualité `QRR` observés : `1` (correct) = 28 100 jours,
  `0` (non contrôlé) = 2 jours, `2` (douteux) = 1 jour (le 2026-12-18,
  toléré et signalé en avertissement), vide = 8 jours.
- **Images satellite par série** : `paris_2018_s1` = 9 images,
  `sentinel1_2016_ablon` = 7, `draveil_2018_s1` = 7, `paris_2018_s2` = 5.
- **Pixels nodata par image** (part des pixels sans mesure) : les images les
  plus vides sont `S1_paris_2018_20180126_1748.tif` (66,39 %),
  `S1_paris_2018_20180120_1748.tif` (66,38 %),
  `S1_paris_2018_20180201_1748.tif` (66,34 %) et
  `S1_draveil_2018_20180124_0607.tif` (59,96 %). Ensuite
  `S1_draveil_2018_20180124_0606.tif` est à 6,71 % ; toutes les autres images
  sont à 0 % de nodata. Le seuil d'alerte de validation est de 85 % ; aucune
  image ne le dépasse aujourd'hui, donc la liste `exceptions_connues` est vide.
- **Cartes de crue** : `EMSN028` = 1 fichier de 155 898 548 octets ;
  `EMSR265` = 8 fichiers pour 36 310 685 octets.
- **Avertissement de validation** : un seul avertissement signalé aujourd'hui,
  le code qualité pluie `2` du 2026-12-18. Aucune erreur bloquante.

## 4. Prétraitements appliqués

- **Niveau d'eau** : téléchargement paginé de l'API Hub'Eau, filtre station
  Ablon et période 1991-10-11 → aujourd'hui, écriture directe en CSV sans
  modification des valeurs.
- **Pluie** : téléchargement des archives officielles compressées (départements
  91 et 94, périodes 1950-2024 et 2025-2026), filtre de la station Orly et de
  la période 1950-01-01 → aujourd'hui, renommage des colonnes, tri par date,
  écriture en CSV.
- **Images satellite** : recherche des scènes par identifiant exact dans le
  catalogue STAC, découpe sur la zone et la taille demandées (256×256 ou
  512×512 pixels), reprojection en `EPSG:4326`, rééchantillonnage
  (`bilinear` pour Sentinel-1, `nearest` pour Sentinel-2), ajout d'une bande
  `alpha` (255 = pixel valide, 0 = nodata), écriture des GeoTIFF et d'un
  manifeste.
- **Cartes de crue** : téléchargement des URL officielles, contrôle de la
  taille attendue en octets, extraction des archives zip dans un
  sous-dossier `extracted/`, écriture d'un manifeste.
- **Validation** : 11 tests de qualité réels sur les sorties locales, plus
  4 tests sur un petit échantillon d'exemple (`tests/data/`) pour la CI. Les
  seuils sont tous dans `configs/params.yaml` (section `validation`). Les tests
  réels tournent sans réseau via l'étape `validation` de `dvc.yaml`.
- **Tableau d'entraînement** : alignement par date (niveau d'eau et pluie de la
  veille pour prédire le niveau du lendemain, soit J+1), avec découpage
  chronologique anti-fuite : entraînement 2007-2019, validation 2020-2022,
  test 2023-2024.
- **Journalisation** : chaque étape écrit un fichier `logs/{date}_{etape}.log`
  (une ligne JSON par événement : date, étape, lignes, fichiers, durée,
  avertissements). Le dossier `logs/` est ignoré par Git.
- **Rapport** : l'étape `rapport` régénère `reports/data_report.html` et
  `reports/data_report.json` à partir des sorties du pipeline.

## 5. Biais et limites connus

- **Une seule station d'eau** : Ablon est la seule station de niveau d'eau
  utilisée. Le débit amont (station de Sainte-Assise, mentionné dans le
  README) n'est pas intégré dans les fichiers du pipeline actuel.
- **Une seule station de pluie** : Orly est la seule station de pluie. Elle
  est éloignée d'Ablon et ne représente pas toute la pluie du bassin versant.
- **Images 2018 très vides** : plusieurs images de 2018 ont environ 60 à 66 %
  de pixels nodata (voir la liste ci-dessus). Leur couverture spatiale est
  donc partielle et inégale selon les dates.
- **Carte 2016 approximative** : la carte `EMSN028` (crue de 2016) mélange
  plusieurs jours et ne couvre que 616 m² d'Ablon. Elle ne donne pas une
  limite précise à l'échelle de la commune.
- **Écarts de pixels en 2018** : les images 2018 ré-échantillonnées par le
  pipeline diffèrent par endroits des images d'origine (découpe, reprojection
  et bande alpha modifient des pixels). Les comparer pixel à pixel demande de
  tenir compte de ces écarts.
- **Seuil VV < -15 dB** : le repérage des zones d'eau utilise ce seuil sur
  la polarisation VV. Avec ce seuil, le recouvrement obtenu est de 11 %. Les
  résultats de détection sont donc partiels.
- **Stockage DVC local** : le stockage distant DVC est un dossier local
  (`C:\hydro-dvc-storage`) présent sur une seule machine. Sans copie de ce
  dossier, les données versionnées ne peuvent pas être récupérées sur une
  autre machine.
- **Sorties `pipeline/` non versionnées** : les dossiers `data/**/pipeline/`
  sont reproductibles par les modules d'ingestion et ne sont ni dans Git ni
  dans DVC. Il faut relancer l'ingestion ou `dvc repro` pour les recréer.
- **Avertissements tolérés** : certains petits défauts sont autorisés par la
  configuration (par exemple un code qualité de pluie douteux, ou une image
  très vide listée dans `exceptions_connues`). Ils sont signalés en
  avertissement, pas en erreur.
