# Choix argumenté de l'approche de fusion

Ce document répond à la partie B.2 de la tâche 3. Il choisit une approche de
fusion multimodale à partir des chiffres réellement mesurés dans le projet.
Aucune valeur n'est inventée : chaque chiffre vient des données, du rapport
`reports/data_report.json` ou de la machine locale.

## 1. Données mesurées

| Mesure | Valeur mesurée |
|---|---|
| Tableau d'entraînement | **6 378 lignes** = 6 378 jours, 7 colonnes, **0 valeur manquante**, du 2007-01-01 au 2024-12-30 |
| Découpage | train **4 595** / validation **1 096** / test **687** |
| Entrées du modèle principal | niveau d'eau d'Ablon J, débit amont J, pluie d'Orly J-1 |
| Cible | niveau d'eau d'Ablon J+1 |
| Images satellite | **28 scènes** : 23 Sentinel-1 + 5 Sentinel-2, sur **17 jours** distincts, du 2016-05-31 au 2018-02-01 |
| Jours du tableau avec une image | **16 jours** (15 avec S1, 5 avec S2, 16 en union) = **0,25 %** du tableau |
| Image par découpage | train : **16 jours** sur 4 595 (**0,35 %**) ; validation : **0** ; test : **0** |
| Images pendant la crue de janvier-février 2018 | **21 scènes** sur 10 jours, toutes dans le train |
| Taux de nodata | médiane 0 %, moyenne 9,49 %, max 66,39 %, **4 images entre 60 et 66 %** |
| Niveau d'eau les jours avec image | médiane 4,661 m (S1) ; **4,953 m pour 2018** ; médiane globale 4,151 m, p95 4,339 m, max 5,410 m |
| Résolution satellite | 512×512 ≈ **29 à 32 m/pixel** (Ablon, Draveil) ; 256×256 ≈ **86 m/pixel** (Paris) ; EPSG:4326 |
| Emprises | Ablon 2,35–2,55°E / Paris 2,2–2,5°E : deux zones différentes |
| Cartes de crue | **9 fichiers** vecteurs, 2 événements : EMSN028 (2016-05-28 → 06-15) et EMSR265 (2018-01-24 → 02-06) |
| Machine | Intel Iris Xe intégré, **pas de GPU dédié** (pas de CUDA), i7-1370P 14 cœurs / 20 threads, **31,6 Go RAM** |

Ce qui manquait et a été mesuré pour cette étude : jours avec image par
découpage, résolutions réelles, présence d'un GPU, niveaux les jours avec
image, répartition du nodata, dates des cartes de crue.

## 2. Les 7 critères du PDF, un par un

### Critère 1 : nature des modalités

- Tabulaire quotidien : 6 378 lignes, 3 entrées numériques (niveau, débit
  amont, pluie), 0 valeur manquante.
- Image raster : 28 scènes, 3 ou 5 canaux, deux tailles et deux zones.
- Cartes : vecteurs, 2 événements seulement.

Les modalités sont très différentes. Une fusion intermédiaire suppose
beaucoup d'exemples alignés pour apprendre à encoder chaque modalité et à
les combiner. Ce n'est pas le cas pour l'image.

### Critère 2 : alignement

L'alignement par date est possible. Mais l'image ne couvre que **16 jours
du tableau**. Ces 16 jours sont **tous dans le train** ; il y a **0 jour
image en validation et 0 en test**.

On peut donc aligner les dates, mais on ne peut ni entraîner ni évaluer un
branchement image sur validation et test.

### Critère 3 : interactions inter-modales

- Entre niveau, débit et pluie : interaction apprenable sur les 6 378 lignes.
- Avec l'image : seulement 16 jours. Et ces jours sont concentrés en crue
  (médiane 4,953 m en 2018 contre 4,151 m globalement).

L'image n'a pas assez d'exemples pour apprendre une interaction utile. Elle
risque surtout d'apprendre un raccourci « image = crue ».

### Critère 4 : modalités manquantes

- L'image est absente **6 362 jours sur 6 378 = 99,75 %**.
- Le tableau ne contient aucune valeur manquante après filtrage.
- 4 images sur 28 ont 60 à 66 % de nodata.

L'absence d'image est la norme, pas l'exception. Un jeton « absent » appris
ou un modality dropout serait actif presque tout le temps : mauvais outil
pour ce cas.

### Critère 5 : volume de données

- 6 378 lignes, dont 4 595 en train.
- 28 images, 9 cartes.

Pour le tabulaire, c'est correct mais modeste. Pour l'image, c'est très
petit : 16 jours en train, 0 en validation et test.

### Critère 6 : ressources de calcul

- Pas de GPU dédié, 31,6 Go de RAM.

L'entraînement se fait sur processeur. Un encodeur d'images pré-entraîné
figé (simple inférence sur 28 images) est raisonnable. Entraîner un
encodeur image ou une fusion par attention sur 16 jours serait coûteux et
inutile.

### Critère 7 : interprétabilité

Un modèle tabulaire simple reste lisible : on voit le poids du niveau, du
débit et de la pluie. Une porte apprise ou un jeton appris sur 16 jours
n'est pas interprétable de façon fiable. La fusion intermédiaire ajouterait
de l'opacité sans gain mesurable.

## 3. Verdict sur l'avis de départ

L'avis de départ proposait : fusion intermédiaire, gestion des modalités
manquantes par jeton appris et modality dropout, encodeur d'images figé,
baselines série seule / image seule / concaténation.

**Il ne tient pas en l'état, à cause d'un chiffre : l'image est quasi
absente.**

- Sur 4 595 lignes de train, **16 seulement** (0,35 %) ont une image.
- Sur validation et test : **0 jour image**.
- Donc une fusion intermédiaire avec encodeur image ne peut être ni
  entraînée ni validée.
- Le jeton « absent » et le modality dropout sont mal adaptés : l'absence
  est le cas 99,75 % du temps.
- Deux points de l'avis restent bons : l'encodeur d'images pré-entraîné
  figé (si on utilise les images) et la comparaison par baselines.
- La baseline « image seule » ne peut pas prévoir le niveau J+1 sur 6 378
  jours : elle n'a que 28 images et 17 jours. Elle doit être évaluée comme
  tâche séparée (détection d'eau ou de crue), pas comme concurrent du
  modèle tabulaire.

## 4. Choix final

### Modèle principal : tabulaire (niveau, débit, pluie)

- Entrées : niveau d'eau d'Ablon J, débit amont J, pluie d'Orly J-1.
- Cible : niveau d'eau d'Ablon J+1.
- Données : 6 378 lignes, découpage train 4 595 / validation 1 096 / test 687.
- C'est le modèle de référence du projet. Il est entraîné et évalué sur
  tout le tableau.

### Image : extension exploratoire

- L'image n'est **pas** un modèle principal. C'est une extension
  exploratoire, testée à part.
- Encodeur pré-entraîné **figé**, sortie « eau / crue » sur les 28 scènes,
  évaluée uniquement sur les jours où une image existe.
- **Fusion tardive seulement les jours où une image existe** : une règle
  simple combine la sortie du modèle tabulaire et l'indication de l'image.
- Sur validation et test, il n'y a aucun jour image aujourd'hui : cette
  fusion tardive reste exploratoire et ne peut pas être notée sur ces
  découpages tant que la limite n'est pas levée (section 7).

Ce qui est retenu de l'avis de départ : encodeur figé, prudence sur les
modalités manquantes, comparaison par baselines. Ce qui est abandonné : la
fusion intermédiaire et le jeton « absent ».

## 5. Alternatives rejetées

### Alternative 1 : fusion intermédiaire

Rejetée car :
- 16 jours image en train (0,35 %), **0** en validation, **0** en test ;
- 99,75 % des lignes sans image ;
- pas de GPU dédié ;
- les jours avec image sont concentrés en crue (médiane 4,953 m en 2018).

Le branchement image ne peut être ni appris ni validé. Il n'apporterait rien
de mesurable et ajouterait de l'opacité.

### Alternative 2 : fusion précoce par concaténation (tableau + image)

Rejetée car :
- 6 362 lignes sur 6 378 (99,75 %) auraient un jeton « absent » ;
- les jours avec image sont concentrés en crue.

Le modèle apprendrait surtout l'absence d'image et un raccourci « image =
crue », pas une vraie relation.

## 6. Limites et risques

- **Aucun jour image en validation ni en test** : impossible aujourd'hui
  de mesurer l'apport des images.
- **Biais de sélection** : les images sont prises surtout en crue (2018),
  pas dans des conditions normales.
- **Petit volume image** : 28 scènes, 17 jours, deux zones et deux
  résolutions (environ 29 à 32 m et 86 m par pixel).
- **Nodata** : 4 images sur 28 entre 60 et 66 %.
- **Cartes** : 9 fichiers, 2 événements (2016, 2018), aucun sur la période
  test 2023-2024. La carte 2016 mélange plusieurs jours.
- **Taille du jeu** : 6 378 lignes ; risque de surapprentissage même pour
  un modèle tabulaire ambitieux.
- **Calcul** : pas de GPU dédié, donc coût processeur pour les gros modèles.
- **Interprétabilité** : l'apport image restera non démontré. On ne peut pas
  conclure « l'image ne sert à rien », seulement « on n'a pas les données
  pour le tester ».
- **Données** : station d'Ablon seule, une seule station pluie (Orly),
  amont Sainte-Assise utilisé comme débit. Aucune donnée supprimée ni
  déplacée.

## 7. Comment lever la limite

Plan seulement : rien n'est téléchargé maintenant.

But : avoir des jours avec image **hors du train**, donc en validation
(2020-2022) et en test (2023-2024), pour pouvoir évaluer la fusion tardive.

Étapes prévues, à faire plus tard :

1. Choisir la période cible : jours de validation et de test (2020-2024)
   qui ont une image Sentinel-1 disponible.
2. Ajouter dans `configs/params.yaml` une section pour cette nouvelle
   collecte (zone, période, collections, limites), sans valeur codée en dur.
3. Utiliser le module d'ingestion `src/ingestion/sentinel_images.py` pour
   télécharger les scènes Sentinel-1 de ces jours via Planetary Computer.
4. Écrire les fichiers dans un sous-dossier `pipeline/` dédié, sans écraser
   les 28 scènes existantes. Les données restent suivies par DVC, jamais
   commitées dans Git.
5. Journaliser l'étape dans `logs/` comme les autres étapes.
6. Mettre à jour le manifeste et le rapport de données.
7. Relancer les tests, puis évaluer la fusion tardive sur les jours image
   de validation et de test.

Risques à vérifier avant de lancer :
- volume téléchargé et temps réseau ;
- nombre réel de scènes disponibles pour 2020-2024 ;
- nodata sur ces nouvelles scènes ;
- cohérence des zones et résolutions avec les scènes existantes.

Tant que ces scènes ne sont pas téléchargées, la fusion tardive reste
exploratoire et ne peut pas être notée sur validation et test.

## 8. Références

Les définitions des approches et les références `[1]` à `[9]` sont dans
`docs/fusion_etude.md`.
