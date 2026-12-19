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

## Données (DVC)

Les données ne sont **pas dans Git** (trop lourdes : ~364 Mo de données utiles,
plus de 900 Mo en comptant les doublons locaux). Elles sont versionnées avec
**DVC** : Git contient uniquement de petits fichiers pointeurs `*.dvc`
(quelques Ko), et les vraies données vivent sur un « stockage distant »
(remote).

**Le remote actuel est un dossier local** : `C:\hydro-dvc-storage`
(configuré dans `.dvc/config`). Ce dossier n'existe que sur la machine du
projet : sur une autre machine, il faut soit le récupérer (copie USB,
disque externe...), soit remplacer le remote (voir plus bas).

### Récupérer les données (nouvelle machine)

1. Installer les outils : `pip install -r requirements.txt` (contient `dvc`).
2. Cloner le dépôt : `git clone <url-du-depot>` puis `cd hydro`.
3. Se procurer le contenu du dossier de stockage distant (copie de
   `C:\hydro-dvc-storage`, ou accès à un remote partagé — voir plus bas) et
   le placer à l'endroit indiqué par `.dvc/config`.
4. Télécharger les données à leur place dans le projet :

   ```
   dvc pull
   ```

   DVC lit les pointeurs `*.dvc`, retrouve les données dans le stockage
   distant et les replace dans `data/`. (Les dossiers `data/**/pipeline/`
   ne sont pas dans DVC : ils se reproduisent en lançant les modules
   d'ingestion de `src/ingestion/`.)

### Remplacer le remote par un stockage partagé

Pour partager les données entre plusieurs machines (Google Drive, S3...),
il suffit de changer le remote et de refaire un push :

1. **Google Drive** :
   1. Créer un dossier dans Google Drive et noter son identifiant (la partie
      après `folders/` dans l'URL).
   2. Installer le support : `pip install dvc-gdrive`.
   3. Remplacer le remote :

      ```
      dvc remote remove storage
      dvc remote add -d gdrive gdrive://<ID_DU_DOSSIER>
      dvc push
      ```

   4. Au premier `push` (ou `pull`), un navigateur demande la connexion
      Google. Remarque : si l'accès est bloqué par la politique Google
      (« Cette appli est bloquée »), il faut créer son propre identifiant
      OAuth Google et le configurer — voir la doc DVC (section Google Drive).
   5. Partager le dossier Drive avec les personnes autorisées (lecture
      suffit pour `dvc pull`).

2. **Amazon S3** (ou compatible) :

   ```
   pip install dvc-s3
   dvc remote remove storage
   dvc remote add -d s3remote s3://<nom-du-seau>/<chemin-optionnel>
   dvc push
   ```

   L'accès se configure avec les variables AWS classiques
   (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, région).

Après un changement de remote, vérifier avec `dvc status -c`
(« Cache and remote are in sync » = tout est sauvegardé).

## Comment utiliser

*(À compléter plus tard.)*

## Données principales

- Niveau de la Seine à Ablon : Hub'Eau (depuis 1991).
- Débit amont : Hub'Eau, station Sainte-Assise.
- Pluie : Orly (Météo-France, depuis 1950).
- Images satellite : Sentinel-1 et Sentinel-2 (Microsoft Planetary Computer) — crues de 2016 et 2018.
- Cartes officielles de crue : Copernicus (EMSN-028 pour 2016, EMSR265 pour 2018).
