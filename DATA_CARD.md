# Fiche de données

## Sources

- **Hub'Eau Hydrométrie** : hauteur d'eau `H` en mm et débit `Q` en L/s,
  pour la station `F700000103`.
- **Sentinel-1/2** : modalités prévues, mais pas encore collectées dans cette
  version du dépôt.

## Licences et accès

- Hub'Eau est accessible sans clé API.
- Copernicus Data Space doit être utilisé selon les conditions du service ;
  les identifiants restent locaux dans `.env`.

## Volumes et prétraitements

- Les observations Hub'Eau sont téléchargées sur 30 jours par défaut.
- Les doublons `(station, date, grandeur)` sont supprimés.
- H est converti en mètres et Q en m³/s.
- Les données sont rééchantillonnées toutes les 10 minutes.
- L'interpolation est limitée à trois pas consécutifs.
- Les images futures seront normalisées en PNG de 128 × 128 pixels.

## Qualité et limites

- Les valeurs sont parfois disponibles en brut ou corrigées.
- Certaines observations peuvent être absentes ou interpolées.
- Les passages satellitaires sont moins fréquents que les mesures hydrométriques.
- Le rapport qualité indique les volumes, bornes temporelles et taux de
  valeurs manquantes.
- L'alignement image/série doit être vérifié avant tout entraînement.

## Biais connus

- Une seule station hydrographique est utilisée.
- Les données récentes peuvent sur-représenter les conditions saisonnières actuelles.
- Une couverture nuageuse importante peut rendre les images Sentinel-2 inutilisables.
- Les signatures hydrologiques locales ne sont pas généralisables à d'autres bassins.
