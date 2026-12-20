"""Test de l'étape rapport (HTML + JSON + log) — sans réseau, sans vraies données.

Un mini-jeu de sorties est fabriqué dans un dossier temporaire (2 petits CSV,
2 minuscules GeoTIFF et 2 manifestes). On vérifie que le rapport :
- écrit les fichiers HTML et JSON aux chemins de la config ;
- calcule volumes, périodes, valeurs manquantes, % de nodata par image ;
- signale les avertissements (code qualité pluie, image trop vide) ;
- journalise l'étape dans logs/.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from src.validation import rapport

CONFIG_TEST = """
journal:
  dossier: "logs"
  motif_fichier: "{date}_{etape}.log"
  format_date: "%Y-%m-%d"
  format_horodatage: "%Y-%m-%dT%H:%M:%S"

rapport:
  sortie_html: "reports/data_report.html"
  sortie_json: "reports/data_report.json"
  titre: "Rapport de test"
  decimales_pourcent: 3

sorties:
  ablon_niveau_brut_csv: "pipeline/eau.csv"
  pluie_orly_csv: "pipeline/pluie.csv"
  images_satellite_pipeline: "pipeline/images"
  manifeste_satellite_pipeline: "pipeline/images/manifest.csv"
  cartes_crue_pipeline: "pipeline/cartes"
  manifeste_cartes_crue_pipeline: "pipeline/cartes/manifest.csv"

validation:
  eau:
    colonne_date: "date_obs_elab"
    colonne_valeur: "resultat_obs_elab"
  pluie:
    colonne_date: "date"
    colonne_valeur: "precipitation_mm"
    colonne_qualite: "precipitation_quality"
    valeur_min_mm: 0
    valeur_max_mm: 300
    manquants_max: 20
    doublons_max: 0
    qualites_autorisees: [0, 1, 2]
    qualites_signalees: [2]
  satellite:
    colonne_serie: "serie"
    colonne_fichier: "file"
    colonne_date: "datetime_utc"
    max_ratio_nodata: 0.85
    exceptions_connues: {}
  cartes_crue:
    colonne_fichier: "fichier"
    colonne_chemin: "chemin"
    colonne_activation: "activation"
    colonne_taille: "taille_octets"
  coherence:
    evenements_crues:
      "EMSR265": { debut: "2018-01-24", fin: "2018-02-06" }
      "EMSN028": { debut: "2016-05-28", fin: "2016-06-15" }
"""


def ecrire_tif(chemin, valeurs):
    """Écrit une petite image GeoTIFF float32 avec -9999 comme nodata."""
    profil = {
        "driver": "GTiff",
        "width": valeurs.shape[1],
        "height": valeurs.shape[0],
        "count": 1,
        "dtype": "float32",
        "nodata": -9999.0,
        "crs": "EPSG:4326",
        "transform": from_origin(0, valeurs.shape[0], 1, 1),
    }
    with rasterio.open(chemin, "w", **profil) as destination:
        destination.write(valeurs.astype("float32"), 1)


def preparer_donnees(tmp_path):
    """Fabrique les mini-sorties du pipeline dans le dossier temporaire."""
    pipeline = tmp_path / "pipeline"
    images = pipeline / "images"
    images.mkdir(parents=True)
    cartes = pipeline / "cartes"
    cartes.mkdir(parents=True)

    pd.DataFrame(
        {
            "code_station": ["F468000101"] * 3,
            "date_obs_elab": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "resultat_obs_elab": [4.2, None, 4.4],
        }
    ).to_csv(pipeline / "eau.csv", index=False)

    pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "station_id": ["91027002"] * 3,
            "precipitation_mm": [0.0, 5.0, None],
            "precipitation_quality": [1, 2, 1],
        }
    ).to_csv(pipeline / "pluie.csv", index=False)

    image_ok = np.zeros((4, 4), dtype=np.float32)
    image_ok[0, 0] = -9999.0
    image_ok[0, 1] = -9999.0
    ecrire_tif(images / "img_ok.tif", image_ok)

    image_vide = np.full((4, 4), -9999.0, dtype=np.float32)
    image_vide[0, 0] = 1.0
    image_vide[0, 1] = 2.0
    ecrire_tif(images / "img_vide.tif", image_vide)
    pd.DataFrame(
        {
            "serie": ["serie_a", "serie_a"],
            "file": ["img_ok.tif", "img_vide.tif"],
            "datetime_utc": ["2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z"],
        }
    ).to_csv(images / "manifest.csv", index=False)

    pd.DataFrame(
        {
            "fichier": ["carte_265.zip", "carte_028.gdb.zip"],
            "chemin": ["pipeline/cartes/carte_265.zip", "pipeline/cartes/carte_028.gdb.zip"],
            "activation": ["EMSR265", "EMSN028"],
            "taille_octets": [100, 200],
        }
    ).to_csv(cartes / "manifest.csv", index=False)


def test_rapport_genere_html_json_et_log(tmp_path, monkeypatch):
    """Le rapport complet marche sur de mini-données et journalise l'étape."""
    monkeypatch.chdir(tmp_path)
    preparer_donnees(tmp_path)
    chemin_config = tmp_path / "params_test.yaml"
    chemin_config.write_text(CONFIG_TEST, encoding="utf-8")

    chemin_html, chemin_json = rapport.run(chemin_config)

    # 1. Les deux fichiers sont écrits aux chemins de la config.
    assert chemin_html == Path("reports/data_report.html")
    assert chemin_json == Path("reports/data_report.json")
    assert chemin_html.exists()
    assert chemin_json.exists()

    # 2. Le JSON contient les volumes, périodes, manquants et nodata calculés.
    contenu = json.loads(chemin_json.read_text(encoding="utf-8"))
    assert contenu["titre"] == "Rapport de test"
    assert contenu["eau"]["lignes"] == 3
    assert contenu["eau"]["periode"] == {"debut": "2024-01-01", "fin": "2024-01-03"}
    assert contenu["eau"]["valeurs_manquantes"] == 1
    assert contenu["pluie"]["lignes"] == 3
    assert contenu["pluie"]["valeurs_manquantes"] == 1
    assert contenu["images_satellite"]["nb_images"] == 2
    assert contenu["images_satellite"]["par_serie"] == {"serie_a": 2}
    assert contenu["images_satellite"]["nodata_par_image"]["img_ok.tif"] == 12.5
    assert contenu["images_satellite"]["nodata_par_image"]["img_vide.tif"] == 87.5
    assert contenu["images_satellite"]["images_au_dessus_seuil"] == ["img_vide.tif"]
    assert contenu["cartes_crue"]["nb_fichiers"] == 2
    assert contenu["cartes_crue"]["octets_total"] == 300
    assert contenu["cartes_crue"]["par_activation"]["EMSR265"]["fichiers"] == 1

    # 3. Les avertissements attendus sont listés.
    avertissements = contenu["avertissements"]
    assert any("code qualité 2" in message for message in avertissements)
    assert any("img_vide.tif" in message for message in avertissements)

    # 4. La page HTML reprend le titre et les informations clés.
    page = chemin_html.read_text(encoding="utf-8")
    assert "Rapport de test" in page
    assert "img_vide.tif" in page
    assert "EMSN028" in page

    # 5. L'étape est journalisée dans logs/ (une ligne JSON par événement).
    journaux = list(Path("logs").glob("*.log"))
    assert journaux, "journal de l'étape rapport manquant"
    evenements = [
        json.loads(ligne)
        for ligne in journaux[0].read_text(encoding="utf-8").splitlines()
    ]
    assert any(
        evenement["etape"] == "rapport" and evenement["evenement"] == "fin"
        for evenement in evenements
    )
    assert any(
        evenement["etape"] == "rapport" and evenement["evenement"] == "avertissement"
        for evenement in evenements
    )
