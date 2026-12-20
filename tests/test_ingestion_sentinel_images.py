"""Test de l'étape images satellite — sans appel internet.

Une petite image GeoTIFF est fabriquée en local et renvoyée par un faux
catalogue STAC. On vérifie que l'étape : cherche avec la config, découpe
sur la zone et la taille demandées, ajoute la bande alpha, et écrit le
GeoTIFF + le manifeste aux endroits de la config.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds

from src.ingestion import sentinel_images as si

CONFIG_TEST = """
satellite:
  stac_url: "https://exemple.test/stac"
  source: "Faux catalogue"
  crs_sortie: "EPSG:4326"
  bande_alpha: "alpha"
  reechantillonnage: "nearest"
  format_horodatage_fichier: "%Y%m%d_%H%M"
  timeout_s: 1
  series:
    - nom: "test_s1"
      collection: "sentinel-1-rtc"
      scene_ids: ["FAKE_SCENE_1"]
      bbox_wgs84: [2.35, 48.59, 2.55, 48.74]
      bandes: ["vv", "vh"]
      pixels: [4, 4]
      prefixe_sortie: "S1_test"

sorties:
  images_satellite_pipeline: "images_test"
  manifeste_satellite_pipeline: "images_test/manifest.csv"
journal:
  dossier: "logs"
  motif_fichier: "{date}_{etape}.log"
  format_date: "%Y-%m-%d"
  format_horodatage: "%Y-%m-%dT%H:%M:%S"
"""


class FauxAsset:
    """Fait semblant d'être un asset STAC (juste un chemin)."""

    def __init__(self, href):
        self.href = href


class FauxItem:
    """Fait semblant d'être une scène STAC."""

    def __init__(self, scene_id, assets):
        self.id = scene_id
        self.assets = assets
        self.properties = {"datetime": "2016-05-31T17:40:18Z"}


class FauxRecherche:
    """Fait semblant d'être le résultat d'une recherche STAC."""

    def __init__(self, items):
        self._items = items

    def items(self):
        return list(self._items)


class FauxClient:
    """Fait semblant d'être le client du catalogue et note les recherches."""

    def __init__(self, items):
        self._items = items
        self.recherches = []

    def search(self, **kwargs):
        self.recherches.append(kwargs)
        return FauxRecherche(self._items)


def creer_source_tif(chemin, valeurs):
    """Écrit une petite image source 4x4, même zone que la découpe demandée."""
    profil = {
        "driver": "GTiff",
        "width": 4,
        "height": 4,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": from_bounds(2.35, 48.59, 2.55, 48.74, 4, 4),
        "nodata": -32768.0,
    }
    with rasterio.open(chemin, "w", **profil) as destination:
        destination.write(valeurs.astype("float32"), 1)


def test_run_images_sans_internet(tmp_path, monkeypatch):
    """L'étape complète marche avec un faux catalogue et écrit le bon GeoTIFF."""
    monkeypatch.chdir(tmp_path)  # les chemins relatifs restent dans le dossier de test

    vv = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    vv[0, 0] = -32768.0
    vh = np.arange(17, 33, dtype=np.float32).reshape(4, 4)
    vh[3, 3] = -32768.0
    creer_source_tif(tmp_path / "vv.tif", vv)
    creer_source_tif(tmp_path / "vh.tif", vh)

    faux_item = FauxItem(
        "FAKE_SCENE_1",
        {"vv": FauxAsset(str(tmp_path / "vv.tif")), "vh": FauxAsset(str(tmp_path / "vh.tif"))},
    )
    faux_client = FauxClient([faux_item])

    chemin_config = tmp_path / "params_test.yaml"
    chemin_config.write_text(CONFIG_TEST, encoding="utf-8")

    manifeste = si.run(chemin_config, client=faux_client, signer=lambda href: href)

    # 1. Le manifeste existe et décrit la scène avec les valeurs de la config.
    assert manifeste == Path("images_test/manifest.csv")
    assert manifeste.exists()
    tableau = pd.read_csv(manifeste, dtype=str)
    assert len(tableau) == 1
    assert tableau.loc[0, "scene_id"] == "FAKE_SCENE_1"
    assert tableau.loc[0, "source"] == "Faux catalogue"
    assert tableau.loc[0, "pixels"] == "4x4"
    assert tableau.loc[0, "bandes"] == "vv,vh,alpha"

    # 2. Le GeoTIFF a la taille, la zone, le repère et les bandes demandés.
    image = Path("images_test") / tableau.loc[0, "file"]
    assert image.exists()
    with rasterio.open(image) as src:
        assert (src.width, src.height) == (4, 4)
        assert src.count == 3
        assert src.crs.to_string() == "EPSG:4326"
        assert tuple(round(v, 4) for v in src.bounds) == (2.35, 48.59, 2.55, 48.74)
        assert src.descriptions == ("vv", "vh", "alpha")
        pixels = src.read()
        # découpage "nearest" sur la même grille : les valeurs restent identiques
        assert float(pixels[0, 1, 1]) == float(vv[1, 1])
        # alpha vaut 0 là où au moins une bande est "pas de mesure", 255 sinon
        assert float(pixels[2, 0, 0]) == 0.0
        assert float(pixels[2, 3, 3]) == 0.0
        assert float(pixels[2, 1, 1]) == 255.0

    # 3. La recherche a bien utilisé la collection et les identifiants de la config.
    recherche = faux_client.recherches[0]
    assert recherche["collections"] == ["sentinel-1-rtc"]
    assert recherche["ids"] == ["FAKE_SCENE_1"]
