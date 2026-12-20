"""Téléchargement et découpage des images satellite Sentinel-1 / Sentinel-2.

Étape du pipeline : lit la config, retrouve chaque scène par son identifiant
exact dans le catalogue (STAC), découpe les bandes demandées sur la zone
voulue, ajoute la bande alpha, puis enregistre les GeoTIFF et un manifeste
dans un sous-dossier "pipeline".

Règle importante : ce fichier ne contient AUCUNE valeur en dur (URL,
identifiants, zones, bandes, tailles, dates, chemins) — tout vient de la config.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
import yaml
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject

from src.journal import Journal


def charger_config(chemin_config):
    """Lit le fichier YAML de configuration et renvoie un dictionnaire."""
    with Path(chemin_config).open("r", encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def chercher_scenes(serie, client):
    """Retrouve les scènes demandées dans le catalogue, par leur identifiant exact."""
    recherche = client.search(collections=[serie["collection"]], ids=serie["scene_ids"])
    return list(recherche.items())


def grille_destination(serie):
    """Renvoie (transform, largeur, hauteur) de la découpe demandée."""
    bbox = serie["bbox_wgs84"]
    largeur, hauteur = (int(v) for v in serie["pixels"])
    return from_bounds(bbox[0], bbox[1], bbox[2], bbox[3], largeur, hauteur), largeur, hauteur


def lire_bande_decoupee(href, transform, largeur, hauteur, crs, methode):
    """Ouvre une bande, la recale sur la grille de découpe, renvoie (planche, dtype, nodata)."""
    with rasterio.open(href) as source:
        dtype = np.dtype(source.dtypes[0])
        nodata = source.nodata
        if nodata is None:
            nodata = np.nan if dtype.kind == "f" else 0
        planche = np.full((hauteur, largeur), nodata, dtype=dtype)
        reproject(
            source=rasterio.band(source, 1),
            destination=planche,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=nodata,
            dst_transform=transform,
            dst_crs=crs,
            dst_nodata=nodata,
            resampling=Resampling[methode],
        )
    return planche, dtype, nodata


def masque_valide(planche, dtype, nodata):
    """Renvoie True là où la planche contient une vraie mesure."""
    if dtype.kind == "f":
        valide = np.isfinite(planche)
        if not np.isnan(nodata):
            valide = valide & (planche != nodata)
        return valide
    return planche != nodata


def assembler_image(scene, serie, config, signer):
    """Ouvre les bandes de la scène, les découpe, ajoute la bande alpha."""
    satellite = config["satellite"]
    transform, largeur, hauteur = grille_destination(serie)
    crs = CRS.from_string(satellite["crs_sortie"])
    methode = serie.get("reechantillonnage", satellite["reechantillonnage"])

    planches = []
    valide_global = None
    dtype_final = None
    nodata_final = None
    for nom_bande in serie["bandes"]:
        href = signer(scene.assets[nom_bande].href)
        planche, dtype, nodata = lire_bande_decoupee(
            href, transform, largeur, hauteur, crs, methode
        )
        if dtype_final is None:
            dtype_final, nodata_final = dtype, nodata
        planches.append(planche.astype(dtype_final))
        valide = masque_valide(planche, dtype, nodata)
        valide_global = valide if valide_global is None else (valide_global & valide)

    descriptions = list(serie["bandes"])
    if satellite.get("bande_alpha"):
        alpha = np.where(valide_global, 255, 0).astype(dtype_final)
        planches.append(alpha)
        descriptions.append(satellite["bande_alpha"])

    return np.stack(planches), transform, dtype_final, nodata_final, descriptions


def nom_fichier_scene(serie, scene, format_horodatage):
    """Construit le nom du fichier de sortie depuis la date de la scène."""
    horodatage = str(scene.properties.get("datetime", "")).replace("Z", "+00:00")
    if not horodatage:
        return f"{serie['prefixe_sortie']}_{scene.id}.tif"
    moment = datetime.fromisoformat(horodatage)
    return f"{serie['prefixe_sortie']}_{moment.strftime(format_horodatage)}.tif"


def enregistrer_tif(image, transform, dtype, nodata, descriptions, chemin_sortie, crs_sortie):
    """Écrit la pile de bandes en GeoTIFF et renvoie le chemin."""
    profil = {
        "driver": "GTiff",
        "width": image.shape[2],
        "height": image.shape[1],
        "count": image.shape[0],
        "dtype": str(dtype),
        "crs": CRS.from_string(crs_sortie),
        "transform": transform,
    }
    if nodata is not None and np.isfinite(nodata):
        profil["nodata"] = nodata
    with rasterio.open(chemin_sortie, "w", **profil) as destination:
        destination.write(image)
        for numero, nom in enumerate(descriptions, start=1):
            destination.set_band_description(numero, nom)
    return Path(chemin_sortie)


def ecrire_manifest(lignes, chemin_sortie):
    """Écrit le manifeste récapitulatif des images téléchargées."""
    chemin = Path(chemin_sortie)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lignes).to_csv(chemin, index=False)
    return chemin


def run(chemin_config, client=None, signer=None):
    """Étape complète : config -> scènes -> découpes GeoTIFF + manifeste."""
    config = charger_config(chemin_config)
    journal = Journal(config, "images_satellite")
    journal.info("debut")
    try:
        satellite = config["satellite"]
        if client is None:
            try:
                client = pystac_client.Client.open(
                    satellite["stac_url"], timeout=satellite["timeout_s"]
                )
            except TypeError:
                client = pystac_client.Client.open(satellite["stac_url"])
        signer = signer or planetary_computer.sign

        dossier = Path(config["sorties"]["images_satellite_pipeline"])
        dossier.mkdir(parents=True, exist_ok=True)

        lignes = []
        for serie in satellite["series"]:
            scenes = chercher_scenes(serie, client)
            trouvees = {scene.id for scene in scenes}
            manquants = [sid for sid in serie["scene_ids"] if sid not in trouvees]
            if manquants:
                journal.avertissement(
                    f"serie {serie['nom']} : {len(manquants)} scene(s) introuvable(s) "
                    f"dans le catalogue : {manquants}"
                )
            for scene in scenes:
                image, transform, dtype, nodata, descriptions = assembler_image(
                    scene, serie, config, signer
                )
                chemin = dossier / nom_fichier_scene(
                    serie, scene, satellite["format_horodatage_fichier"]
                )
                enregistrer_tif(
                    image, transform, dtype, nodata, descriptions, chemin, satellite["crs_sortie"]
                )
                lignes.append(
                    {
                        "serie": serie["nom"],
                        "collection": serie["collection"],
                        "scene_id": scene.id,
                        "datetime_utc": scene.properties.get("datetime", ""),
                        "file": chemin.name,
                        "bandes": ",".join(descriptions),
                        "bbox_wgs84": ",".join(str(v) for v in serie["bbox_wgs84"]),
                        "pixels": f"{image.shape[2]}x{image.shape[1]}",
                        "source": satellite["source"],
                        "crs": satellite["crs_sortie"],
                    }
                )
        manifeste = ecrire_manifest(lignes, config["sorties"]["manifeste_satellite_pipeline"])
        journal.fin(lignes=len(lignes), fichiers=len(lignes))
        return manifeste
    except Exception as erreur:
        journal.info("erreur", message=str(erreur))
        raise
    finally:
        journal.fermer()


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        sys.exit("Usage : python sentinel_images.py <chemin_config>")
    print(run(sys.argv[1]))
