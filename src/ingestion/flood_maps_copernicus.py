"""Téléchargement des cartes de crue Copernicus (EMSR265 2018, EMSN028 2016).

Étape du pipeline : lit le fichier de configuration, télécharge chaque
archive officielle (zip vectoriel, géodatabase ou carte PDF) dans un
sous-dossier "pipeline", vérifie la taille attendue, extrait éventuellement
les zip, puis écrit un manifeste récapitulatif.

Règle importante : ce fichier ne contient AUCUNE valeur en dur
(URL, noms, tailles, chemins) — tout vient de la config.
"""

import zipfile
from pathlib import Path

import pandas as pd
import requests
import yaml

from src.journal import Journal


def charger_config(chemin_config):
    """Lit le fichier YAML de configuration et renvoie un dictionnaire."""
    with Path(chemin_config).open("r", encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def telecharger_fichier(url, chemin_sortie, session, timeout_s, taille_bloc):
    """Télécharge un fichier par morceaux et renvoie le chemin écrit."""
    reponse = session.get(url, timeout=timeout_s, stream=True)
    reponse.raise_for_status()
    chemin = Path(chemin_sortie)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("wb") as fichier:
        for morceau in reponse.iter_content(chunk_size=int(taille_bloc)):
            if morceau:
                fichier.write(morceau)
    return chemin


def verifier_taille(chemin, taille_attendue):
    """Vrai si la taille du fichier (octets) correspond à la taille attendue."""
    if taille_attendue is None:
        return True
    return Path(chemin).stat().st_size == int(taille_attendue)


def extraire_zip(chemin_zip, dossier_extraction):
    """Décompresse une archive zip dans un dossier et renvoie ce dossier."""
    dossier = Path(dossier_extraction)
    dossier.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(chemin_zip) as archive:
        archive.extractall(dossier)
    return dossier


def ecrire_manifest(lignes, chemin_sortie):
    """Écrit le manifeste récapitulatif des archives téléchargées."""
    chemin = Path(chemin_sortie)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lignes).to_csv(chemin, index=False)
    return chemin


def run(chemin_config, session=None):
    """Étape complète : config -> téléchargements -> extraction -> manifeste."""
    config = charger_config(chemin_config)
    journal = Journal(config, "cartes_crue")
    journal.info("debut")
    try:
        cartes = config["copernicus_flood"]
        if session is None:
            session = requests.Session()
        racine = Path(config["sorties"]["cartes_crue_pipeline"])

        lignes = []
        for archive in cartes["archives"]:
            chemin = telecharger_fichier(
                archive["url"],
                archive["sortie"],
                session,
                cartes["timeout_s"],
                cartes["taille_bloc_octets"],
            )
            taille_ok = verifier_taille(chemin, archive.get("taille_octets"))
            if not taille_ok:
                journal.avertissement(
                    f"{archive['activation']} {archive['zone']} : taille "
                    f"{chemin.stat().st_size} octets, attendu "
                    f"{archive.get('taille_octets')} octets"
                )
            ligne = {
                "activation": archive["activation"],
                "zone": archive["zone"],
                "fichier": chemin.name,
                "url": archive["url"],
                "chemin": str(chemin),
                "taille_octets": chemin.stat().st_size,
                "taille_attendue_octets": archive.get("taille_octets"),
                "taille_ok": taille_ok,
                "extraction": "",
            }
            if cartes.get("extraire_zip") and chemin.suffix == ".zip":
                dossier = extraire_zip(
                    chemin,
                    racine
                    / archive["activation"]
                    / cartes["dossier_extraction"]
                    / chemin.stem,
                )
                ligne["extraction"] = str(dossier)
            lignes.append(ligne)
            journal.info(
                "fichier",
                fichier=chemin.name,
                octets=chemin.stat().st_size,
                taille_ok=taille_ok,
            )
        manifeste = ecrire_manifest(
            lignes, config["sorties"]["manifeste_cartes_crue_pipeline"]
        )
        journal.fin(
            lignes=len(lignes),
            fichiers=len(lignes),
            octets=sum(ligne["taille_octets"] for ligne in lignes),
        )
        return manifeste
    except Exception as erreur:
        journal.info("erreur", message=str(erreur))
        raise
    finally:
        journal.fermer()


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        sys.exit("Usage : python flood_maps_copernicus.py <chemin_config>")
    print(run(sys.argv[1]))
