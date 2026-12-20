"""Téléchargement et préparation de la pluie quotidienne (Météo-France via data.gouv.fr).

Étape du pipeline (station d'Orly) : lit le fichier de configuration,
télécharge les archives compressées dans un sous-dossier "pipeline",
garde la station et la période demandées, puis écrit un CSV propre.

Règle importante : ce fichier ne contient AUCUNE valeur en dur
(URL, station, dates, chemins, colonnes) — tout vient de la config.
"""

from datetime import date
from pathlib import Path

import pandas as pd
import requests
import yaml

from src.journal import Journal


def charger_config(chemin_config):
    """Lit le fichier YAML de configuration et renvoie un dictionnaire."""
    with Path(chemin_config).open("r", encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def resoudre_date_fin(valeur):
    """Renvoie la date de fin : la valeur 'today' devient la date du jour."""
    if str(valeur).strip().lower() == "today":
        return date.today().isoformat()
    return str(valeur)


def telecharger_archives(config, session=None):
    """Télécharge chaque archive de la config et renvoie les chemins écrits."""
    session = session or requests.Session()
    meteo = config["meteofrance"]
    base = str(meteo["base_url"]).rstrip("/")
    chemins = []
    for archive in meteo["archives"]:
        url = f"{base}/{archive['url']}"
        reponse = session.get(url, timeout=meteo["timeout_s"])
        reponse.raise_for_status()
        chemin = Path(archive["sortie"])
        chemin.parent.mkdir(parents=True, exist_ok=True)
        chemin.write_bytes(reponse.content)
        chemins.append(chemin)
    return chemins


def extraire_pluie(config, chemins_archives=None):
    """Lit les archives, garde la station et la période demandées, renvoie un tableau."""
    meteo = config["meteofrance"]
    champs = meteo["champs"]
    colonnes = meteo["colonnes_sortie"]
    periode = config["periode_pluie"]

    if chemins_archives is None:
        chemins_archives = [Path(a["sortie"]) for a in meteo["archives"]]

    tableaux = []
    for chemin in chemins_archives:
        tableaux.append(
            pd.read_csv(
                chemin,
                sep=meteo["separateur"],
                compression="gzip",
                dtype={champs["station"]: str, champs["date"]: str},
            )
        )
    donnees = pd.concat(tableaux, ignore_index=True)
    donnees = donnees.loc[donnees[champs["station"]] == meteo["station_orly"]].copy()

    dates = pd.to_datetime(
        donnees[champs["date"]], format=champs["format_source_date"], errors="coerce"
    )
    fin = resoudre_date_fin(periode["date_fin"])
    masque = dates.between(pd.Timestamp(str(periode["date_debut"])), pd.Timestamp(fin))
    donnees = donnees.loc[masque].copy()
    dates = dates.loc[masque]

    resultat = pd.DataFrame(
        {
            colonnes["date"]: dates.dt.strftime(champs["format_sortie_date"]),
            colonnes["station_id"]: donnees[champs["station"]],
            colonnes["station_name"]: donnees[champs["nom_station"]],
            colonnes["latitude"]: donnees[champs["latitude"]],
            colonnes["longitude"]: donnees[champs["longitude"]],
            colonnes["precipitation"]: donnees[champs["pluie"]],
            colonnes["quality"]: donnees[champs["qualite"]],
        }
    )
    return resultat.sort_values(colonnes["date"]).reset_index(drop=True)


def enregistrer_csv(tableau, chemin_sortie):
    """Enregistre le tableau en CSV (crée les dossiers manquants) et renvoie le chemin."""
    chemin = Path(chemin_sortie)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(chemin, index=False)
    return chemin


def run(chemin_config, session=None):
    """Étape complète : config -> archives -> pluie -> CSV. Renvoie le chemin du CSV."""
    config = charger_config(chemin_config)
    journal = Journal(config, "pluie")
    journal.info("debut")
    try:
        chemins = telecharger_archives(config, session=session)
        tableau = extraire_pluie(config, chemins)
        chemin = enregistrer_csv(tableau, config["sorties"]["pluie_orly_csv"])
        journal.fin(lignes=len(tableau), fichiers=len(chemins))
        return chemin
    except Exception as erreur:
        journal.info("erreur", message=str(erreur))
        raise
    finally:
        journal.fermer()


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        sys.exit("Usage : python weather_meteofrance.py <chemin_config>")
    print(run(sys.argv[1]))
