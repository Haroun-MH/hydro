"""Téléchargement des niveaux d'eau de la Seine depuis Hub'Eau.

Étape du pipeline (station d'Ablon) : lit le fichier de configuration,
appelle l'API Hub'Eau page par page, puis enregistre le résultat en CSV.

Règle importante : ce fichier ne contient AUCUNE valeur en dur
(URL, code station, dates, chemins, seuils) — tout vient de la config.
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


def telecharger_niveau(config, session=None):
    """Appelle Hub'Eau page par page et renvoie les données en tableau (DataFrame)."""
    session = session or requests.Session()

    hubeau = config["hubeau"]
    station = config["stations"]["ablon"]
    periode = config["periode"]

    url = f"{hubeau['base_url'].rstrip('/')}/{hubeau['ressource']}"
    params = {
        "code_entite": station["code_station"],
        "grandeur_hydro_elab": station["grandeur"],
        "date_debut_obs_elab": str(periode["date_debut"]),
        "date_fin_obs_elab": resoudre_date_fin(periode["date_fin"]),
        "size": int(hubeau["taille_page"]),
    }

    lignes = []
    pages = 0
    while True:
        reponse = session.get(url, params=params, timeout=hubeau["timeout_s"])
        reponse.raise_for_status()
        payload = reponse.json()

        lignes.extend(payload.get("data", []))
        pages += 1

        url_suivante = payload.get("next")
        if not url_suivante:
            break
        if pages >= int(hubeau["pages_max"]):
            raise RuntimeError(
                "Limite de pages atteinte ; augmente hubeau.pages_max dans la config."
            )
        url = url_suivante
        params = None  # l'URL 'next' contient déjà tous les paramètres

    return pd.DataFrame(lignes)


def enregistrer_csv(tableau, chemin_sortie):
    """Enregistre le tableau en CSV (crée les dossiers manquants) et renvoie le chemin."""
    chemin = Path(chemin_sortie)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(chemin, index=False)
    return chemin


def run(chemin_config, session=None):
    """Étape complète : config -> téléchargement -> CSV. Renvoie le chemin du CSV écrit."""
    config = charger_config(chemin_config)
    journal = Journal(config, "niveau_eau")
    journal.info("debut")
    try:
        tableau = telecharger_niveau(config, session=session)
        chemin = enregistrer_csv(tableau, config["sorties"]["ablon_niveau_brut_csv"])
        journal.fin(lignes=len(tableau), fichiers=1)
        return chemin
    except Exception as erreur:
        journal.info("erreur", message=str(erreur))
        raise
    finally:
        journal.fermer()


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        sys.exit("Usage : python water_level_hubeau.py <chemin_config>")
    print(run(sys.argv[1]))
