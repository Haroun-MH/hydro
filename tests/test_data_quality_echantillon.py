"""Validation qualité sur un petit échantillon réduit (pour la CI).

Lit le petit jeu de données d'exemple de tests/data/ (10 lignes de niveau
d'eau + 10 lignes de pluie, quelques Ko) et lui applique les MÊMES règles de
qualité que le pipeline (src/validation/qualite.py), avec les seuils de
configs/params.yaml (section validation). Aucun réseau, aucune donnée lourde.
Ce sont ces tests, avec ceux d'ingestion, qui tournent dans la CI GitHub.
"""

import warnings
from pathlib import Path

import pandas as pd

from src.ingestion.water_level_hubeau import charger_config
from src.validation.qualite import (
    problemes_schema,
    problemes_valeurs_eau,
    problemes_valeurs_pluie,
)

DEPOT = Path(__file__).resolve().parents[1]
ECHANTILLON = DEPOT / "tests" / "data"


def _config():
    return charger_config(DEPOT / "configs" / "params.yaml")


def test_echantillon_eau_passe_la_validation():
    """L'échantillon d'eau respecte schéma, doublons, manquants et plage."""
    reglages = _config()["validation"]["eau"]
    tableau = pd.read_csv(ECHANTILLON / "eau_echantillon.csv")
    assert len(tableau) > 0, "échantillon d'eau vide"
    problemes = problemes_schema(tableau, reglages)
    problemes += problemes_valeurs_eau(tableau, reglages)
    assert not problemes, "; ".join(problemes)


def test_echantillon_pluie_passe_la_validation():
    """L'échantillon de pluie respecte schéma, plage et codes qualité."""
    reglages = _config()["validation"]["pluie"]
    tableau = pd.read_csv(ECHANTILLON / "pluie_echantillon.csv")
    assert len(tableau) > 0, "échantillon de pluie vide"
    problemes = problemes_schema(tableau, reglages)
    problemes_valeurs, avertissements = problemes_valeurs_pluie(tableau, reglages)
    problemes += problemes_valeurs
    assert not problemes, "; ".join(problemes)
    for message in avertissements:
        warnings.warn(message, stacklevel=2)


def test_echantillon_cles_et_geographie():
    """Les stations de l'échantillon sont les bonnes, dans la zone étudiée."""
    config = _config()
    ouest, sud, est, nord = config["validation"]["coherence"]["bbox_attendue"]

    eau = pd.read_csv(ECHANTILLON / "eau_echantillon.csv")
    station_eau = str(config["stations"]["ablon"]["code_station"])
    assert {str(s) for s in eau["code_station"].unique()} == {station_eau}
    grandeurs = set(eau["grandeur_hydro_elab"].unique())
    assert grandeurs == {config["stations"]["ablon"]["grandeur"]}
    assert eau["latitude"].between(sud, nord).all(), "latitude eau hors zone"
    assert eau["longitude"].between(ouest, est).all(), "longitude eau hors zone"

    pluie = pd.read_csv(ECHANTILLON / "pluie_echantillon.csv")
    station_pluie = str(config["meteofrance"]["station_orly"])
    assert {str(s) for s in pluie["station_id"].unique()} == {station_pluie}
    assert pluie["latitude"].between(sud, nord).all(), "latitude pluie hors zone"
    assert pluie["longitude"].between(ouest, est).all(), "longitude pluie hors zone"


def test_echantillon_detecte_une_anomalie():
    """Les règles détectent bien une valeur aberrante (l'échantillon n'est pas décoratif)."""
    config = _config()
    eau = pd.read_csv(ECHANTILLON / "eau_echantillon.csv")
    eau.loc[0, "resultat_obs_elab"] = 999999.0
    problemes = problemes_valeurs_eau(eau, config["validation"]["eau"])
    assert problemes, "une valeur d'eau aberrante aurait dû être signalée"

    pluie = pd.read_csv(ECHANTILLON / "pluie_echantillon.csv")
    pluie.loc[0, "precipitation_mm"] = -5.0
    problemes, _ = problemes_valeurs_pluie(pluie, config["validation"]["pluie"])
    assert problemes, "une pluie négative aurait dû être signalée"
