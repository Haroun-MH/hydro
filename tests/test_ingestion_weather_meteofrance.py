"""Test de l'étape pluie (Météo-France) — sans appel internet.

Une minuscule archive compressée est fabriquée en mémoire, puis renvoyée
par une fausse session HTTP. On vérifie que l'étape : télécharge aux URL
de la config, garde la bonne station, gère 'today' et écrit le bon CSV.
"""

import gzip
from pathlib import Path

import pandas as pd

from src.ingestion import weather_meteofrance as wm

CONFIG_TEST = """
meteofrance:
  base_url: "https://exemple.test/meteo"
  separateur: ";"
  timeout_s: 1
  archives:
    - url: "A.csv.gz"
      sortie: "archives/A.csv.gz"
  champs:
    station: "NUM_POSTE"
    nom_station: "NOM_USUEL"
    latitude: "LAT"
    longitude: "LON"
    date: "AAAAMMJJ"
    pluie: "RR"
    qualite: "QRR"
    format_source_date: "%Y%m%d"
    format_sortie_date: "%Y-%m-%d"
  colonnes_sortie:
    date: "date"
    station_id: "station_id"
    station_name: "station_name"
    latitude: "latitude"
    longitude: "longitude"
    precipitation: "precipitation_mm"
    quality: "precipitation_quality"
  station_orly: "91027002"

periode_pluie:
  date_debut: "2024-01-01"
  date_fin: "today"

sorties:
  pluie_orly_csv: "sortie_test/pluie_orly.csv"
journal:
  dossier: "logs"
  motif_fichier: "{date}_{etape}.log"
  format_date: "%Y-%m-%d"
  format_horodatage: "%Y-%m-%dT%H:%M:%S"
"""

ARCHIVE_TEST = (
    "NUM_POSTE;NOM_USUEL;LAT;LON;AAAAMMJJ;RR;QRR\n"
    "91027002;ORLY;48.718000;2.397000;20240101;0.0;1\n"
    "91027002;ORLY;48.718000;2.397000;20991231;5.0;1\n"
    "91027003;AUTRE;49.000000;2.000000;20240102;9.0;1\n"
)


class FausseReponse:
    """Fait semblant d'être une réponse HTTP avec un contenu binaire."""

    def __init__(self, contenu):
        self._contenu = contenu

    def raise_for_status(self):
        pass

    @property
    def content(self):
        return self._contenu


class FausseSession:
    """Fait semblant d'être requests.Session : renvoie toujours la même archive."""

    def __init__(self, contenu):
        self._contenu = contenu
        self.appels = []

    def get(self, url, timeout=None):
        self.appels.append(url)
        return FausseReponse(self._contenu)


def test_run_pluie_sans_internet(tmp_path, monkeypatch):
    """L'étape complète marche avec une fausse archive et écrit le bon CSV."""
    monkeypatch.chdir(tmp_path)  # les chemins relatifs restent dans le dossier de test
    chemin_config = tmp_path / "params_test.yaml"
    chemin_config.write_text(CONFIG_TEST, encoding="utf-8")

    fausse_session = FausseSession(gzip.compress(ARCHIVE_TEST.encode("utf-8")))
    chemin_csv = wm.run(chemin_config, session=fausse_session)

    # 1. L'archive et le CSV sont écrits aux endroits indiqués par la config.
    assert Path("archives/A.csv.gz").exists()
    assert chemin_csv == Path("sortie_test/pluie_orly.csv")
    assert chemin_csv.exists()

    # 2. Le CSV a les bonnes colonnes et une seule ligne (station Orly, date valide).
    tableau = pd.read_csv(chemin_csv, dtype={"station_id": str})
    assert list(tableau.columns) == [
        "date",
        "station_id",
        "station_name",
        "latitude",
        "longitude",
        "precipitation_mm",
        "precipitation_quality",
    ]
    assert len(tableau) == 1
    assert tableau.loc[0, "station_id"] == "91027002"
    assert tableau.loc[0, "station_name"] == "ORLY"
    assert tableau.loc[0, "date"] == "2024-01-01"
    assert tableau.loc[0, "precipitation_mm"] == 0.0

    # 3. La date du futur est écartée grâce à 'today' dans la config.
    assert "2099-12-31" not in set(tableau["date"])

    # 4. Les URL téléchargées viennent bien de la config.
    assert fausse_session.appels == ["https://exemple.test/meteo/A.csv.gz"]
