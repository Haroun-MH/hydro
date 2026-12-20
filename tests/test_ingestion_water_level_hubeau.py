"""Test de l'étape Ablon (Hub'Eau) — sans appel internet.

La réponse de l'API est remplacée par une fausse réponse (2 pages).
On vérifie que l'étape : lit bien la config, construit la bonne requête,
gère la valeur 'today', et écrit le CSV à l'endroit demandé.
"""

from datetime import date
from pathlib import Path

import pandas as pd

from src.ingestion import water_level_hubeau as wh

CONFIG_TEST = """
hubeau:
  base_url: "https://exemple.test/api"
  ressource: "obs_elab"
  taille_page: 2
  pages_max: 5
  timeout_s: 1
stations:
  ablon:
    code_station: "F468000101"
    grandeur: "HIXnJ"
periode:
  date_debut: "2024-01-01"
  date_fin: "today"
sorties:
  ablon_niveau_brut_csv: "sortie_test/ablon_hixnj_raw.csv"
journal:
  dossier: "logs"
  motif_fichier: "{date}_{etape}.log"
  format_date: "%Y-%m-%d"
  format_horodatage: "%Y-%m-%dT%H:%M:%S"
"""

PAGE_1 = {
    "data": [
        {"code_station": "F468000101", "date_obs_elab": "2024-01-01", "resultat_obs_elab": 4.20}
    ],
    "next": "https://exemple.test/api/obs_elab?page=2",
}
PAGE_2 = {
    "data": [
        {"code_station": "F468000101", "date_obs_elab": "2024-01-02", "resultat_obs_elab": 4.30}
    ]
}


class FausseReponse:
    """Fait semblant d'être une réponse HTTP."""

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FausseSession:
    """Fait semblant d'être requests.Session : renvoie les pages dans l'ordre."""

    def __init__(self, pages):
        self._pages = list(pages)
        self.appels = []

    def get(self, url, params=None, timeout=None):
        self.appels.append({"url": url, "params": params, "timeout": timeout})
        return FausseReponse(self._pages.pop(0))


def test_run_enregistre_un_csv_avec_la_config(tmp_path, monkeypatch):
    """L'étape complète marche avec une fausse API et écrit le bon CSV."""
    monkeypatch.chdir(tmp_path)  # les chemins relatifs restent dans le dossier de test
    chemin_config = tmp_path / "params_test.yaml"
    chemin_config.write_text(CONFIG_TEST, encoding="utf-8")

    fausse_session = FausseSession([PAGE_1, PAGE_2])
    chemin_csv = wh.run(chemin_config, session=fausse_session)

    # 1. Le CSV existe, écrit à l'endroit indiqué dans la config.
    assert chemin_csv == Path("sortie_test/ablon_hixnj_raw.csv")
    assert chemin_csv.exists()

    # 2. Le CSV contient les colonnes attendues et les lignes des 2 pages.
    tableau = pd.read_csv(chemin_csv)
    assert {"code_station", "date_obs_elab", "resultat_obs_elab"}.issubset(tableau.columns)
    assert len(tableau) == 2

    # 3. La requête a utilisé les valeurs de la config (rien en dur dans le code).
    premier_appel = fausse_session.appels[0]
    assert premier_appel["url"] == "https://exemple.test/api/obs_elab"
    assert premier_appel["params"]["code_entite"] == "F468000101"
    assert premier_appel["params"]["grandeur_hydro_elab"] == "HIXnJ"

    # 4. 'today' dans la config devient bien la date du jour dans la requête.
    assert premier_appel["params"]["date_fin_obs_elab"] == date.today().isoformat()
