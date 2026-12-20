"""Test de l'étape cartes de crue Copernicus — sans appel internet.

Un petit zip et un petit "pdf" sont fabriqués en mémoire et renvoyés par
une fausse session HTTP. On vérifie : téléchargement aux URL de la config,
octets identiques, extraction du zip dans le dossier de la config,
détection d'une taille attendue erronée, et manifeste correct.
"""

import io
import zipfile
from pathlib import Path

import pandas as pd

from src.ingestion import flood_maps_copernicus as fc

# --- petits fichiers factices (un zip avec un fichier dedans, un faux pdf) ---
memoire_zip = io.BytesIO()
with zipfile.ZipFile(memoire_zip, "w") as archive:
    archive.writestr("couche/test.txt", "bonjour les cartes")
CONTENU_ZIP = memoire_zip.getvalue()
CONTENU_PDF = b"%PDF-1.4 faux pdf de test"

CONFIG_TEST = f"""
copernicus_flood:
  timeout_s: 1
  taille_bloc_octets: 4
  extraire_zip: true
  dossier_extraction: "extrait"
  archives:
    - activation: "TEST265"
      zone: "01TEST"
      url: "https://exemple.test/cartes/TEST265_vecteur.zip"
      sortie: "cartes_test/TEST265/TEST265_vecteur.zip"
      taille_octets: {len(CONTENU_ZIP)}
    - activation: "TEST265"
      zone: "02TEST"
      url: "https://exemple.test/cartes/TEST265_carte.pdf"
      sortie: "cartes_test/TEST265/TEST265_carte.pdf"
      taille_octets: {len(CONTENU_PDF)}
    - activation: "TEST265"
      zone: "03TEST"
      url: "https://exemple.test/cartes/TEST265_taille.zip"
      sortie: "cartes_test/TEST265/TEST265_taille.zip"
      taille_octets: {len(CONTENU_ZIP) + 1}  # taille volontairement fausse

sorties:
  cartes_crue_pipeline: "cartes_test"
  manifeste_cartes_crue_pipeline: "cartes_test/manifest.csv"
journal:
  dossier: "logs"
  motif_fichier: "{{date}}_{{etape}}.log"
  format_date: "%Y-%m-%d"
  format_horodatage: "%Y-%m-%dT%H:%M:%S"
"""


class FausseReponse:
    """Fait semblant d'être une réponse HTTP envoyée par morceaux."""

    def __init__(self, contenu):
        self._contenu = contenu

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        for debut in range(0, len(self._contenu), chunk_size):
            yield self._contenu[debut : debut + chunk_size]


class FausseSession:
    """Fait semblant d'être requests.Session et note les URL appelées."""

    def __init__(self):
        self.appels = []

    def get(self, url, timeout=None, stream=False):
        self.appels.append(url)
        if url.endswith(".zip"):
            return FausseReponse(CONTENU_ZIP)
        return FausseReponse(CONTENU_PDF)


def test_run_cartes_sans_internet(tmp_path, monkeypatch):
    """L'étape complète marche avec une fausse session et écrit le bon manifeste."""
    monkeypatch.chdir(tmp_path)  # les chemins relatifs restent dans le dossier de test
    chemin_config = tmp_path / "params_test.yaml"
    chemin_config.write_text(CONFIG_TEST, encoding="utf-8")

    fausse_session = FausseSession()
    manifeste = fc.run(chemin_config, session=fausse_session)

    # 1. Les 3 fichiers sont écrits aux endroits indiqués par la config.
    chemin_zip = Path("cartes_test/TEST265/TEST265_vecteur.zip")
    chemin_pdf = Path("cartes_test/TEST265/TEST265_carte.pdf")
    assert chemin_zip.exists()
    assert chemin_pdf.exists()

    # 2. Les octets téléchargés sont identiques aux fichiers d'origine.
    assert chemin_zip.read_bytes() == CONTENU_ZIP
    assert chemin_pdf.read_bytes() == CONTENU_PDF

    # 3. Le zip est extrait dans le dossier de la config, le pdf non.
    extrait = Path("cartes_test/TEST265/extrait/TEST265_vecteur/couche/test.txt")
    assert extrait.exists()
    assert extrait.read_text(encoding="utf-8") == "bonjour les cartes"
    assert not Path("cartes_test/TEST265/extrait/TEST265_carte").exists()

    # 4. Le manifeste décrit les 3 archives, dont une taille erronée détectée.
    assert manifeste == Path("cartes_test/manifest.csv")
    tableau = pd.read_csv(manifeste)
    assert len(tableau) == 3
    assert list(tableau["taille_ok"]) == [True, True, False]
    assert list(tableau["fichier"]) == [
        "TEST265_vecteur.zip",
        "TEST265_carte.pdf",
        "TEST265_taille.zip",
    ]
    # seule la première archive (un zip) a été extraite
    assert tableau.loc[0, "extraction"] != ""
    assert pd.isna(tableau.loc[1, "extraction"])  # cellule vide -> NaN

    # 5. Les URL appelées viennent de la config, dans l'ordre.
    assert fausse_session.appels == [
        "https://exemple.test/cartes/TEST265_vecteur.zip",
        "https://exemple.test/cartes/TEST265_carte.pdf",
        "https://exemple.test/cartes/TEST265_taille.zip",
    ]
