"""Journal structuré des étapes du pipeline.

Un fichier par jour et par étape est écrit dans le dossier indiqué par la
section "journal" de configs/params.yaml : logs/{date}_{etape}.log.
Chaque ligne est un événement JSON (date, étape, événement, champs comme le
nombre de lignes, de fichiers, la durée ou les avertissements).
Aucun chemin ni format n'est codé en dur ici : tout vient de la config.
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path


class Journal:
    """Journal d'une étape : écrit des lignes JSON dans son fichier de log."""

    def __init__(self, config, etape):
        self.etape = etape
        self._reglages = config["journal"]
        self._debut = time.perf_counter()
        self._nb_avertissements = 0

        date_jour = datetime.now().strftime(self._reglages["format_date"])
        dossier = Path(self._reglages["dossier"])
        dossier.mkdir(parents=True, exist_ok=True)
        self.chemin = dossier / self._reglages["motif_fichier"].format(
            date=date_jour, etape=etape
        )

        # Un logger dédié par instance : pas de fuite de handler entre étapes
        # ni entre tests successifs dans le même processus.
        self._logger = logging.getLogger(f"hydro.{etape}.{id(self)}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._handler = logging.FileHandler(self.chemin, encoding="utf-8")
        self._handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger.addHandler(self._handler)

    def info(self, evenement, **champs):
        """Écrit un événement (une ligne JSON) dans le fichier de log."""
        contenu = {
            "date": datetime.now().strftime(self._reglages["format_horodatage"]),
            "etape": self.etape,
            "evenement": evenement,
            **champs,
        }
        self._logger.info(json.dumps(contenu, ensure_ascii=False, default=str))

    def avertissement(self, message, **champs):
        """Journalise un avertissement et le compte pour l'événement de fin."""
        self._nb_avertissements += 1
        self.info("avertissement", message=message, **champs)

    def fin(self, **champs):
        """Journalise la fin de l'étape avec sa durée et ses compteurs."""
        contenu = {
            "duree_s": round(time.perf_counter() - self._debut, 3),
            "avertissements": self._nb_avertissements,
        }
        contenu.update(champs)
        self.info("fin", **contenu)

    def fermer(self):
        """Retire et ferme le fichier de log (à appeler dans un finally)."""
        self._logger.removeHandler(self._handler)
        self._handler.close()
