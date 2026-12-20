"""Lance l'étape "validation" (tests de qualité) et journalise son résultat.

La commande pytest est pilotée ici pour écrire un journal structuré de
l'étape (date, étape, nombre de tests, avertissements, durée) dans logs/.
Le chemin du test et les options viennent de configs/params.yaml
(section validation.execution) : rien n'est codé en dur.
"""

import json
import sys
from pathlib import Path

import pytest
import yaml

from src.journal import Journal


def charger_config(chemin_config):
    """Lit le fichier YAML de configuration et renvoie un dictionnaire."""
    with Path(chemin_config).open("r", encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


class CompteurTests:
    """Plugin pytest qui compte les tests joués, les échecs et les avertissements."""

    def __init__(self):
        self.tests = 0
        self.echecs = 0
        self.avertissements = 0

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            self.tests += 1
        if report.failed:
            self.echecs += 1

    def pytest_warning_recorded(self, warning_message, when, nodeid, location):
        self.avertissements += 1


def run(chemin_config):
    """Lance les tests de validation, journalise le bilan, renvoie le code de sortie."""
    config = charger_config(chemin_config)
    execution = config["validation"]["execution"]
    journal = Journal(config, "validation")
    journal.info("debut")
    compteur = CompteurTests()
    try:
        arguments = [execution["chemin_test"], *execution.get("options", [])]
        code = int(pytest.main(arguments, plugins=[compteur]))
        journal.fin(
            lignes=compteur.tests,
            fichiers=1,
            tests=compteur.tests,
            echecs=compteur.echecs,
            avertissements=compteur.avertissements,
        )
        # Petit statut stable : il sert de sortie à l'étape "validation" pour
        # que l'étape "rapport" (qui en dépend) tourne bien après elle.
        chemin_statut = Path(execution["sortie_statut"])
        chemin_statut.parent.mkdir(parents=True, exist_ok=True)
        statut = {
            "tests": compteur.tests,
            "echecs": compteur.echecs,
            "avertissements": compteur.avertissements,
        }
        chemin_statut.write_text(
            json.dumps(statut, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return code
    finally:
        journal.fermer()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.validation.executer_validation <chemin_config>")
    raise SystemExit(run(sys.argv[1]))
