"""Test simple du suivi local MLflow — sans réseau, dans un dossier temporaire.

On logge un paramètre et une métrique factices, puis on vérifie qu'ils sont
bien enregistrés dans le stockage local mlruns/ (ignoré par Git).
"""

import yaml
from mlflow.tracking import MlflowClient

from src import suivi

CONFIG_TEST = """
mlflow:
  suivi_uri: "mlruns"
  nom_experience: "hydro_test"
"""


def test_suivi_logge_parametre_et_metrique(tmp_path, monkeypatch):
    """Un paramètre et une métrique factices sont relus depuis MLflow."""
    monkeypatch.chdir(tmp_path)  # le stockage mlruns/ reste dans le dossier temporaire
    chemin_config = tmp_path / "params_test.yaml"
    chemin_config.write_text(CONFIG_TEST, encoding="utf-8")
    config = yaml.safe_load(chemin_config.read_text(encoding="utf-8"))

    identifiant = suivi.enregistrer(
        config,
        parametres={"graine": 42},
        metriques={"rmse_factice": 0.25},
    )

    # 1. Le stockage local a bien ete cree, avec l'experience demandee.
    assert (tmp_path / config["mlflow"]["suivi_uri"]).exists()
    client = MlflowClient(tracking_uri=config["mlflow"]["suivi_uri"])
    experience = client.get_experiment_by_name(config["mlflow"]["nom_experience"])
    assert experience is not None

    # 2. Le parametre et la metrique factices sont bien enregistres.
    execution = client.get_run(identifiant)
    assert execution.data.params["graine"] == "42"
    assert execution.data.metrics["rmse_factice"] == 0.25
