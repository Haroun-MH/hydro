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
  auteur: "testeur"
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
    client = MlflowClient(tracking_uri=str((tmp_path / config["mlflow"]["suivi_uri"]).resolve()))
    experience = client.get_experiment_by_name(config["mlflow"]["nom_experience"])
    assert experience is not None

    # 2. Le parametre et la metrique factices sont bien enregistres.
    execution = client.get_run(identifiant)
    assert execution.data.params["graine"] == "42"
    assert execution.data.metrics["rmse_factice"] == 0.25


def test_enregistrer_entrainement_et_resume(tmp_path, monkeypatch):
    """Vérifie tags de traçabilité, courbes, scores et artefacts."""
    monkeypatch.chdir(tmp_path)
    config = yaml.safe_load(CONFIG_TEST)
    artefact = tmp_path / "modele.txt"
    artefact.write_text("ok", encoding="utf-8")

    run_entrainement = suivi.enregistrer_entrainement(
        config,
        "fusion-simple",
        42,
        {"learning_rate": 0.001, "liste_ignoree": [1, 2]},
        [{"epoch": 1, "perte": 0.5, "rmse": 0.2, "duree_s": 0.1}],
        {"train": {"rmse": 0.1, "mae": 0.08}, "test": {"rmse": 0.2, "mae": 0.15}},
        artefacts=[artefact],
    )
    run_resume = suivi.enregistrer_resume(
        config,
        "unimodal-B",
        43,
        {"jours_image": 15, "ignore": {"a": 1}},
        {"loo_rmse": 0.45, "loo_mae": 0.41},
        artefacts=[artefact],
    )

    client = MlflowClient(tracking_uri=str((tmp_path / config["mlflow"]["suivi_uri"]).resolve()))
    r1 = client.get_run(run_entrainement)
    assert r1.data.tags["type_modele"] == "fusion-simple"
    assert r1.data.tags["graine"] == "42"
    assert r1.data.tags["auteur"] == "testeur"
    assert "git_commit" in r1.data.tags
    assert "dvc_lock_sha256" in r1.data.tags
    assert r1.data.params == {"learning_rate": "0.001"}
    assert r1.data.metrics["test_rmse"] == 0.2
    assert r1.data.metrics["perte_train"] == 0.5
    assert [a.path for a in client.list_artifacts(run_entrainement)] == ["modele.txt"]

    r2 = client.get_run(run_resume)
    assert r2.data.tags["type_modele"] == "unimodal-B"
    assert r2.data.tags["graine"] == "43"
    assert r2.data.params == {"jours_image": "15"}
    assert r2.data.metrics["loo_rmse"] == 0.45
    assert [a.path for a in client.list_artifacts(run_resume)] == ["modele.txt"]
