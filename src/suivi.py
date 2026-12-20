"""Suivi local des expériences avec MLflow (paramètres, métriques, modèles).

Le stockage et le nom de l'expérience viennent de la section mlflow de
configs/params.yaml. Le dossier local (mlruns/ par défaut) est ignoré par
Git : aucun résultat d'expérience n'est commité.
"""

import os

import mlflow


def configurer(config):
    """Pointe MLflow vers le stockage local et sélectionne l'expérience."""
    # MLflow 3.x met le stockage fichier (mlruns/) en « maintenance » : cette
    # variable autorise explicitement ce mode local, sans serveur ni réseau.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(config["mlflow"]["suivi_uri"])
    mlflow.set_experiment(config["mlflow"]["nom_experience"])


def enregistrer(config, parametres, metriques):
    """Ouvre une expérience locale, logge paramètres et métriques, renvoie l'identifiant."""
    configurer(config)
    with mlflow.start_run() as execution:
        mlflow.log_params(parametres)
        mlflow.log_metrics(metriques)
        return execution.info.run_id
