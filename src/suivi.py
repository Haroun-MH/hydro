"""Suivi local des expériences avec MLflow (paramètres, métriques, modèles).

Le stockage et le nom de l'expérience viennent de la section mlflow de
configs/params.yaml. Le dossier local (mlruns/ par défaut) est ignoré par
Git : aucun résultat d'expérience n'est commité.
"""

import hashlib
import os
import subprocess
from pathlib import Path

import mlflow


def configurer(config):
    """Pointe MLflow vers le stockage local et sélectionne l'expérience."""
    # MLflow 3.x met le stockage fichier (mlruns/) en « maintenance » : cette
    # variable autorise explicitement ce mode local, sans serveur ni réseau.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    uri = str(config["mlflow"]["suivi_uri"])
    if "://" not in uri:
        chemin_uri = Path(uri)
        chemin_uri.mkdir(parents=True, exist_ok=True)
        uri = str(chemin_uri.resolve())
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(config["mlflow"]["nom_experience"])

RACINE = Path(__file__).resolve().parents[1]


def hash_commit_git():
    """Hash du commit Git courant (ou 'inconnu' si Git est indisponible)."""
    try:
        sortie = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=RACINE,
            capture_output=True,
            text=True,
            check=True,
        )
        return sortie.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def hash_dvc_lock():
    """Hash SHA-256 de dvc.lock : identifie la version des donnees."""
    chemin = RACINE / "dvc.lock"
    if not chemin.exists():
        return "absent"
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def tags_tracabilite(auteur):
    """Tags de tracabilite demandes par le PDF (git, donnees, auteur)."""
    return {
        "git_commit": hash_commit_git(),
        "dvc_lock_sha256": hash_dvc_lock(),
        "auteur": auteur,
    }


def enregistrer(config, parametres, metriques):
    """Ouvre une expérience locale, logge paramètres et métriques, renvoie l'identifiant."""
    configurer(config)
    with mlflow.start_run() as execution:
        mlflow.log_params(parametres)
        mlflow.log_metrics(metriques)
        return execution.info.run_id


def _memoire_rss_mb():
    """Mémoire RSS courante du processus en Mo (ou None si psutil absent)."""
    try:
        import psutil

        return float(psutil.Process().memory_info().rss / (1024 * 1024))
    except Exception:
        return None


def enregistrer_entrainement(
    config, nom_modele, graine, parametres, historique, scores, artefacts=None
):
    """Enregistre une exécution d'entraînement dans MLflow."""
    configurer(config)

    with mlflow.start_run(run_name=f"{nom_modele}-seed-{graine}") as execution:
        mlflow.set_tag("modele", nom_modele)
        mlflow.set_tag("type_modele", nom_modele)
        mlflow.set_tag("graine", str(graine))
        mlflow.set_tags(
            tags_tracabilite(config["mlflow"].get("auteur", "inconnu"))
        )

        params = {
            cle: valeur
            for cle, valeur in parametres.items()
            if isinstance(valeur, (str, int, float, bool))
        }
        mlflow.log_params(params)

        for ligne in historique:
            epoch = int(ligne["epoch"])
            metriques_epoch = {
                "perte_train": float(ligne["perte"]),
                "rmse_validation": float(ligne["rmse"]),
                "duree_epoch_s": float(ligne["duree_s"]),
            }
            if ligne.get("memoire_rss_mb") is not None:
                metriques_epoch["memoire_rss_mb"] = float(ligne["memoire_rss_mb"])
            mlflow.log_metrics(metriques_epoch, step=epoch)

        for split, metriques_split in scores.items():
            mlflow.log_metrics(
                {
                    f"{split}_rmse": float(metriques_split["rmse"]),
                    f"{split}_mae": float(metriques_split["mae"]),
                }
            )

        for chemin in artefacts or []:
            mlflow.log_artifact(str(chemin))
        return execution.info.run_id


def enregistrer_resume(config, nom_modele, graine, parametres, metriques, artefacts=None):
    """Enregistre une execution sans courbe par epoque (ex. leave-one-out)."""
    configurer(config)

    with mlflow.start_run(run_name=f"{nom_modele}-seed-{graine}") as execution:
        mlflow.set_tag("modele", nom_modele)
        mlflow.set_tag("type_modele", nom_modele)
        mlflow.set_tag("graine", str(graine))
        mlflow.set_tags(
            tags_tracabilite(config["mlflow"].get("auteur", "inconnu"))
        )
        mlflow.log_params(
            {
                cle: valeur
                for cle, valeur in parametres.items()
                if isinstance(valeur, (str, int, float, bool))
            }
        )
        mlflow.log_metrics({cle: float(valeur) for cle, valeur in metriques.items()})
        for chemin in artefacts or []:
            mlflow.log_artifact(str(chemin))
        return execution.info.run_id
