"""Optimisation TPE des hyperparamètres (Tâche 5, Partie B).

La recherche est lancée par Optuna avec un budget fixe déclaré dans
configs/params.yaml. Chaque essai est entraîné uniquement sur le train et
évalué uniquement sur la validation : le split de test n'est jamais chargé ici.
L'objectif est de minimiser le RMSE de validation.

Configurations optimisées avec le même budget :
- unimodal_a : encodeur A + tête A ;
- fusion_simple : fusion par concaténation (jeton d'absence pour B) ;
- fusion_retenue : A entraîné puis B calibré sur les jours image du train.

Chaque essai est tracé dans MLflow dans un run imbriqué du run de configuration.
Les sorties sont écrites dans reports/optimisation_t5.{json,md} et
reports/optimisation_plots/.

Application des meilleurs hyperparamètres (étape séparée, validation
uniquement, test jamais chargé) :

    python -m src.optimisation.optimisation configs/params.yaml \
        --appliquer-meilleurs

ré-entraîne chaque configuration gagnante de ``reports/optimisation_t5.json``
sur les graines de confirmation, écrit les checkpoints
``models/optimises/<configuration>_seed<graine>.pt`` (même nom de fichier
que les checkpoints T4 attendus par ``src/evaluation/predictions.py`` sous
``models/``), la configuration modèle effective de chaque configuration
(l'architecture peut changer, p. ex. ``cache_a``) et l'artefact
``reports/modeles_optimises_t5.json`` décrivant l'étape suivante
(re-gel des prédictions). Les checkpoints T4 sous ``models/`` ne sont pas
écrasés par défaut.
"""

import argparse
import copy
import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

# Dépendances lourdes importées de façon tolérante : les fonctions pures
# (plan d'application, extraction des meilleurs hyperparamètres, noms de
# checkpoints) restent utilisables et testables sans torch/optuna/mlflow.
# Toute fonction qui en a réellement besoin échoue avec un message clair.
try:
    import mlflow
    import optuna
    import torch

    from src import suivi
    from src.data.dataset import CIBLE, COLONNES_A, MultimodalDataset
    from src.evaluation.evaluation import metriques
    from src.models.multimodal import construire_modele
    from src.training.entrainement import entrainer
    from src.training.fusion_retenue import (
        _entrainer_b_sur_train_image,
        calibrer_beta,
    )
    from src.training.fusion_simple import ModeleFusionSimple
    from src.training.unimodal import ModeleUnimodalA
    from src.training.unimodal_b import _leave_one_out

    _ERREUR_DEPENDANCES = None
except ImportError as _exc:  # pragma: no cover - dépend de l'environnement
    mlflow = optuna = torch = suivi = None
    CIBLE = COLONNES_A = MultimodalDataset = metriques = None
    construire_modele = entrainer = None
    _entrainer_b_sur_train_image = calibrer_beta = None
    ModeleFusionSimple = ModeleUnimodalA = _leave_one_out = None
    _ERREUR_DEPENDANCES = _exc


def _exiger_dependances():
    if _ERREUR_DEPENDANCES is not None:
        raise RuntimeError(
            "Optimisation impossible ici : torch, optuna, mlflow ou les "
            f"modules d'entraînement sont absents ({_ERREUR_DEPENDANCES}). "
            "Lancer cette étape sur la machine disposant de torch et des "
            "données."
        )

NOMS_AFFICHAGE = {
    "unimodal_a": "Unimodal A",
    "fusion_simple": "Fusion simple",
    "fusion_retenue": "Fusion retenue",
}


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def extraire_tenseurs(dataset, bruit=0.0, graine_bruit=0):
    """Extrait A, s, a et la cible en tenseurs, sans passer par __getitem__.

    Reproduit la normalisation et le bruit gaussien du dataset sur le train.
    Utilisé une seule fois par split pour accélérer la recherche ; aucun
    tenseur du split test n'est construit ici.
    """
    donnees = dataset.donnees
    x_a = torch.tensor(
        donnees[COLONNES_A].to_numpy(dtype=np.float32), dtype=torch.float32
    )
    x_a = (x_a - dataset.moyenne) / dataset.ecart_type
    if bruit > 0:
        generateur = torch.Generator().manual_seed(int(graine_bruit))
        x_a = x_a + torch.randn(x_a.shape, generator=generateur) * float(bruit)
    a = torch.tensor(
        donnees["a"].to_numpy(dtype=np.float32), dtype=torch.float32
    ).reshape(-1, 1)
    s = torch.tensor(
        donnees["s"].to_numpy(dtype=np.float32), dtype=torch.float32
    ).reshape(-1, 1)
    s = s * (a > 0.5).to(s.dtype)
    y = torch.tensor(
        donnees[CIBLE].to_numpy(dtype=np.float32), dtype=torch.float32
    ).reshape(-1, 1)
    return x_a, s, a, y


def preparer_donnees(dataset_train, dataset_validation, config_modele, graine_bruit):
    """Prépare train et validation uniquement, tenseurs propres.

    Le bruit d'augmentation n'est plus appliqué ici en une fois : le
    trainer le re-tire à chaque époque (bruit_normalise de la config),
    sinon les deux bruits se cumuleraient.
    """
    x_a_train, s_train, a_train, y_train = extraire_tenseurs(
        dataset_train, bruit=0.0, graine_bruit=graine_bruit
    )
    x_a_val, s_val, a_val, y_val = extraire_tenseurs(
        dataset_validation, bruit=0.0
    )
    images_train = dataset_train.donnees.loc[dataset_train.donnees["a"] == 1]
    x_a_img_clair = x_a_train[dataset_train.donnees["a"].to_numpy() > 0.5]
    x_s_img = torch.tensor(
        images_train["s"].to_numpy(dtype=np.float32), dtype=torch.float32
    ).reshape(-1, 1)
    y_img = torch.tensor(
        images_train[CIBLE].to_numpy(dtype=np.float32), dtype=torch.float32
    ).reshape(-1, 1)
    return {
        "x_a_train": x_a_train,
        "s_train": s_train,
        "a_train": a_train,
        "y_train": y_train,
        "x_a_val": x_a_val,
        "s_val": s_val,
        "a_val": a_val,
        "y_val": y_val,
        "x_a_img_clair": x_a_img_clair,
        "x_s_img": x_s_img,
        "y_img": y_img,
        "masque_img_train": a_train.ravel() > 0.5,
        "n_train": int(len(dataset_train)),
        "n_validation": int(len(dataset_validation)),
        "n_images_train": int((a_train.ravel() > 0.5).sum()),
        "n_images_validation": int((a_val.ravel() > 0.5).sum()),
    }


def construire_config_essai(config_base, hyperparams):
    """Applique les hyperparamètres d'un essai à une copie de model.yaml."""
    config = copy.deepcopy(config_base)
    cache_a = int(hyperparams["cache_a"])
    config["modalites"]["A"]["cache"] = cache_a
    config["modalites"]["A"]["dropout"] = float(hyperparams["dropout_a"])
    config["tetes"]["A"]["entree"] = cache_a
    cache_b = int(config_base["modalites"]["B"]["cache"])
    config["fusion"]["concatenation"]["entree"] = cache_a + cache_b + 1
    for cle in ("modality_dropout", "poids_perte_auxiliaire"):
        if cle in hyperparams:
            config["entrainement"][cle] = float(hyperparams[cle])
    return config


def suggerer_hyperparametres(trial, config_optimisation, configuration):
    """Échantillonne l'espace commun et l'espace propre à la configuration."""
    specs = dict(config_optimisation["espace_commun"])
    specs.update(
        config_optimisation.get("espace_par_configuration", {}).get(
            configuration, {}
        )
    )
    hyperparams = {}
    for nom, spec in specs.items():
        type_spec = spec["type"]
        if type_spec == "log_uniform":
            hyperparams[nom] = trial.suggest_float(
                nom,
                float(spec["min"]),
                float(spec["max"]),
                log=True,
            )
        elif type_spec == "uniform":
            hyperparams[nom] = trial.suggest_float(
                nom,
                float(spec["min"]),
                float(spec["max"]),
            )
        elif type_spec == "categorical":
            hyperparams[nom] = trial.suggest_categorical(
                nom, list(spec["choices"])
            )
        else:
            raise ValueError(f"Type d'hyperparamètre inconnu : {type_spec}")
    return hyperparams


def _evaluer_prediction(modele, x, y, *autres_entrees):
    modele.eval()
    with torch.no_grad():
        prediction = modele(x, *autres_entrees)
        resultat = metriques(prediction, y)
    return float(resultat["rmse"]), float(resultat["mae"])


def executer_essai(
    configuration,
    hyperparams,
    config_base,
    donnees,
    params_optimisation,
    graine=None,
    callback_epoch=None,
    retourner_modele=False,
):
    """Entraîne et évalue un essai sur la validation uniquement.

    Avec ``retourner_modele=True``, le modèle entraîné est ajouté au
    résultat sous la clé ``modele`` (non sérialisable en JSON : à retirer
    avant écriture), pour pouvoir sauvegarder son checkpoint.
    """
    _exiger_dependances()
    config = construire_config_essai(config_base, hyperparams)
    graine_utilisee = int(
        params_optimisation["graine_recherche"] if graine is None else graine
    )
    parametres = dict(config["entrainement"])
    parametres.update(
        {
            "graine": graine_utilisee,
            "learning_rate": float(hyperparams["learning_rate"]),
            "learning_rate_encodeur": float(hyperparams["learning_rate_encodeur"]),
            "taille_lot": int(hyperparams["taille_lot"]),
            "weight_decay": float(hyperparams["weight_decay"]),
            "epoques": int(params_optimisation["epoques_max"]),
            "patience": int(params_optimisation["patience"]),
            "epoques_gel_encodeurs": int(hyperparams["epoques_gel_encodeurs"]),
        }
    )
    debut = time.perf_counter()
    if configuration == "unimodal_a":
        torch.manual_seed(graine_utilisee)
        modele = ModeleUnimodalA(config)
        modele, historique, meilleur_epoch = entrainer(
            modele,
            (donnees["x_a_train"], donnees["y_train"]),
            (donnees["x_a_val"], donnees["y_val"]),
            parametres,
            callback_epoch=callback_epoch,
        )
        rmse_val, mae_val = _evaluer_prediction(
            modele, donnees["x_a_val"], donnees["y_val"]
        )
        beta_calibre = None
    elif configuration == "fusion_simple":
        modele = ModeleFusionSimple(config, graine_utilisee)
        entree_train = torch.cat(
            [donnees["x_a_train"], donnees["s_train"], donnees["a_train"]], dim=1
        )
        entree_val = torch.cat(
            [donnees["x_a_val"], donnees["s_val"], donnees["a_val"]], dim=1
        )
        modele, historique, meilleur_epoch = entrainer(
            modele,
            (entree_train, donnees["y_train"]),
            (entree_val, donnees["y_val"]),
            parametres,
            callback_epoch=callback_epoch,
        )
        rmse_val, mae_val = _evaluer_prediction(
            modele, entree_val, donnees["y_val"]
        )
        beta_calibre = None
    elif configuration == "fusion_retenue":
        torch.manual_seed(graine_utilisee)
        modele_a = ModeleUnimodalA(config)
        modele_a, historique, meilleur_epoch = entrainer(
            modele_a,
            (donnees["x_a_train"], donnees["y_train"]),
            (donnees["x_a_val"], donnees["y_val"]),
            parametres,
            callback_epoch=callback_epoch,
        )
        y_b_loo = _leave_one_out(
            donnees["x_s_img"], donnees["y_img"], graine_utilisee, config
        )
        with torch.no_grad():
            y_a_img = (
                modele_a(donnees["x_a_img_clair"])
                .detach()
                .cpu()
                .numpy()
                .ravel()
            )
        beta_calibre, _ = calibrer_beta(
            donnees["y_img"].numpy().ravel(), y_a_img, y_b_loo
        )
        config_graine = copy.deepcopy(config)
        config_graine["fusion"]["retenue"]["beta"] = float(beta_calibre)
        modele_b = _entrainer_b_sur_train_image(
            donnees["x_s_img"],
            donnees["y_img"],
            graine_utilisee,
            config,
        )
        modele = construire_modele(
            config_graine, fusion="retenue", graine=graine_utilisee
        )
        modele.encodeur_a.load_state_dict(modele_a.encodeur.state_dict())
        modele.tete_a.load_state_dict(modele_a.tete.state_dict())
        modele.encodeur_b.load_state_dict(modele_b.encodeur.state_dict())
        modele.tete_b.load_state_dict(modele_b.tete.state_dict())
        # Décalage de centrage de B : sans lui, predire_b renverrait une
        # valeur centrée (~0) au lieu d'un niveau en mètres (~4,2).
        modele.decalage_b.copy_(modele_b.decalage_b)
        rmse_val, mae_val = _evaluer_prediction(
            modele,
            donnees["x_a_val"],
            donnees["y_val"],
            donnees["s_val"],
            donnees["a_val"],
        )
    else:
        raise ValueError(f"Configuration inconnue : {configuration}")

    resultat = {
        "rmse_validation": float(rmse_val),
        "mae_validation": float(mae_val),
        "meilleur_epoch": int(meilleur_epoch),
        "epoques": int(len(historique)),
        "duree_s": float(time.perf_counter() - debut),
        "beta_calibre": (
            float(beta_calibre) if beta_calibre is not None else None
        ),
    }
    if retourner_modele:
        resultat["modele"] = modele
    return resultat


def calculer_importance(study, graine):
    """Importance des hyperparamètres via Optuna, avec repli robuste."""
    _exiger_dependances()
    try:
        importance = optuna.importance.get_param_importances(study)
    except Exception:
        evaluateur = optuna.importance.MeanDecreaseImpurityImportanceEvaluator(
            seed=int(graine)
        )
        importance = optuna.importance.get_param_importances(
            study, evaluator=evaluateur
        )
    return {
        str(cle): float(valeur)
        for cle, valeur in sorted(
            importance.items(), key=lambda item: item[1], reverse=True
        )
    }


def _valeur_json(valeur):
    if isinstance(valeur, (np.integer,)):
        return int(valeur)
    if isinstance(valeur, (np.floating,)):
        return float(valeur)
    return valeur


def construire_historique(study):
    """Historique lisible des essais avec meilleur RMSE cumulé."""
    historique = []
    meilleur_cumule = float("inf")
    for trial in study.trials:
        valeur = trial.value if trial.state.name == "COMPLETE" else None
        if valeur is not None:
            meilleur_cumule = min(meilleur_cumule, float(valeur))
        historique.append(
            {
                "numero": int(trial.number),
                "etat": trial.state.name,
                "rmse_validation": float(valeur) if valeur is not None else None,
                "meilleur_rmse_cumule": (
                    float(meilleur_cumule)
                    if np.isfinite(meilleur_cumule)
                    else None
                ),
                "params": {
                    str(cle): _valeur_json(val) for cle, val in trial.params.items()
                },
                "duree_s": trial.user_attrs.get("duree_s"),
                "meilleur_epoch": trial.user_attrs.get("meilleur_epoch"),
                "epoques": trial.user_attrs.get("epoques"),
                "mlflow_run_id": trial.user_attrs.get("mlflow_run_id"),
            }
        )
    return historique


def calculer_sensibilite(historique, config_optimisation, configuration):
    """Regroupe les essais complets par valeur d'hyperparamètre."""
    specs = dict(config_optimisation["espace_commun"])
    specs.update(
        config_optimisation.get("espace_par_configuration", {}).get(
            configuration, {}
        )
    )
    complets = [
        ligne
        for ligne in historique
        if ligne["etat"] == "COMPLETE" and ligne["rmse_validation"] is not None
    ]
    sensibilite = {}
    for nom in specs:
        groupes = defaultdict(list)
        for ligne in complets:
            if nom in ligne["params"]:
                groupes[str(ligne["params"][nom])].append(
                    float(ligne["rmse_validation"])
                )
        entrees = []
        for valeur, scores in groupes.items():
            entrees.append(
                {
                    "valeur": valeur,
                    "n": len(scores),
                    "rmse_moyen": float(np.mean(scores)),
                    "rmse_min": float(np.min(scores)),
                }
            )
        try:
            entrees.sort(key=lambda item: float(item["valeur"]))
        except (TypeError, ValueError):
            entrees.sort(key=lambda item: item["valeur"])
        sensibilite[nom] = entrees
    return sensibilite


def confirmer_configuration(
    configuration,
    hyperparams,
    config_base,
    donnees,
    params_optimisation,
):
    """Ré-entraîne le meilleur essai sur plusieurs graines en validation."""
    graines = [int(g) for g in params_optimisation["graines_confirmation"]]
    par_graine = []
    for graine in graines:
        resultat = executer_essai(
            configuration,
            hyperparams,
            config_base,
            donnees,
            params_optimisation,
            graine=graine,
        )
        par_graine.append({"graine": graine, **resultat})
    resume = {}
    for cle in ("rmse_validation", "mae_validation"):
        valeurs = [ligne[cle] for ligne in par_graine]
        resume[cle] = {
            "moyenne": float(np.mean(valeurs)),
            "ecart_type": float(np.std(valeurs, ddof=0)),
        }
    return {"graines": graines, "par_graine": par_graine, "resume": resume}


def _tracer_historique(historique, chemin, titre):
    complets = [
        ligne
        for ligne in historique
        if ligne["etat"] == "COMPLETE" and ligne["rmse_validation"] is not None
    ]
    meilleurs = [
        ligne
        for ligne in historique
        if ligne["meilleur_rmse_cumule"] is not None
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    if complets:
        ax.scatter(
            [ligne["numero"] for ligne in complets],
            [ligne["rmse_validation"] for ligne in complets],
            color="#2563eb",
            label="Essais complétés",
            zorder=3,
        )
    if meilleurs:
        ax.step(
            [ligne["numero"] for ligne in meilleurs],
            [ligne["meilleur_rmse_cumule"] for ligne in meilleurs],
            where="post",
            color="#b45309",
            label="Meilleur RMSE cumulé",
        )
    ax.set_xlabel("Numéro d'essai")
    ax.set_ylabel("RMSE validation (m)")
    ax.set_title(titre)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def _tracer_importance(importance, chemin, titre):
    if not importance:
        return
    noms = list(importance.keys())
    valeurs = [importance[nom] for nom in noms]
    fig, ax = plt.subplots(figsize=(8.0, 0.45 * len(noms) + 1.8))
    positions = np.arange(len(noms))
    ax.barh(positions, valeurs, color="#0f766e", alpha=0.9)
    ax.set_yticks(positions)
    ax.set_yticklabels(noms, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Importance relative")
    ax.set_title(titre)
    for position, valeur in zip(positions, valeurs, strict=True):
        ax.text(valeur, position, f" {valeur:.3f}", va="center", fontsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def _tracer_sensibilite(historique, importance, chemin, titre):
    if not importance:
        return
    top = list(importance.keys())[:3]
    top = [nom for nom in top if nom]
    if not top:
        return
    fig, axes = plt.subplots(1, len(top), figsize=(5.2 * len(top), 4.0))
    if len(top) == 1:
        axes = [axes]
    complets = [
        ligne
        for ligne in historique
        if ligne["etat"] == "COMPLETE" and ligne["rmse_validation"] is not None
    ]
    for ax, nom in zip(axes, top, strict=True):
        points = [
            (ligne["params"][nom], ligne["rmse_validation"])
            for ligne in complets
            if nom in ligne["params"]
        ]
        if not points:
            ax.set_visible(False)
            continue
        valeurs_x = [point[0] for point in points]
        valeurs_y = [point[1] for point in points]
        numerique = all(
            isinstance(valeur, (int, float)) and not isinstance(valeur, bool)
            for valeur in valeurs_x
        )
        if numerique:
            ax.scatter(valeurs_x, valeurs_y, color="#7c3aed", alpha=0.85)
        else:
            groupes = defaultdict(list)
            for x, y in points:
                groupes[str(x)].append(y)
            noms = list(groupes.keys())
            moyennes = [float(np.mean(groupes[cle])) for cle in noms]
            ax.bar(np.arange(len(noms)), moyennes, color="#7c3aed", alpha=0.85)
            ax.set_xticks(np.arange(len(noms)))
            ax.set_xticklabels(noms, rotation=30, ha="right")
        ax.set_xlabel(nom)
        ax.set_ylabel("RMSE validation (m)")
        ax.set_title(nom, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.3)
    fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def optimiser_configuration(
    configuration,
    config_base,
    donnees,
    params_optimisation,
    params,
    dossier_plots,
):
    """Lance le study Optuna d'une configuration et journalise dans MLflow."""
    _exiger_dependances()
    nom_affichage = NOMS_AFFICHAGE.get(configuration, configuration)
    suivi.configurer(params)
    n_trials = int(params_optimisation["n_trials_par_configuration"])
    graine = int(params_optimisation["graine_recherche"])
    plots = []
    with mlflow.start_run(run_name=f"t5-optuna-{configuration}") as run_parent:
        parent_run_id = run_parent.info.run_id
        mlflow.set_tags(
            {
                **suivi.tags_tracabilite(
                    params["mlflow"].get("auteur", "inconnu")
                ),
                "modele": f"optuna-{configuration}",
                "type_modele": "optimisation",
                "configuration": configuration,
                "budget_essais": str(n_trials),
            }
        )
        mlflow.log_params(
            {
                "configuration": configuration,
                "n_trials": n_trials,
                "epoques_max": int(params_optimisation["epoques_max"]),
                "patience": int(params_optimisation["patience"]),
                "graine_recherche": graine,
                "sampler": "TPESampler",
                "pruner": "MedianPruner",
            }
        )

        sampler = optuna.samplers.TPESampler(
            seed=graine,
            n_startup_trials=int(
                params_optimisation.get("n_startup_trials", 2)
            ),
        )
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=int(
                params_optimisation.get("pruner_n_startup_trials", 2)
            ),
            n_warmup_steps=int(
                params_optimisation.get("pruner_n_warmup_steps", 5)
            ),
        )
        study = optuna.create_study(
            study_name=f"t5_partie_b_{configuration}",
            direction="minimize",
            sampler=sampler,
            pruner=pruner,
        )

        def objective(trial):
            hyperparams = suggerer_hyperparametres(
                trial, params_optimisation, configuration
            )
            etat = "COMPLETE"
            resultat = None
            erreur = None
            run_id = None
            meilleur_courant = {"rmse": float("inf")}
            debut = time.perf_counter()

            def callback_epoch(epoch, rmse_val):
                meilleur_courant["rmse"] = min(
                    meilleur_courant["rmse"], float(rmse_val)
                )
                trial.report(float(rmse_val), int(epoch))
                if trial.should_prune():
                    raise optuna.TrialPruned()

            with mlflow.start_run(
                nested=True, run_name=f"{configuration}-trial-{trial.number}"
            ) as run_trial:
                run_id = run_trial.info.run_id
                mlflow.set_tags(
                    {
                        "modele": f"optuna-{configuration}",
                        "type_modele": "essai_optimisation",
                        "configuration": configuration,
                        "essai": str(trial.number),
                    }
                )
                mlflow.log_params(
                    {str(cle): _valeur_json(v) for cle, v in hyperparams.items()}
                )
                try:
                    resultat = executer_essai(
                        configuration,
                        hyperparams,
                        config_base,
                        donnees,
                        params_optimisation,
                        graine=graine,
                        callback_epoch=callback_epoch,
                    )
                except optuna.TrialPruned:
                    etat = "PRUNED"
                    mlflow.set_tag("etat_essai", etat)
                    mlflow.log_metrics(
                        {
                            "rmse_validation_meilleur_courant": float(
                                meilleur_courant["rmse"]
                            ),
                            "duree_essai_s": float(
                                time.perf_counter() - debut
                            ),
                        }
                    )
                except Exception as exc:  # noqa: BLE001 - journalisation puis arrêt
                    etat = "FAILED"
                    mlflow.set_tag("etat_essai", etat)
                    mlflow.log_text(
                        traceback.format_exc(), "erreur_essai.txt"
                    )
                    erreur = exc
                else:
                    mlflow.set_tag("etat_essai", etat)
                    metriques_run = {
                        "rmse_validation": float(
                            resultat["rmse_validation"]
                        ),
                        "mae_validation": float(resultat["mae_validation"]),
                        "meilleur_epoch": float(resultat["meilleur_epoch"]),
                        "epoques_realisees": float(resultat["epoques"]),
                        "duree_essai_s": float(resultat["duree_s"]),
                    }
                    if resultat.get("beta_calibre") is not None:
                        metriques_run["beta_calibre"] = float(
                            resultat["beta_calibre"]
                        )
                    mlflow.log_metrics(metriques_run)

            trial.set_user_attr("mlflow_run_id", run_id)
            trial.set_user_attr("etat_essai", etat)
            if resultat is not None:
                trial.set_user_attr("duree_s", resultat["duree_s"])
                trial.set_user_attr(
                    "meilleur_epoch", resultat["meilleur_epoch"]
                )
                trial.set_user_attr("epoques", resultat["epoques"])
            if erreur is not None:
                raise erreur
            if etat == "PRUNED":
                raise optuna.TrialPruned()
            return float(resultat["rmse_validation"])

        debut_study = time.perf_counter()
        study.optimize(objective, n_trials=n_trials, catch=())
        temps_recherche = time.perf_counter() - debut_study
        if not study.best_trials:
            raise RuntimeError(
                f"Aucun essai complété pour la configuration {configuration}."
            )
        meilleur = study.best_trial
        importance = calculer_importance(study, graine)
        historique = construire_historique(study)
        sensibilite = calculer_sensibilite(
            historique, params_optimisation, configuration
        )
        confirmation = confirmer_configuration(
            configuration,
            meilleur.params,
            config_base,
            donnees,
            params_optimisation,
        )

        chemin_hist = Path(dossier_plots) / (
            f"{configuration}_historique_optimisation.png"
        )
        chemin_imp = Path(dossier_plots) / (
            f"{configuration}_importance_hyperparametres.png"
        )
        chemin_sens = Path(dossier_plots) / (
            f"{configuration}_sensibilite_hyperparametres.png"
        )
        Path(dossier_plots).mkdir(parents=True, exist_ok=True)
        _tracer_historique(
            historique,
            chemin_hist,
            f"Historique Optuna — {nom_affichage}",
        )
        _tracer_importance(
            importance,
            chemin_imp,
            f"Importance des hyperparamètres — {nom_affichage}",
        )
        _tracer_sensibilite(
            historique,
            importance,
            chemin_sens,
            f"Sensibilité des 3 paramètres les plus influents — {nom_affichage}",
        )
        plots = [
            Path(chemin).as_posix()
            for chemin in (chemin_hist, chemin_imp, chemin_sens)
            if Path(chemin).exists()
        ]

        mlflow.log_metrics(
            {
                "meilleur_numero_essai": float(meilleur.number),
                "meilleur_rmse_validation": float(meilleur.value),
                "duree_recherche_s": float(temps_recherche),
                "confirmation_rmse_validation_moyenne": float(
                    confirmation["resume"]["rmse_validation"]["moyenne"]
                ),
                "confirmation_rmse_validation_ecart_type": float(
                    confirmation["resume"]["rmse_validation"]["ecart_type"]
                ),
                "confirmation_mae_validation_moyenne": float(
                    confirmation["resume"]["mae_validation"]["moyenne"]
                ),
            }
        )
        mlflow.log_params(
            {
                f"meilleur_{cle}": _valeur_json(valeur)
                for cle, valeur in meilleur.params.items()
            }
        )
        for ligne in confirmation["par_graine"]:
            mlflow.log_metrics(
                {
                    f"confirmation_rmse_seed{ligne['graine']}": float(
                        ligne["rmse_validation"]
                    ),
                    f"confirmation_mae_seed{ligne['graine']}": float(
                        ligne["mae_validation"]
                    ),
                }
            )
        resultat_configuration = {
            "nom_affichage": nom_affichage,
            "direction": "minimize",
            "metrique_objectif": "rmse_validation",
            "nb_essais": len(study.trials),
            "nb_essais_completes": int(
                sum(
                    1
                    for trial in study.trials
                    if trial.state.name == "COMPLETE"
                )
            ),
            "nb_essais_elagues": int(
                sum(
                    1
                    for trial in study.trials
                    if trial.state.name == "PRUNED"
                )
            ),
            "meilleur_essai": {
                "numero": int(meilleur.number),
                "rmse_validation": float(meilleur.value),
                "params": {
                    str(cle): _valeur_json(val)
                    for cle, val in meilleur.params.items()
                },
                "mlflow_run_id": historique[int(meilleur.number)][
                    "mlflow_run_id"
                ],
            },
            "importance_hyperparametres": importance,
            "sensibilite_hyperparametres": sensibilite,
            "historique_optimisation": historique,
            "confirmation_validation": confirmation,
            "temps_recherche_s": float(temps_recherche),
            "mlflow_run_id": parent_run_id,
            "plots": plots,
        }
        mlflow.log_text(
            json.dumps(resultat_configuration, ensure_ascii=False, indent=2),
            "resume_configuration.json",
        )
    return resultat_configuration


def _fmt(valeur, decimales=4):
    if valeur is None:
        return "n/a"
    return f"{float(valeur):.{decimales}f}"


def _pm(bloc, decimales=4):
    return (
        f"{_fmt(bloc['moyenne'], decimales)} ± "
        f"{_fmt(bloc['ecart_type'], decimales)}"
    )


def rediger_markdown(resultat, params_optimisation, params):
    meta = resultat["meta"]
    budget = meta["budget"]
    lignes = [
        "# Optimisation des hyperparamètres — Tâche 5 (Partie B)",
        "",
        "## Protocole",
        "",
        f"- Outil : Optuna {meta['version_optuna']}, échantillonneur TPE "
        f"({budget['n_startup_trials']} essais d'initialisation), "
        f"élagage MedianPruner ({budget['pruner_n_startup_trials']} essais "
        f"d'initialisation, {budget['pruner_n_warmup_steps']} époques de "
        "chauffe).",
        f"- Budget fixe : {budget['n_trials_par_configuration']} essais par "
        f"configuration × {len(budget['configurations'])} configurations = "
        f"{budget['total_essais']} essais ; au plus "
        f"{budget['epoques_max']} époques par essai, patience "
        f"{budget['patience']}, graine de recherche {budget['graine_recherche']}.",
        "- Données utilisées : train uniquement pour l'entraînement, "
        "validation uniquement pour l'objectif et l'early stopping. "
        "Le split test n'est jamais chargé dans cette étape.",
        f"- Train : {meta['donnees']['n_train']} jours dont "
        f"{meta['donnees']['n_images_train']} jours image ; validation : "
        f"{meta['donnees']['n_validation']} jours dont "
        f"{meta['donnees']['n_images_validation']} jours image.",
        f"- Confirmation du meilleur essai : ré-entraînement sur les graines "
        f"{budget['graines_confirmation']} en validation.",
        "",
        "## Espace de recherche",
        "",
        "| Hyperparamètre | Type | Domaine |",
        "|---|---|---|",
    ]
    for nom, spec in params_optimisation["espace_commun"].items():
        if spec["type"] == "categorical":
            domaine = str(spec["choices"])
            type_libelle = "catégoriel"
        else:
            domaine = f"[{spec['min']} ; {spec['max']}]"
            type_libelle = spec["type"]
        lignes.append(f"| {nom} | {type_libelle} | {domaine} |")
    for configuration, specs in params_optimisation.get(
        "espace_par_configuration", {}
    ).items():
        for nom, spec in specs.items():
            if spec["type"] == "categorical":
                domaine = str(spec["choices"])
                type_libelle = "catégoriel"
            else:
                domaine = f"[{spec['min']} ; {spec['max']}]"
                type_libelle = spec["type"]
            lignes.append(
                f"| {nom} ({configuration}) | {type_libelle} | {domaine} |"
            )
    lignes.extend(
        [
            "",
            "Justification : les taux d'apprentissage des têtes/fusion et des "
            "encodeurs sont séparés ; la taille de lot, la dimension de la "
            "représentation A, le dropout, le weight decay et la durée de gel "
            "des encodeurs sont communs. La fusion simple ajoute le modality "
            "dropout et le poids de la perte auxiliaire. La fusion retenue "
            "n'a pas de paramètre de fusion appris (beta est calibré sur les "
            "jours image du train) et aucun jour image n'est présent en "
            "validation : ses hyperparamètres propres à B ne sont donc pas "
            "optimisés sur la validation.",
            "",
            "## Résultats par configuration",
            "",
        ]
    )
    for resultat_config in resultat["configurations"].values():
        meilleur = resultat_config["meilleur_essai"]
        confirmation = resultat_config["confirmation_validation"]
        lignes.extend(
            [
                f"### {resultat_config['nom_affichage']}",
                "",
                f"- Essais : {resultat_config['nb_essais']} "
                f"({resultat_config['nb_essais_completes']} complétés, "
                f"{resultat_config['nb_essais_elagues']} élagués).",
                f"- Meilleur essai : n° {meilleur['numero']}, RMSE validation "
                f"{_fmt(meilleur['rmse_validation'])} m.",
                f"- Confirmation validation : RMSE "
                f"{_pm(confirmation['resume']['rmse_validation'])} m ; MAE "
                f"{_pm(confirmation['resume']['mae_validation'])} m.",
                f"- Run MLflow parent : `{resultat_config['mlflow_run_id']}`.",
                "",
                "Meilleurs hyperparamètres :",
                "",
                "| Hyperparamètre | Valeur |",
                "|---|---|",
            ]
        )
        for cle, valeur in meilleur["params"].items():
            lignes.append(f"| {cle} | {valeur} |")
        lignes.extend(
            [
                "",
                "Importance des hyperparamètres (Optuna) :",
                "",
                "| Hyperparamètre | Importance |",
                "|---|---:|",
            ]
        )
        for cle, valeur in resultat_config["importance_hyperparametres"].items():
            lignes.append(f"| {cle} | {_fmt(valeur)} |")
        top = list(resultat_config["importance_hyperparametres"].keys())[:3]
        lignes.extend(["", "Sensibilité observée (essais complétés) :", ""])
        for param in top:
            groupes = [
                item
                for item in resultat_config["sensibilite_hyperparametres"].get(
                    param, []
                )
                if item["n"] > 0
            ]
            if not groupes:
                continue
            meilleur_groupe = min(groupes, key=lambda item: item["rmse_moyen"])
            lignes.append(
                f"- `{param}` : valeur la plus favorable observée "
                f"`{meilleur_groupe['valeur']}` "
                f"(RMSE moyen validation {_fmt(meilleur_groupe['rmse_moyen'])} m "
                f"sur {meilleur_groupe['n']} essai(s))."
            )
        lignes.extend(
            [
                "",
                "Historique complet : voir `reports/optimisation_t5.json` et "
                f"les figures de `{params['sorties']['dossier_plots_optimisation']}`.",
                "",
                "| Essai | État | RMSE validation (m) | Meilleure époque | Durée (s) |",
                "|---:|---|---:|---:|---:|",
            ]
        )
        for ligne in resultat_config["historique_optimisation"]:
            lignes.append(
                f"| {ligne['numero']} | {ligne['etat']} | "
                f"{_fmt(ligne['rmse_validation'], 6)} | "
                f"{ligne['meilleur_epoch'] if ligne['meilleur_epoch'] is not None else 'n/a'} | "
                f"{_fmt(ligne['duree_s'], 2)} |"
            )
        if resultat_config["nb_essais_completes"] < 4:
            lignes.extend(
                [
                    "",
                    f"Lecture : seuls {resultat_config['nb_essais_completes']} "
                    f"essais sur {resultat_config['nb_essais']} sont allés au "
                    "bout (les autres ont été élagués tôt par MedianPruner). "
                    "L'importance et la sensibilité ci-dessus sont donc "
                    "indicatives et ne suffisent pas à conclure sur les "
                    "hyperparamètres les plus influents ; pour les paramètres "
                    "continus, chaque essai complété a en outre une valeur "
                    "unique, d'où des groupes de taille 1.",
                ]
            )
        lignes.append("")
    n_images_validation = int(meta["donnees"]["n_images_validation"])
    lignes.extend(
        [
            "## Lecture, équité et limites",
            "",
            f"- Aucun jour image en validation ({n_images_validation}) : la "
            "fusion retenue se réduit à y_A (a = 0, beta inactif) et la fusion "
            "simple n'utilise que son jeton d'absence pour B. Les scores de "
            "validation ne mesurent donc pas l'apport de la modalité B ; "
            "Unimodal A et Fusion retenue partagent le même espace commun, "
            "le même objectif et la même graine, ce qui explique qu'ils "
            "retrouvent les mêmes essais et les mêmes scores de validation.",
            "- Équité : les configurations optimisées (Unimodal A, Fusion "
            "simple, Fusion retenue) ont reçu exactement le même budget "
            "(même nombre d'essais, mêmes époques max, même patience, même "
            "graine, même échantillonneur TPE et même élagueur), sur les "
            "mêmes données de train et de validation. Les baselines sans "
            "hyperparamètre (persistance) ou résolues par moindres carrés "
            "(régression linéaire exacte) ne demandent pas de réglage ; la "
            "régression linéaire torch conserve les réglages T4.",
            "- L'optimisation porte uniquement sur la validation ; aucun score "
            "de test n'est calculé dans cette étape.",
            "- Unimodal B n'est pas optimisé ici : il n'y a aucun jour image "
            "en validation et son protocole T4 est un leave-one-out sur les "
            f"jours image du train ({int(meta['donnees']['n_images_train'])} jours).",
            "- La modalité B étant absente de la validation, les essais ne "
            "permettent pas de sélectionner des hyperparamètres propres à B ; "
            "seuls les hyperparamètres de A et de la fusion évaluables sur la "
            "validation sont recherchés.",
            "",
        ]
    )
    return "\n".join(lignes)


DOSSIER_MODELES_OPTIMISES_DEFAUT = "models/optimises"
ARTEFACT_MODELES_OPTIMISES_DEFAUT = "reports/modeles_optimises_t5.json"


def extraire_meilleurs_hyperparametres(rapport_optimisation):
    """Meilleurs hyperparamètres par configuration, depuis optimisation_t5.json."""
    meilleurs = {}
    for configuration, bloc in (
        rapport_optimisation.get("configurations") or {}
    ).items():
        params_meilleurs = (bloc.get("meilleur_essai") or {}).get("params")
        if params_meilleurs:
            meilleurs[configuration] = dict(params_meilleurs)
    return meilleurs


def chemins_checkpoints_optimises(
    configuration, graines, dossier=DOSSIER_MODELES_OPTIMISES_DEFAUT
):
    """Chemins (relatifs) des checkpoints optimisés d'une configuration.

    Le nom de fichier est exactement celui attendu par
    ``src/evaluation/predictions.py`` sous ``models/``
    (``<configuration>_seed<graine>.pt``) ; seul le dossier diffère par
    défaut, pour ne pas écraser les checkpoints T4 avant décision.
    """
    return {
        str(graine): f"{dossier}/{configuration}_seed{graine}.pt"
        for graine in graines
    }


def plan_application(params, rapport_optimisation, configurations=None):
    """Plan d'application des meilleurs hyperparamètres (fonction pure).

    Lit ``optimisation.application`` (``dossier_modeles``, ``graines``) et
    ``sorties.modeles_optimises_json`` avec valeurs par défaut. Pour chaque
    configuration : hyperparamètres gagnants, checkpoints à écrire,
    chemins attendus par predictions.py et configuration modèle effective
    à écrire (l'architecture peut différer de configs/model.yaml).
    """
    params_optimisation = (params or {}).get("optimisation") or {}
    application = params_optimisation.get("application") or {}
    sorties = (params or {}).get("sorties") or {}
    dossier = application.get(
        "dossier_modeles", DOSSIER_MODELES_OPTIMISES_DEFAUT
    )
    graines = [
        int(g)
        for g in application.get(
            "graines",
            params_optimisation.get("graines_confirmation", [42, 43, 44]),
        )
    ]
    meilleurs = extraire_meilleurs_hyperparametres(rapport_optimisation)
    if configurations:
        inconnues = set(configurations) - set(meilleurs)
        if inconnues:
            raise ValueError(
                "Configuration(s) absente(s) du rapport d'optimisation : "
                f"{sorted(inconnues)} (connues : {sorted(meilleurs)})."
            )
        meilleurs = {
            nom: meilleurs[nom] for nom in configurations if nom in meilleurs
        }
    return {
        "dossier_modeles": dossier,
        "graines": graines,
        "artefact": sorties.get(
            "modeles_optimises_json", ARTEFACT_MODELES_OPTIMISES_DEFAUT
        ),
        "configurations": {
            configuration: {
                "hyperparametres": hyperparams,
                "checkpoints": chemins_checkpoints_optimises(
                    configuration, graines, dossier
                ),
                "checkpoints_attendus_predictions": (
                    chemins_checkpoints_optimises(
                        configuration, graines, "models"
                    )
                ),
                "config_modele_effective": (
                    f"{dossier}/{configuration}_model.yaml"
                ),
            }
            for configuration, hyperparams in meilleurs.items()
        },
    }


def appliquer_meilleurs_hyperparametres(
    params, chemin_config, configurations=None
):
    """Ré-entraîne les configurations gagnantes sur les graines de confirmation.

    Validation uniquement (early stopping et métriques de confirmation) :
    le split test n'est jamais chargé, donc aucun score de test n'est
    produit ici. Écrit les checkpoints optimisés, la configuration modèle
    effective de chaque configuration et l'artefact JSON décrivant
    l'étape suivante (re-gel des prédictions). Renvoie le chemin de
    l'artefact.
    """
    _exiger_dependances()
    racine = Path(chemin_config).resolve().parents[1]
    model_config_path = racine / "configs" / "model.yaml"
    config_base = _charger_yaml(model_config_path)
    params_optimisation = params["optimisation"]
    sorties = params["sorties"]
    chemin_rapport = Path(sorties["optimisation_json"])
    if not chemin_rapport.is_absolute():
        chemin_rapport = racine / chemin_rapport
    if not chemin_rapport.exists():
        raise FileNotFoundError(
            f"Rapport d'optimisation absent : {chemin_rapport}. Lancer "
            "d'abord la recherche (sans --appliquer-meilleurs)."
        )
    rapport = json.loads(chemin_rapport.read_text(encoding="utf-8"))
    plan = plan_application(params, rapport, configurations)
    if not plan["configurations"]:
        raise ValueError(
            "Aucun meilleur essai dans le rapport d'optimisation : rien à "
            "appliquer."
        )

    # Seuls train et validation sont chargés, comme pendant la recherche.
    dataset_train = MultimodalDataset(
        split="train", params_path=chemin_config, model_config_path=model_config_path
    )
    dataset_validation = MultimodalDataset(
        split="validation",
        params_path=chemin_config,
        model_config_path=model_config_path,
    )
    donnees = preparer_donnees(
        dataset_train,
        dataset_validation,
        config_base,
        int(params_optimisation["graine_recherche"]),
    )

    resultats = {}
    for configuration, bloc_plan in plan["configurations"].items():
        hyperparams = bloc_plan["hyperparametres"]
        config_effective = construire_config_essai(config_base, hyperparams)
        chemin_config_effective = racine / bloc_plan["config_modele_effective"]
        chemin_config_effective.parent.mkdir(parents=True, exist_ok=True)
        chemin_config_effective.write_text(
            yaml.safe_dump(config_effective, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        par_graine = []
        for graine in plan["graines"]:
            resultat = executer_essai(
                configuration,
                hyperparams,
                config_base,
                donnees,
                params_optimisation,
                graine=graine,
                retourner_modele=True,
            )
            modele = resultat.pop("modele")
            chemin_checkpoint = (
                racine / bloc_plan["checkpoints"][str(graine)]
            )
            chemin_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(modele.state_dict(), chemin_checkpoint)
            par_graine.append(
                {
                    "graine": graine,
                    **resultat,
                    "checkpoint": bloc_plan["checkpoints"][str(graine)],
                    "checkpoint_attendu_predictions": bloc_plan[
                        "checkpoints_attendus_predictions"
                    ][str(graine)],
                }
            )
        resume = {}
        for cle in ("rmse_validation", "mae_validation"):
            valeurs = [ligne[cle] for ligne in par_graine]
            resume[cle] = {
                "moyenne": float(np.mean(valeurs)),
                "ecart_type": float(np.std(valeurs, ddof=0)),
            }
        resultats[configuration] = {
            "nom_affichage": NOMS_AFFICHAGE.get(configuration, configuration),
            "hyperparametres_appliques": hyperparams,
            "config_modele_effective": bloc_plan["config_modele_effective"],
            "graines": plan["graines"],
            "par_graine": par_graine,
            "resume_validation": resume,
        }

    artefact = {
        "meta": {
            "protocole": (
                "Application des meilleurs hyperparamètres de "
                "reports/optimisation_t5.json : ré-entraînement sur le "
                "train, early stopping et confirmation sur la validation "
                "uniquement ; le split test n'est jamais chargé et aucun "
                "score de test n'est produit ici."
            ),
            "source_hyperparametres": sorties["optimisation_json"],
            "graines": plan["graines"],
            "dossier_modeles": plan["dossier_modeles"],
            "etape_suivante_re_gel_predictions": (
                "1) Sauvegarder les checkpoints T4 actuels de models/ "
                "(p. ex. models/t4_sauvegarde/). 2) Copier chaque "
                "checkpoint optimisé vers son "
                "checkpoint_attendu_predictions "
                "(models/<configuration>_seed<graine>.pt), nom attendu par "
                "src/evaluation/predictions.py. 3) ATTENTION architecture : "
                "si config_modele_effective diffère de configs/model.yaml "
                "(p. ex. cache_a), predictions.py et selection_modele.py "
                "doivent charger la configuration effective de chaque "
                "configuration, sinon le checkpoint ne se chargera pas. "
                "4) Relancer predictions.py (re-gel), puis "
                "evaluation_rigoureuse.py, ablations.py, robustesse.py, "
                "xai.py et selection_modele.py, puis le contrôle de "
                "cohérence (src.evaluation.coherence). Le test ne sert "
                "qu'à l'évaluation finale, jamais à choisir les "
                "hyperparamètres."
            ),
        },
        "configurations": resultats,
    }
    chemin_artefact = Path(plan["artefact"])
    if not chemin_artefact.is_absolute():
        chemin_artefact = racine / chemin_artefact
    chemin_artefact.parent.mkdir(parents=True, exist_ok=True)
    chemin_artefact.write_text(
        json.dumps(artefact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return chemin_artefact


def run(chemin_config):
    _exiger_dependances()
    params = _charger_yaml(chemin_config)
    model_config_path = Path(chemin_config).resolve().parent / "model.yaml"
    config_base = _charger_yaml(model_config_path)
    params_optimisation = params["optimisation"]
    sorties = params["sorties"]

    # Seuls train et validation sont chargés dans cette étape.
    dataset_train = MultimodalDataset(
        split="train", params_path=chemin_config, model_config_path=model_config_path
    )
    dataset_validation = MultimodalDataset(
        split="validation",
        params_path=chemin_config,
        model_config_path=model_config_path,
    )
    donnees = preparer_donnees(
        dataset_train,
        dataset_validation,
        config_base,
        int(params_optimisation["graine_recherche"]),
    )
    dossier_plots = Path(sorties["dossier_plots_optimisation"])
    dossier_plots.mkdir(parents=True, exist_ok=True)

    resultats_configurations = {}
    for configuration in params_optimisation["configurations"]:
        resultats_configurations[configuration] = optimiser_configuration(
            configuration,
            config_base,
            donnees,
            params_optimisation,
            params,
            dossier_plots,
        )

    resultat = {
        "meta": {
            "protocole": (
                "Optimisation Optuna TPE sur validation uniquement ; "
                "entraînement sur train uniquement ; test jamais chargé."
            ),
            "version_optuna": optuna.__version__,
            "budget": {
                "configurations": list(
                    params_optimisation["configurations"]
                ),
                "n_trials_par_configuration": int(
                    params_optimisation["n_trials_par_configuration"]
                ),
                "total_essais": int(
                    params_optimisation["n_trials_par_configuration"]
                    * len(params_optimisation["configurations"])
                ),
                "epoques_max": int(params_optimisation["epoques_max"]),
                "patience": int(params_optimisation["patience"]),
                "graine_recherche": int(
                    params_optimisation["graine_recherche"]
                ),
                "graines_confirmation": [
                    int(g)
                    for g in params_optimisation["graines_confirmation"]
                ],
                "n_startup_trials": int(
                    params_optimisation.get("n_startup_trials", 2)
                ),
                "pruner_n_startup_trials": int(
                    params_optimisation.get("pruner_n_startup_trials", 2)
                ),
                "pruner_n_warmup_steps": int(
                    params_optimisation.get("pruner_n_warmup_steps", 5)
                ),
            },
            "donnees": {
                "n_train": donnees["n_train"],
                "n_validation": donnees["n_validation"],
                "n_images_train": donnees["n_images_train"],
                "n_images_validation": donnees["n_images_validation"],
            },
            "configurations_exclues": {
                "unimodal_b": (
                    f"{donnees['n_images_validation']} jour(s) image en "
                    "validation ; protocole leave-one-out sur les jours image "
                    "du train uniquement."
                )
            },
            "plots": [
                plot
                for resultat_config in resultats_configurations.values()
                for plot in resultat_config["plots"]
            ],
        },
        "configurations": resultats_configurations,
    }
    sortie_json = Path(sorties["optimisation_json"])
    sortie_json.parent.mkdir(parents=True, exist_ok=True)
    sortie_json.write_text(
        json.dumps(resultat, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    sortie_md = Path(sorties["optimisation_md"])
    sortie_md.write_text(
        rediger_markdown(resultat, params_optimisation, params),
        encoding="utf-8",
    )
    # Journalise le résumé global dans MLflow.
    suivi.configurer(params)
    with mlflow.start_run(run_name="t5-optimisation-resume") as run_resume:
        mlflow.set_tags(
            {
                **suivi.tags_tracabilite(
                    params["mlflow"].get("auteur", "inconnu")
                ),
                "modele": "optimisation-t5",
                "type_modele": "synthese_optimisation",
            }
        )
        mlflow.log_params(
            {
                "n_trials_par_configuration": resultat["meta"]["budget"][
                    "n_trials_par_configuration"
                ],
                "total_essais": resultat["meta"]["budget"]["total_essais"],
                "epoques_max": resultat["meta"]["budget"]["epoques_max"],
            }
        )
        for configuration, resultat_config in resultats_configurations.items():
            mlflow.log_metric(
                f"meilleur_rmse_validation_{configuration}",
                float(resultat_config["meilleur_essai"]["rmse_validation"]),
            )
        mlflow.log_artifact(str(sortie_json))
        mlflow.log_artifact(str(sortie_md))
        for plot in resultat["meta"]["plots"]:
            mlflow.log_artifact(plot)
        resultat["meta"]["mlflow_run_resume_id"] = run_resume.info.run_id
    sortie_json.write_text(
        json.dumps(resultat, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "json": sortie_json,
        "markdown": sortie_md,
        "plots": resultat["meta"]["plots"],
    }


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(
        description="Optimisation Tâche 5 (Partie B)."
    )
    parseur.add_argument("config", help="chemin de configs/params.yaml")
    parseur.add_argument(
        "--appliquer-meilleurs",
        action="store_true",
        help=(
            "au lieu de relancer la recherche, ré-entraîner les "
            "configurations gagnantes de reports/optimisation_t5.json "
            "sur les graines de confirmation (validation uniquement) et "
            "écrire checkpoints + artefact"
        ),
    )
    parseur.add_argument(
        "--configuration",
        action="append",
        dest="configurations",
        help="configuration à appliquer (répétable ; défaut : toutes)",
    )
    arguments = parseur.parse_args()
    if arguments.configurations and not arguments.appliquer_meilleurs:
        parseur.error("--configuration suppose --appliquer-meilleurs")
    try:
        if arguments.appliquer_meilleurs:
            params = _charger_yaml(arguments.config)
            chemin_artefact = appliquer_meilleurs_hyperparametres(
                params,
                arguments.config,
                configurations=arguments.configurations,
            )
            print("Ecrit :", chemin_artefact)
            print(
                "Étape suivante : voir meta.etape_suivante_re_gel_predictions "
                "dans l'artefact (copie vers models/, configuration "
                "effective, re-gel des prédictions)."
            )
        else:
            resultats = run(arguments.config)
            print("Ecrit :", resultats["json"])
            print("Ecrit :", resultats["markdown"])
            for plot in resultats["plots"]:
                print("Ecrit :", plot)
    except RuntimeError as exc:
        sys.exit(str(exc))
