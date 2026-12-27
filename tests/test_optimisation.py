"""Tests de l'optimisation T5 (Partie B), sur petits tenseurs synthétiques."""

import copy
from pathlib import Path

import pytest
import yaml

try:
    import optuna
    import torch
except ImportError:  # environnement sans torch/optuna : tests purs seuls
    optuna = torch = None

from src.optimisation.optimisation import (
    calculer_importance,
    calculer_sensibilite,
    chemins_checkpoints_optimises,
    construire_config_essai,
    construire_historique,
    executer_essai,
    extraire_meilleurs_hyperparametres,
    optimiser_configuration,
    plan_application,
    rediger_markdown,
    suggerer_hyperparametres,
)

besoin_torch = pytest.mark.skipif(
    torch is None or optuna is None,
    reason="torch/optuna absents de cet environnement",
)

RACINE = Path(__file__).resolve().parents[1]


def _config_base():
    return copy.deepcopy(
        yaml.safe_load((RACINE / "configs" / "model.yaml").read_text(encoding="utf-8"))
    )


def _params_optimisation(tmp_path):
    return {
        "configurations": ["unimodal_a"],
        "n_trials_par_configuration": 2,
        "graine_recherche": 42,
        "graines_confirmation": [42],
        "epoques_max": 2,
        "patience": 2,
        "n_startup_trials": 2,
        "pruner_n_startup_trials": 2,
        "pruner_n_warmup_steps": 1,
        "espace_commun": {
            "learning_rate": {"type": "log_uniform", "min": 0.0001, "max": 0.005},
            "learning_rate_encodeur": {
                "type": "log_uniform",
                "min": 0.00001,
                "max": 0.002,
            },
            "taille_lot": {"type": "categorical", "choices": [32, 64]},
            "weight_decay": {"type": "log_uniform", "min": 0.000001, "max": 0.01},
            "dropout_a": {"type": "uniform", "min": 0.0, "max": 0.4},
            "cache_a": {"type": "categorical", "choices": [16, 32]},
            "epoques_gel_encodeurs": {"type": "categorical", "choices": [0, 2]},
        },
        "espace_par_configuration": {
            "unimodal_a": {},
            "fusion_simple": {
                "modality_dropout": {"type": "uniform", "min": 0.0, "max": 0.4},
                "poids_perte_auxiliaire": {
                    "type": "categorical",
                    "choices": [0.0, 0.3],
                },
            },
        },
    }


def _params_mlflow(tmp_path):
    return {
        "mlflow": {
            "suivi_uri": str(tmp_path / "mlruns"),
            "nom_experience": "test_optimisation",
            "auteur": "test",
        },
        "sorties": {"dossier_plots_optimisation": str(tmp_path / "plots")},
    }


def _donnees_synthetiques(n_train=24, n_val=10):
    torch.manual_seed(0)
    generateur = torch.Generator().manual_seed(1)
    x_a_train = torch.randn(n_train, 3, generator=generateur)
    s_train = torch.randn(n_train, 1, generator=generateur)
    a_train = torch.zeros(n_train, 1)
    a_train[:4, 0] = 1.0
    s_train = s_train * (a_train > 0.5).to(s_train.dtype)
    y_train = x_a_train[:, :1] + 0.1 * torch.randn(n_train, 1, generator=generateur)
    x_a_val = torch.randn(n_val, 3, generator=generateur)
    s_val = torch.zeros(n_val, 1)
    a_val = torch.zeros(n_val, 1)
    y_val = x_a_val[:, :1] + 0.1 * torch.randn(n_val, 1, generator=generateur)
    return {
        "x_a_train": x_a_train,
        "s_train": s_train,
        "a_train": a_train,
        "y_train": y_train,
        "x_a_val": x_a_val,
        "s_val": s_val,
        "a_val": a_val,
        "y_val": y_val,
        "x_a_img_clair": x_a_train[:4],
        "x_s_img": s_train[:4],
        "y_img": y_train[:4],
        "masque_img_train": a_train.ravel() > 0.5,
        "n_train": n_train,
        "n_validation": n_val,
        "n_images_train": 4,
        "n_images_validation": 0,
    }


def test_construire_config_essai_applique_les_hyperparametres():
    config_base = _config_base()
    config = construire_config_essai(
        config_base,
        {
            "cache_a": 64,
            "dropout_a": 0.25,
            "modality_dropout": 0.1,
            "poids_perte_auxiliaire": 0.3,
        },
    )
    assert config["modalites"]["A"]["cache"] == 64
    assert config["modalites"]["A"]["dropout"] == pytest.approx(0.25)
    assert config["tetes"]["A"]["entree"] == 64
    assert config["modalites"]["A"]["entrees"] == config_base["modalites"]["A"]["entrees"]
    cache_b = config_base["modalites"]["B"]["cache"]
    assert config["fusion"]["concatenation"]["entree"] == 64 + cache_b + 1
    assert config["entrainement"]["modality_dropout"] == pytest.approx(0.1)
    assert config["entrainement"]["poids_perte_auxiliaire"] == pytest.approx(0.3)
    # La configuration de base n'est jamais modifiée.
    assert config_base["modalites"]["A"]["cache"] != 64


@besoin_torch
def test_suggerer_hyperparametres_respecte_les_domaines():
    params_optimisation = _params_optimisation(Path("."))
    etude = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=2)
    )

    def objectif(trial):
        hyperparams = suggerer_hyperparametres(
            trial, params_optimisation, "fusion_simple"
        )
        assert 0.0001 <= hyperparams["learning_rate"] <= 0.005
        assert hyperparams["taille_lot"] in (32, 64)
        assert hyperparams["cache_a"] in (16, 32)
        assert 0.0 <= hyperparams["dropout_a"] <= 0.4
        assert 0.0 <= hyperparams["modality_dropout"] <= 0.4
        assert hyperparams["poids_perte_auxiliaire"] in (0.0, 0.3)
        return float(hyperparams["learning_rate"])

    etude.optimize(objectif, n_trials=2)
    assert len(etude.trials) == 2


@besoin_torch
@pytest.mark.parametrize(
    "configuration",
    ["unimodal_a", "fusion_simple", "fusion_retenue"],
)
def test_executer_essai_retourne_metriques_finies(configuration, tmp_path):
    config_base = _config_base()
    config_base["entrainement_b"]["epoques"] = 1
    params_optimisation = _params_optimisation(tmp_path)
    donnees = _donnees_synthetiques()
    hyperparams = {
        "learning_rate": 0.001,
        "learning_rate_encodeur": 0.0005,
        "taille_lot": 32,
        "weight_decay": 0.0001,
        "dropout_a": 0.1,
        "cache_a": 16,
        "epoques_gel_encodeurs": 0,
        "modality_dropout": 0.1,
        "poids_perte_auxiliaire": 0.3,
    }
    resultat = executer_essai(
        configuration,
        hyperparams,
        config_base,
        donnees,
        params_optimisation,
        graine=42,
    )
    assert resultat["rmse_validation"] > 0
    assert resultat["mae_validation"] > 0
    assert resultat["epoques"] <= 2
    assert resultat["duree_s"] >= 0
    if configuration == "fusion_retenue":
        assert resultat["beta_calibre"] is not None
        assert 0.0 <= resultat["beta_calibre"] <= 1.0
    else:
        assert resultat["beta_calibre"] is None


@besoin_torch
def test_importance_sensibilite_et_markdown_sur_etude_synthetique(tmp_path):
    params_optimisation = _params_optimisation(tmp_path)
    etude = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=2)
    )

    def objectif(trial):
        hyperparams = suggerer_hyperparametres(trial, params_optimisation, "unimodal_a")
        valeur = 0.1 + float(hyperparams["dropout_a"]) + 0.001 * hyperparams["cache_a"]
        return float(valeur)

    etude.optimize(objectif, n_trials=4)
    importance = calculer_importance(etude, 42)
    assert importance
    assert all(valeur >= 0 for valeur in importance.values())
    historique = construire_historique(etude)
    assert [ligne["numero"] for ligne in historique] == [0, 1, 2, 3]
    assert all(ligne["etat"] == "COMPLETE" for ligne in historique)
    sensibilite = calculer_sensibilite(
        historique, params_optimisation, "unimodal_a"
    )
    assert set(sensibilite) == set(params_optimisation["espace_commun"])
    meilleur = etude.best_trial
    confirmation = {
        "graines": [42],
        "par_graine": [
            {
                "graine": 42,
                "rmse_validation": 0.05,
                "mae_validation": 0.04,
                "meilleur_epoch": 2,
                "epoques": 2,
                "duree_s": 0.1,
                "beta_calibre": None,
            }
        ],
        "resume": {
            "rmse_validation": {"moyenne": 0.05, "ecart_type": 0.0},
            "mae_validation": {"moyenne": 0.04, "ecart_type": 0.0},
        },
    }
    resultat = {
        "meta": {
            "version_optuna": optuna.__version__,
            "budget": {
                "configurations": ["unimodal_a"],
                "n_trials_par_configuration": 4,
                "total_essais": 4,
                "epoques_max": 2,
                "patience": 2,
                "graine_recherche": 42,
                "graines_confirmation": [42],
                "n_startup_trials": 2,
                "pruner_n_startup_trials": 2,
                "pruner_n_warmup_steps": 1,
            },
            "donnees": {
                "n_train": 24,
                "n_validation": 10,
                "n_images_train": 4,
                "n_images_validation": 0,
            },
        },
        "configurations": {
            "unimodal_a": {
                "nom_affichage": "Unimodal A",
                "nb_essais": 4,
                "nb_essais_completes": 4,
                "nb_essais_elagues": 0,
                "meilleur_essai": {
                    "numero": meilleur.number,
                    "rmse_validation": float(meilleur.value),
                    "params": dict(meilleur.params),
                    "mlflow_run_id": None,
                },
                "importance_hyperparametres": importance,
                "sensibilite_hyperparametres": sensibilite,
                "historique_optimisation": historique,
                "confirmation_validation": confirmation,
                "mlflow_run_id": "parent-test",
            }
        },
    }
    markdown = rediger_markdown(resultat, params_optimisation, _params_mlflow(tmp_path))
    assert "Tâche 5 (Partie B)" in markdown
    assert "Unimodal A" in markdown
    assert "validation uniquement" in markdown
    assert "n'est jamais chargé" in markdown


@besoin_torch
def test_optimiser_configuration_budget_et_mlflow(tmp_path):
    config_base = _config_base()
    config_base["entrainement_b"]["epoques"] = 1
    params_optimisation = _params_optimisation(tmp_path)
    params_optimisation["graines_confirmation"] = [42, 43]
    params = {
        **_params_mlflow(tmp_path),
        "optimisation": params_optimisation,
    }
    donnees = _donnees_synthetiques()
    resultat = optimiser_configuration(
        "unimodal_a",
        config_base,
        donnees,
        params_optimisation,
        params,
        tmp_path / "plots",
    )
    assert resultat["nb_essais"] == 2
    assert resultat["nb_essais_completes"] + resultat["nb_essais_elagues"] == 2
    assert resultat["meilleur_essai"]["rmse_validation"] > 0
    assert resultat["mlflow_run_id"]
    assert all(
        ligne["mlflow_run_id"]
        for ligne in resultat["historique_optimisation"]
    )
    assert (tmp_path / "plots" / "unimodal_a_historique_optimisation.png").exists()
    assert len(resultat["confirmation_validation"]["par_graine"]) == 2


def _rapport_optimisation_synthetique():
    return {
        "configurations": {
            "unimodal_a": {
                "meilleur_essai": {
                    "numero": 0,
                    "rmse_validation": 0.052,
                    "params": {"cache_a": 16, "dropout_a": 0.02},
                }
            },
            "fusion_simple": {
                "meilleur_essai": {
                    "numero": 2,
                    "rmse_validation": 0.051,
                    "params": {
                        "cache_a": 16,
                        "modality_dropout": 0.08,
                        "poids_perte_auxiliaire": 0.3,
                    },
                }
            },
            "sans_meilleur": {"meilleur_essai": {"params": {}}},
        }
    }


def test_extraire_meilleurs_hyperparametres():
    meilleurs = extraire_meilleurs_hyperparametres(
        _rapport_optimisation_synthetique()
    )
    assert set(meilleurs) == {"unimodal_a", "fusion_simple"}
    assert meilleurs["fusion_simple"]["modality_dropout"] == 0.08


def test_plan_application_checkpoints_compatibles_predictions():
    params = {
        "optimisation": {"graines_confirmation": [42, 43, 44]},
        "sorties": {},
    }
    plan = plan_application(params, _rapport_optimisation_synthetique())
    assert plan["graines"] == [42, 43, 44]
    assert plan["artefact"] == "reports/modeles_optimises_t5.json"
    bloc = plan["configurations"]["fusion_simple"]
    # Même nom de fichier que celui attendu par predictions.py sous models/.
    assert bloc["checkpoints"]["42"] == "models/optimises/fusion_simple_seed42.pt"
    assert (
        bloc["checkpoints_attendus_predictions"]["42"]
        == "models/fusion_simple_seed42.pt"
    )
    assert bloc["config_modele_effective"] == (
        "models/optimises/fusion_simple_model.yaml"
    )
    assert chemins_checkpoints_optimises("unimodal_a", [42]) == {
        "42": "models/optimises/unimodal_a_seed42.pt"
    }
    with pytest.raises(ValueError):
        plan_application(
            params,
            _rapport_optimisation_synthetique(),
            configurations=["inconnue"],
        )
