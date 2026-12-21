"""Tests de l'évaluation rigoureuse T5 (Partie A), sur données synthétiques."""

from datetime import date, timedelta

import numpy as np
import pytest

from src.evaluation.evaluation_rigoureuse import (
    _rediger_analyse_erreurs_md,
    _rediger_evaluation_md,
    calculer_metriques,
    comparer_wilcoxon_apparie,
    construire_evaluation,
    intervalle_bootstrap,
)


def test_calculer_metriques_exactes():
    y = np.array([1.0, 2.0, 3.0])
    pred = np.array([1.5, 2.0, 2.0])
    metriques = calculer_metriques(y, pred)
    assert metriques["rmse"] == pytest.approx(np.sqrt((0.25 + 0 + 1.0) / 3))
    assert metriques["mae"] == pytest.approx((0.5 + 0 + 1.0) / 3)
    assert metriques["biais"] == pytest.approx((0.5 + 0 - 1.0) / 3)
    assert metriques["r2"] == pytest.approx(1 - 1.25 / 2.0)


def test_intervalle_bootstrap_reproductible_et_borne():
    rng = np.random.default_rng(1)
    y = rng.normal(3.0, 0.2, size=80)
    pred = y + rng.normal(0.0, 0.05, size=80)
    premier = intervalle_bootstrap(y, pred, 200, 42, 0.95)
    second = intervalle_bootstrap(y, pred, 200, 42, 0.95)
    assert premier == second
    for metrique in ("rmse", "mae"):
        bloc = premier[metrique]
        assert 0 <= bloc["ic_bas"] <= bloc["ic_haut"]
        valeur = calculer_metriques(y, pred)[metrique]
        assert bloc["ic_bas"] <= valeur <= bloc["ic_haut"]


def test_wilcoxon_erreurs_appariees_detecte_amelioration():
    rng = np.random.default_rng(2)
    y = rng.normal(3.0, 0.2, size=100)
    bruit = rng.normal(0.0, 0.1, size=100)
    reference = y + bruit
    comparee = reference + 0.5
    resultat = comparer_wilcoxon_apparie(y, reference, comparee, 0.05)
    assert resultat["n_paires"] == 100
    assert resultat["n_differences_non_nulles"] > 0
    assert resultat["significatif"] is True
    assert resultat["sens"] == "reference_moins_d_erreurs"
    assert resultat["difference_moyenne_erreurs_absolues_m"] < 0
    assert resultat["gain_mae_m"] > 0


def test_wilcoxon_predictions_identiques_sans_difference():
    y = np.array([1.0, 2.0, 3.0])
    resultat = comparer_wilcoxon_apparie(y, y + 0.1, y + 0.1, 0.05)
    assert resultat["n_differences_non_nulles"] == 0
    assert resultat["p_value"] == 1.0
    assert resultat["significatif"] is False
    assert resultat["sens"] == "erreurs_moyennes_identiques"


def _payload_synthetique():
    n = 60
    rng = np.random.default_rng(3)
    debut = date(2023, 1, 1)
    dates = [(debut + timedelta(days=i)).isoformat() for i in range(n)]
    y = rng.normal(4.0, 0.25, size=n)
    regimes = ["bas" if v < 3.9 else "haut" for v in y]
    base = y + rng.normal(0.0, 0.04, size=n)
    return {
        "meta": {
            "split": "test",
            "protocole": "synthétique",
            "date_debut": dates[0],
            "date_fin": dates[-1],
            "regimes": {
                "noms": ["bas", "haut"],
                "effectifs_test": {
                    "bas": regimes.count("bas"),
                    "haut": regimes.count("haut"),
                },
            },
            "images": {"a_present_test": 0},
            "modeles_non_inclus": {
                "unimodal_b": "0 jour(s) avec image dans le test"
            },
            "n": n,
        },
        "observations": {
            "dates": dates,
            "y_vrai": y.tolist(),
            "a": [0] * n,
            "s": [0.0] * n,
            "regime": regimes,
            "annee": [int(d[:4]) for d in dates],
        },
        "predictions": {
            "fusion_retenue": {
                "protocole": "synthétique",
                "graines": {
                    "42": base.tolist(),
                    "43": (base + 0.01).tolist(),
                },
            },
            "unimodal_a": {
                "protocole": "synthétique",
                "graines": {
                    "42": (base + 0.2).tolist(),
                    "43": (base + 0.22).tolist(),
                },
            },
        },
    }


def _params_synthetiques():
    return {
        "sorties": {},
        "evaluation": {
            "bootstrap_repetitions": 100,
            "bootstrap_graine": 7,
            "niveau_confiance": 0.95,
            "seuil_significativite": 0.05,
            "comparaisons_wilcoxon": [
                {
                    "nom": "Fusion retenue vs Unimodal A",
                    "modele_reference": "fusion_retenue",
                    "modele_compare": "unimodal_a",
                }
            ],
            "modele_analyse_erreurs": "fusion_retenue",
            "nb_pires_erreurs": 5,
        },
    }


def test_construire_evaluation_structure_et_coherence():
    payload = _payload_synthetique()
    params = _params_synthetiques()
    evaluation = construire_evaluation(payload, params)

    assert evaluation["meta"]["n"] == payload["meta"]["n"]
    assert set(evaluation["modeles"]) == {"fusion_retenue", "unimodal_a"}
    modele = evaluation["modeles"]["fusion_retenue"]
    assert len(modele["scores_par_graine"]) == 2
    assert modele["prediction_agregee"]["bootstrap"]["repetitions"] == 100
    assert set(modele["par_regime"]) == {"bas", "haut"}
    assert sum(
        bloc["n"] for bloc in modele["par_regime"].values()
    ) == payload["meta"]["n"]

    comparaison = evaluation["comparaisons_wilcoxon"][0]
    assert comparaison["modele_reference"] == "fusion_retenue"
    assert comparaison["n_paires"] == payload["meta"]["n"]
    assert comparaison["significatif"] is True
    assert comparaison["sens"] == "reference_moins_d_erreurs"

    analyse = evaluation["analyse_erreurs"]
    assert analyse["nb_pires_erreurs"] == 5
    assert len(analyse["pires_erreurs"]) == 5
    erreurs_abs = [ligne["erreur_absolue_m"] for ligne in analyse["pires_erreurs"]]
    assert erreurs_abs == sorted(erreurs_abs, reverse=True)
    assert analyse["limites_modalite_b"]["jours_image_test"] == 0

    markdown = _rediger_evaluation_md(evaluation)
    assert "Wilcoxon" in markdown
    assert "IC 95 % bootstrap" in markdown
    analyse_md = _rediger_analyse_erreurs_md(evaluation)
    assert "Pires erreurs" in analyse_md
    assert "Limites de la modalité B" in analyse_md


def test_construire_evaluation_modele_comparaison_absent():
    payload = _payload_synthetique()
    params = _params_synthetiques()
    params["evaluation"]["comparaisons_wilcoxon"][0][
        "modele_compare"
    ] = "modele_inexistant"
    with pytest.raises(ValueError):
        construire_evaluation(payload, params)
