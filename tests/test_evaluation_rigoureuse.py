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
    correction_holm,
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


def test_bootstrap_blocs_mobiles_et_iid():
    # Erreurs fortement autocorrélées : le bootstrap par blocs doit donner
    # un intervalle au moins aussi large que le tirage i.i.d.
    rng = np.random.default_rng(11)
    n = 364
    niveau = np.repeat(rng.normal(0.0, 0.08, size=n // 14), 14)
    y = np.full(n, 4.0)
    pred = y + niveau + rng.normal(0.0, 0.005, size=n)
    blocs = intervalle_bootstrap(
        y, pred, 500, 42, 0.95, methode="blocs_mobiles", longueur_bloc=14
    )
    iid = intervalle_bootstrap(y, pred, 500, 42, 0.95, methode="iid")
    assert blocs["methode_bootstrap"] == "blocs_mobiles"
    assert blocs["longueur_bloc"] == 14
    assert iid["methode_bootstrap"] == "iid"
    assert iid["longueur_bloc"] is None
    largeur_blocs = blocs["rmse"]["ic_haut"] - blocs["rmse"]["ic_bas"]
    largeur_iid = iid["rmse"]["ic_haut"] - iid["rmse"]["ic_bas"]
    assert largeur_blocs > largeur_iid
    # Reproductible à graine fixée, longueur configurable.
    assert blocs == intervalle_bootstrap(
        y, pred, 500, 42, 0.95, methode="blocs_mobiles", longueur_bloc=14
    )
    court = intervalle_bootstrap(
        y, pred, 100, 42, 0.95, methode="blocs_mobiles", longueur_bloc=7
    )
    assert court["longueur_bloc"] == 7
    with pytest.raises(ValueError):
        intervalle_bootstrap(y, pred, 10, 42, 0.95, methode="inconnue")
    with pytest.raises(ValueError):
        intervalle_bootstrap(
            y, pred, 10, 42, 0.95, methode="blocs_mobiles", longueur_bloc=0
        )
    with pytest.raises(ValueError):
        intervalle_bootstrap(
            y, pred, 10, 42, 0.95, methode="blocs_mobiles", longueur_bloc=n + 1
        )


def test_correction_holm_valeurs_connues():
    # Exemple manuel : p triées 0.01, 0.03, 0.04 (m=3)
    # -> 3*0.01=0.03 ; max(0.03, 2*0.03)=0.06 ; max(0.06, 1*0.04)=0.06.
    assert correction_holm([0.01, 0.04, 0.03]) == pytest.approx(
        [0.03, 0.06, 0.06]
    )
    assert correction_holm([0.5]) == [0.5]
    assert correction_holm([]) == []
    assert correction_holm([0.9, 0.9]) == [1.0, 1.0]
    with pytest.raises(ValueError):
        correction_holm([1.5])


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
    # Holm à côté du brut (une seule comparaison : ajustée = brute).
    assert comparaison["p_value_holm"] == pytest.approx(comparaison["p_value"])
    assert comparaison["significatif_holm"] is True
    # Wilcoxon par graine : 42 vs 42 et 43 vs 43.
    par_graine = comparaison["par_graine"]
    assert [(ligne["graine_reference"], ligne["graine_comparee"]) for ligne in par_graine] == [
        ("42", "42"),
        ("43", "43"),
    ]
    for ligne in par_graine:
        assert ligne["p_value_holm"] >= ligne["p_value"]
        assert ligne["significatif"] is True
    # Bootstrap par blocs mobiles par défaut (longueur 14).
    bootstrap = modele["prediction_agregee"]["bootstrap"]
    assert bootstrap["methode_bootstrap"] == "blocs_mobiles"
    assert bootstrap["longueur_bloc"] == 14
    assert evaluation["meta"]["bootstrap"]["methode"] == "blocs_mobiles"

    analyse = evaluation["analyse_erreurs"]
    assert analyse["nb_pires_erreurs"] == 5
    assert len(analyse["pires_erreurs"]) == 5
    erreurs_abs = [ligne["erreur_absolue_m"] for ligne in analyse["pires_erreurs"]]
    assert erreurs_abs == sorted(erreurs_abs, reverse=True)
    assert analyse["limites_modalite_b"]["jours_image_test"] == 0

    markdown = _rediger_evaluation_md(evaluation)
    assert "Wilcoxon" in markdown
    assert "IC 95 % bootstrap" in markdown
    assert "blocs mobiles" in markdown
    assert "p-value Holm" in markdown
    assert "Wilcoxon par graine" in markdown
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


def test_construire_evaluation_bootstrap_iid_configurable():
    payload = _payload_synthetique()
    # Modèle déterministe : chaque graine de la référence lui est appariée.
    payload["predictions"]["unimodal_a"]["graines"] = {
        "unique": payload["predictions"]["unimodal_a"]["graines"]["42"]
    }
    params = _params_synthetiques()
    params["evaluation"]["bootstrap_methode"] = "iid"
    evaluation = construire_evaluation(payload, params)
    bootstrap = evaluation["modeles"]["fusion_retenue"]["prediction_agregee"][
        "bootstrap"
    ]
    assert bootstrap["methode_bootstrap"] == "iid"
    assert bootstrap["longueur_bloc"] is None
    par_graine = evaluation["comparaisons_wilcoxon"][0]["par_graine"]
    assert [(ligne["graine_reference"], ligne["graine_comparee"]) for ligne in par_graine] == [
        ("42", "unique"),
        ("43", "unique"),
    ]
