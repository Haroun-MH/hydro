"""Tests de la sélection du modèle final (Partie F).

Les tests de score sont sans torch ; seul le benchmark en a besoin.
"""

import hashlib
from pathlib import Path

import pytest

try:
    import torch
except ImportError:  # environnement sans torch
    torch = None

from src.evaluation.selection_modele import (
    POIDS_DEFAUT,
    benchmark,
    calculer_scores,
    chemin_relatif,
    construire_manifeste_ensemble,
    empreinte_fichier,
    extraire_performances_validation,
    extraire_robustesse,
    rediger_model_card,
)


@pytest.mark.skipif(torch is None, reason="torch absent de cet environnement")
def test_benchmark_retourne_p50_p95():
    modele = torch.nn.Linear(3, 1)
    entree = torch.zeros(1, 3)
    p50, p95 = benchmark(modele, entree, repetitions=10)
    assert p50 >= 0
    assert p95 >= p50


def _rapports_t4():
    return {
        candidat: {"resume": {"validation": {"rmse": {"moyenne": valeur}}}}
        for candidat, valeur in {
            "unimodal_a": 0.062,
            "fusion_simple": 0.058,
            "fusion_retenue": 0.057,
        }.items()
    }


def test_performance_validation_depuis_rapports_t4():
    bilan = extraire_performances_validation(_rapports_t4())
    assert bilan["valeurs"]["fusion_retenue"] == 0.057
    assert bilan["avertissements"] == []
    assert "validation" in bilan["sources"]["unimodal_a"]


def test_performance_validation_repli_optimisation_avec_avertissement():
    rapports = _rapports_t4()
    del rapports["fusion_simple"]
    optimisation = {
        "configurations": {
            candidat: {
                "confirmation_validation": {
                    "resume": {"rmse_validation": {"moyenne": 0.05}}
                }
            }
            for candidat in rapports
        }
    }
    optimisation["configurations"]["fusion_simple"] = {
        "confirmation_validation": {
            "resume": {"rmse_validation": {"moyenne": 0.051}}
        }
    }
    bilan = extraire_performances_validation(rapports, optimisation)
    # Repli homogène pour tous les candidats, jamais le test.
    assert set(bilan["valeurs"].values()) == {0.05, 0.051}
    assert bilan["avertissements"]


def test_performance_validation_absente_sans_repli_test():
    bilan = extraire_performances_validation({})
    assert all(valeur is None for valeur in bilan["valeurs"].values())
    assert any("jamais" in message for message in bilan["avertissements"])


def test_robustesse_degradation_moyenne():
    rapport = {
        "bruit_modalite_a_resume": [
            {"modele": "unimodal_a", "intensite": 0.0, "rmse_moyenne": 0.06,
             "graine": 42},
            {"modele": "unimodal_a", "intensite": 0.0, "rmse_moyenne": 0.06,
             "graine": 43},
            {"modele": "unimodal_a", "intensite": 0.5, "rmse_moyenne": 0.09,
             "graine": 42},
            {"modele": "unimodal_a", "intensite": 1.0, "rmse_moyenne": 0.20,
             "graine": 42},
            {"modele": "fusion_simple", "intensite": 0.0, "rmse_moyenne": 0.06},
            {"modele": "fusion_simple", "intensite": 1.0, "rmse_moyenne": 0.19},
            {"modele": "fusion_retenue", "intensite": 0.0, "rmse_moyenne": 0.06},
            {"modele": "fusion_retenue", "intensite": 1.0, "rmse_moyenne": 0.24},
        ]
    }
    bilan = extraire_robustesse(rapport)
    # ((0,09-0,06) + (0,20-0,06)) / 2 = 0,085
    assert bilan["valeurs"]["unimodal_a"] == pytest.approx(0.085)
    assert bilan["valeurs"]["fusion_retenue"] == pytest.approx(0.18)
    assert bilan["avertissements"] == []
    absent = extraire_robustesse(None)
    assert all(valeur is None for valeur in absent["valeurs"].values())
    assert absent["avertissements"]


def test_calculer_scores_sans_test_et_renormalisation():
    valeurs = {
        "performance_validation": {
            "unimodal_a": 0.062,
            "fusion_simple": 0.058,
            "fusion_retenue": 0.057,
        },
        "robustesse": {
            "unimodal_a": 0.039,
            "fusion_simple": 0.041,
            "fusion_retenue": 0.044,
        },
        "complexite_parametres": {
            "unimodal_a": 1217,
            "fusion_simple": 1284,
            "fusion_retenue": 1242,
        },
        "latence_p95": {
            "unimodal_a": 0.03,
            "fusion_simple": 0.10,
            "fusion_retenue": 0.06,
        },
    }
    bilan = calculer_scores(valeurs, POIDS_DEFAUT)
    assert bilan["criteres_ecartes"] == []
    assert sum(bilan["poids_effectifs"].values()) == pytest.approx(1.0)
    assert all(0.0 <= score <= 1.0 for score in bilan["scores"].values())
    # Critère incomplet écarté, poids renormalisés.
    valeurs["robustesse"]["fusion_simple"] = None
    bilan = calculer_scores(valeurs, POIDS_DEFAUT)
    assert bilan["criteres_ecartes"] == ["robustesse"]
    assert "robustesse" not in bilan["poids_effectifs"]
    assert sum(bilan["poids_effectifs"].values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        calculer_scores(
            {"performance_validation": {"a": None}},
            {"performance_validation": 1.0},
        )


def test_manifeste_ensemble_et_chemins_relatifs(tmp_path):
    manifeste = construire_manifeste_ensemble("fusion_retenue", [42, 43, 44])
    assert manifeste["type"] == "ensemble_graines"
    assert [e["chemin"] for e in manifeste["checkpoints"]] == [
        "models/modele_final_t5_seed42.pt",
        "models/modele_final_t5_seed43.pt",
        "models/modele_final_t5_seed44.pt",
    ]
    assert manifeste["checkpoints"][0]["checkpoint_source"] == (
        "models/fusion_retenue_seed42.pt"
    )
    racine = tmp_path / "hydro"
    chemin = racine / "models" / "modele_final_t5_manifest.json"
    assert chemin_relatif(chemin, racine) == "models/modele_final_t5_manifest.json"
    fichier = tmp_path / "dvc.lock"
    fichier.write_bytes(b"contenu")
    assert empreinte_fichier(fichier) == hashlib.sha256(b"contenu").hexdigest()
    assert empreinte_fichier(tmp_path / "absent.lock") is None
    assert Path(chemin_relatif(chemin, racine)).is_absolute() is False


def test_model_card_sous_groupes_et_version_donnees():
    contexte = {
        "candidats": ["unimodal_a", "fusion_retenue"],
        "modele_final": "fusion_retenue",
        "scores": {"unimodal_a": 0.5, "fusion_retenue": 0.8},
        "poids_effectifs": {"performance_validation": 0.4, "robustesse": 0.25},
        "performance_validation": {"unimodal_a": 0.062, "fusion_retenue": 0.057},
        "sources_validation": {"fusion_retenue": "rapport T4"},
        "performance_test": {"unimodal_a": 0.058, "fusion_retenue": 0.056},
        "robustesse": {"unimodal_a": 0.039, "fusion_retenue": 0.044},
        "definition_robustesse": "dégradation moyenne sous bruit A",
        "tailles": {"unimodal_a": 1217, "fusion_retenue": 1242},
        "benchmarks": {
            "unimodal_a": {"p50_ms": 0.02, "p95_ms": 0.03},
            "fusion_retenue": {"p50_ms": 0.05, "p95_ms": 0.06},
        },
        "manifeste": construire_manifeste_ensemble("fusion_retenue", [42, 43]),
        "chemin_manifeste": "models/modele_final_t5_manifest.json",
        "version_donnees": {"dvc_lock": "dvc.lock", "dvc_lock_sha256": "abc123"},
        "par_regime": {
            "bas": {"n": 10, "rmse": 0.05, "mae": 0.04, "biais": 0.01},
            "haut": {"n": 12, "rmse": 0.07, "mae": 0.05, "biais": -0.02},
        },
        "par_annee": {
            "2023": {"n": 11, "rmse": 0.05, "mae": 0.04, "biais": 0.0},
            "2024": {"n": 11, "rmse": 0.07, "mae": 0.05, "biais": -0.01},
        },
        "avertissements": ["Exemple d'avertissement."],
    }
    card = rediger_model_card(contexte)
    assert "aucun score de test dans la décision" in card
    assert "abc123" in card
    assert "| bas | 10 |" in card
    assert "| 2024 | 11 |" in card
    assert "models/modele_final_t5_seed42.pt" in card
    assert "C:/" not in card
    assert "Exemple d'avertissement." in card
