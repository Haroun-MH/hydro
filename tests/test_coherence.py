"""Tests du contrôle de cohérence des rapports, sur JSON synthétiques.

Sans torch : seuls des fichiers JSON temporaires sont lus.
"""

import json

from src.evaluation.coherence import main, verifier_coherence


def _ecrire(tmp_path, nom, contenu):
    chemin = tmp_path / nom
    chemin.write_text(json.dumps(contenu), encoding="utf-8")
    return str(chemin)


def _rapports_coherents(tmp_path):
    """Jeu minimal mais cohérent des cinq rapports contrôlés."""
    return {
        "comparaison_tache4": _ecrire(
            tmp_path,
            "comparaison_tache4.json",
            {
                "fusion_retenue_beta": {"moyenne": 0.10, "ecart_type": 0.02},
                "tableau_test_officiel": [
                    {"modele": "Unimodal A", "test_rmse_moy": 0.064},
                    {"modele": "Fusion simple", "test_rmse_moy": 0.063},
                    {"modele": "Fusion retenue", "test_rmse_moy": 0.062},
                ],
            },
        ),
        "fusion_retenue": _ecrire(
            tmp_path,
            "fusion_retenue.json",
            {
                "beta": {"moyenne": 0.10, "ecart_type": 0.02},
                "par_graine": [
                    {"graine": 42, "beta_calibre": 0.08},
                    {"graine": 43, "beta_calibre": 0.12},
                ],
                "resume": {"test": {"rmse": {"moyenne": 0.062}}},
            },
        ),
        "evaluation_rigoureuse": _ecrire(
            tmp_path,
            "evaluation_rigoureuse.json",
            {
                "modeles": {
                    "unimodal_a": {
                        "resume_graines": {"rmse": {"moyenne": 0.064}},
                        "prediction_agregee": {"metriques": {"rmse": 0.058}},
                    },
                    "fusion_simple": {
                        "resume_graines": {"rmse": {"moyenne": 0.063}},
                        "prediction_agregee": {"metriques": {"rmse": 0.057}},
                    },
                    "fusion_retenue": {
                        "resume_graines": {"rmse": {"moyenne": 0.062}},
                        "prediction_agregee": {"metriques": {"rmse": 0.056}},
                    },
                }
            },
        ),
        "ablations": _ecrire(
            tmp_path,
            "ablations_t5.json",
            {
                "configurations": [
                    {
                        "configuration": "Modèle complet (fusion retenue)",
                        "rmse_agrege_test": 0.056,
                        "rmse_moyenne": 0.062,
                        "ecart_rmse": 0.0,
                    },
                    {
                        "configuration": "Sans modalité B (A seule)",
                        "rmse_agrege_test": 0.058,
                        "rmse_moyenne": 0.064,
                        "ecart_rmse": 0.002,
                    },
                    {
                        "configuration": "Fusion retenue -> concaténation",
                        "rmse_agrege_test": 0.057,
                        "rmse_moyenne": 0.063,
                        "ecart_rmse": 0.001,
                    },
                ]
            },
        ),
        "selection_modele": _ecrire(
            tmp_path,
            "selection_modele_t5.json",
            {
                "performance_rmse_test": {
                    "unimodal_a": 0.058,
                    "fusion_simple": 0.057,
                    "fusion_retenue": 0.056,
                },
                "scores_normalises": {
                    "unimodal_a": 0.4,
                    "fusion_simple": 0.6,
                    "fusion_retenue": 0.8,
                },
                "modele_final": "fusion_retenue",
                "modele_final_checkpoint": "models/modele_final_t5_manifest.json",
                "modele_final_checkpoints": [
                    {"graine": 42, "chemin": "models/modele_final_t5_seed42.pt"}
                ],
            },
        ),
    }


def test_rapports_coherents_aucune_incoherence(tmp_path):
    bilan = verifier_coherence(_rapports_coherents(tmp_path))
    assert bilan["incoherences"] == []
    assert bilan["avertissements"] == []
    assert bilan["controles"]


def test_beta_divergent_detecte(tmp_path):
    chemins = _rapports_coherents(tmp_path)
    comparaison = json.loads(
        open(chemins["comparaison_tache4"], encoding="utf-8").read()
    )
    comparaison["fusion_retenue_beta"]["moyenne"] = 0.13
    _ecrire(tmp_path, "comparaison_tache4.json", comparaison)
    bilan = verifier_coherence(chemins)
    assert any("beta" in message for message in bilan["incoherences"])


def test_rmse_divergent_detecte(tmp_path):
    chemins = _rapports_coherents(tmp_path)
    selection = json.loads(
        open(chemins["selection_modele"], encoding="utf-8").read()
    )
    selection["performance_rmse_test"]["fusion_retenue"] = 0.060
    _ecrire(tmp_path, "selection_modele_t5.json", selection)
    bilan = verifier_coherence(chemins)
    assert any(
        "RMSE test agrégé de fusion_retenue" in message
        for message in bilan["incoherences"]
    )


def test_chemin_absolu_windows_detecte(tmp_path):
    chemins = _rapports_coherents(tmp_path)
    selection = json.loads(
        open(chemins["selection_modele"], encoding="utf-8").read()
    )
    selection["modele_final_checkpoint"] = "C:/Users/HP/hydro/models/x.pt"
    _ecrire(tmp_path, "selection_modele_t5.json", selection)
    bilan = verifier_coherence(chemins)
    assert any("chemin absolu" in message for message in bilan["incoherences"])


def test_fichier_absent_avertissement_pas_incoherence(tmp_path):
    chemins = _rapports_coherents(tmp_path)
    chemins["ablations"] = str(tmp_path / "absent.json")
    bilan = verifier_coherence(chemins)
    assert bilan["incoherences"] == []
    assert any("absent" in message for message in bilan["avertissements"])


def test_code_sortie_cli(tmp_path, monkeypatch, capsys):
    chemins = _rapports_coherents(tmp_path)
    # Sans argument, les chemins par défaut sont relatifs au répertoire
    # courant : on se place dans un dossier reports/ synthétique.
    dossier = tmp_path / "reports"
    dossier.mkdir()
    noms = {
        "comparaison_tache4": "comparaison_tache4.json",
        "fusion_retenue": "fusion_retenue.json",
        "evaluation_rigoureuse": "evaluation_rigoureuse.json",
        "ablations": "ablations_t5.json",
        "selection_modele": "selection_modele_t5.json",
    }
    for cle, nom in noms.items():
        contenu = open(chemins[cle], encoding="utf-8").read()
        (dossier / nom).write_text(contenu, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert main([]) == 0
    assert "Cohérence OK" in capsys.readouterr().out
    # Divergence de beta : code de sortie non nul.
    comparaison = json.loads(
        (dossier / "comparaison_tache4.json").read_text(encoding="utf-8")
    )
    comparaison["fusion_retenue_beta"]["moyenne"] = 0.5
    (dossier / "comparaison_tache4.json").write_text(
        json.dumps(comparaison), encoding="utf-8"
    )
    assert main([]) == 1
    assert "Incohérence" in capsys.readouterr().out
