# ruff: noqa: E501
import json

from src.evaluation.ablations import (
    appliquer_surcharges,
    construire_ablations,
    plan_variantes,
)


def _modele_rigoureux(rmse_graine, rmse_agrege, mae_graine=0.04, mae_agrege=0.038):
    return {
        "resume_graines": {
            "rmse": {"moyenne": rmse_graine, "ecart_type": 0.002},
            "mae": {"moyenne": mae_graine, "ecart_type": 0.001},
        },
        "prediction_agregee": {
            "metriques": {"rmse": rmse_agrege, "mae": mae_agrege}
        },
    }


def _ecrire_ablations(tmp_path):
    evaluation = {
        "meta": {"n": 687},
        "modeles": {
            "unimodal_a": _modele_rigoureux(0.0643, 0.0585),
            "fusion_simple": _modele_rigoureux(0.0628, 0.0578),
            "fusion_retenue": _modele_rigoureux(0.0628, 0.0576),
        },
    }
    unimodal_b = {
        "resume": {
            "rmse": {"moyenne": 0.4526, "ecart_type": 0.0042},
            "mae": {"moyenne": 0.4144, "ecart_type": 0.0028},
        }
    }
    eval_path = tmp_path / "evaluation_rigoureuse.json"
    eval_path.write_text(json.dumps(evaluation), encoding="utf-8")
    b_path = tmp_path / "unimodal_b.json"
    b_path.write_text(json.dumps(unimodal_b), encoding="utf-8")

    params = {
        "sorties": {
            "evaluation_rigoureuse_json": str(eval_path),
            "unimodal_b": str(b_path),
            "ablations_json": str(tmp_path / "ablations.json"),
            "ablations_md": str(tmp_path / "ablations.md"),
            "dossier_plots_ablations": str(tmp_path / "plots"),
            "dossier_ablations_reentrainees": str(tmp_path / "reentrainees"),
            "dossier_modeles_ablations": str(tmp_path / "modeles_ablations"),
        }
    }
    return construire_ablations(params)


def test_construire_ablations_utilise_le_rmse_agrege_du_test(tmp_path):
    json_path, md_path = _ecrire_ablations(tmp_path)
    rapport = json.loads(json_path.read_text(encoding="utf-8"))
    configurations = rapport["configurations"]

    assert len(configurations) == 9
    assert rapport["meta"]["source_test"].endswith("evaluation_rigoureuse.json")
    assert "prediction_agregee.metriques.rmse" in rapport["meta"]["definition_rmse_test"]

    complet = configurations[0]
    assert complet["ecart_rmse"] == 0.0
    assert complet["rmse_agrege_test"] == 0.0576
    assert complet["rmse_moyenne"] == 0.0628

    sans_b = configurations[2]
    assert sans_b["rmse_agrege_test"] == 0.0585
    assert abs(sans_b["ecart_rmse"] - 0.0009) < 1e-12

    concat = configurations[3]
    assert concat["rmse_agrege_test"] == 0.0578
    assert abs(concat["ecart_rmse"] - 0.0002) < 1e-12

    sans_a = configurations[1]
    assert sans_a["rmse_agrege_test"] is None
    assert sans_a["ecart_rmse"] is None
    assert sans_a["rmse_moyenne"] == 0.4526

    # Sans artefact de ré-entraînement : proxys étiquetés, artefact attendu.
    for ligne in configurations[5:]:
        assert ligne["statut"] == "proxy T4 (non ré-entraîné isolément)"
        assert ligne["source"] == "proxy"
        assert ligne["artefact"] is None
        assert ligne["artefact_attendu"].endswith(f"{ligne['variante']}.json")
        assert ligne["rmse_agrege_test"] == 0.0578
    assert [ligne["variante"] for ligne in configurations[5:]] == [
        "sans_modality_dropout",
        "sans_pertes_auxiliaires",
        "encodeurs_figes",
        "encodeurs_affines",
    ]
    md = md_path.read_text(encoding="utf-8")
    assert "RMSE test agrégé" in md
    assert "0.0585" in md


def test_plan_variantes_isole_un_seul_composant():
    variantes = plan_variantes({})
    assert [v["nom"] for v in variantes] == [
        "sans_modality_dropout",
        "sans_pertes_auxiliaires",
        "encodeurs_figes",
        "encodeurs_affines",
    ]
    for variante in variantes:
        assert variante["graines"] == [42, 43, 44]
        assert variante["artefact"] == (
            f"reports/ablations_reentrainees/{variante['nom']}.json"
        )
        assert variante["checkpoints"]["42"] == (
            f"models/ablations/{variante['nom']}_seed42.pt"
        )
        # Une seule surcharge, différente de la référence T4.
        assert len(variante["surcharges"]) == 1
        (cle, valeur), = variante["surcharges"].items()
        assert variante["reference"][cle] != valeur
    reference = variantes[0]["reference"]
    assert reference == {
        "modality_dropout": 0.1,
        "poids_perte_auxiliaire": 0.3,
        "epoques_gel_encodeurs": 5,
    }


def test_appliquer_surcharges_reference_et_gel_total():
    config_base = {"entrainement": {"epoques": 40, "learning_rate": 0.001}}
    variantes = {v["nom"]: v for v in plan_variantes({})}
    sans_dropout = appliquer_surcharges(
        config_base, variantes["sans_modality_dropout"]
    )
    assert sans_dropout["entrainement"]["modality_dropout"] == 0.0
    assert sans_dropout["entrainement"]["poids_perte_auxiliaire"] == 0.3
    assert sans_dropout["entrainement"]["epoques_gel_encodeurs"] == 5
    figes = appliquer_surcharges(config_base, variantes["encodeurs_figes"])
    assert figes["entrainement"]["epoques_gel_encodeurs"] == 40
    affines = appliquer_surcharges(config_base, variantes["encodeurs_affines"])
    assert affines["entrainement"]["epoques_gel_encodeurs"] == 0
    # La configuration de base n'est jamais modifiée.
    assert "modality_dropout" not in config_base["entrainement"]


def test_artefact_reentraine_remplace_le_proxy(tmp_path):
    dossier = tmp_path / "reentrainees"
    dossier.mkdir()
    artefact = {
        "variante": "sans_modality_dropout",
        "graines": [42, 43, 44],
        "resume": {
            "test": {
                "rmse": {"moyenne": 0.0601, "ecart_type": 0.0011},
                "mae": {"moyenne": 0.0421, "ecart_type": 0.0009},
            }
        },
        "prediction_agregee_test": {"n": 687, "rmse": 0.0555, "mae": 0.0375},
    }
    (dossier / "sans_modality_dropout.json").write_text(
        json.dumps(artefact), encoding="utf-8"
    )
    json_path, md_path = _ecrire_ablations(tmp_path)
    rapport = json.loads(json_path.read_text(encoding="utf-8"))
    ligne = rapport["configurations"][5]
    assert ligne["source"] == "artefact_reentraine"
    assert ligne["statut"].startswith("mesuré (ré-entraîné isolément")
    assert ligne["rmse_agrege_test"] == 0.0555
    assert abs(ligne["ecart_rmse"] - (0.0555 - 0.0576)) < 1e-12
    # Les autres variantes restent des proxys.
    assert rapport["configurations"][6]["source"] == "proxy"
    assert "ré-entraînées isolément" in md_path.read_text(encoding="utf-8")
