# ruff: noqa: E501
import json

from src.evaluation.ablations import construire_ablations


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
        }
    }
    return construire_ablations(params)


def test_construire_ablations_utilise_le_rmse_agrege_du_test(tmp_path):
    json_path, md_path = _ecrire_ablations(tmp_path)
    rapport = json.loads(json_path.read_text(encoding="utf-8"))
    configurations = rapport["configurations"]

    assert len(configurations) == 8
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

    assert configurations[7]["statut"] == "proxy T4 (deux variantes non isolées)"
    md = md_path.read_text(encoding="utf-8")
    assert "RMSE test agrégé" in md
    assert "0.0585" in md
