# ruff: noqa: E501
import json

from src.evaluation.ablations import construire_ablations


def test_construire_ablations(tmp_path):
    unimodal_a = tmp_path / "unimodal_a.json"
    unimodal_b = tmp_path / "unimodal_b.json"
    fusion_simple = tmp_path / "fusion_simple.json"
    fusion_retenue = tmp_path / "fusion_retenue.json"

    unimodal_a.write_text(json.dumps({"resume": {"test": {"rmse": {"moyenne": 0.0643, "ecart_type": 0.002}, "mae": {"moyenne": 0.0462, "ecart_type": 0.0017}}}}), encoding="utf-8")
    unimodal_b.write_text(json.dumps({"resume": {"rmse": {"moyenne": 0.4526, "ecart_type": 0.0042}, "mae": {"moyenne": 0.4144, "ecart_type": 0.0028}}}), encoding="utf-8")
    fusion_simple.write_text(json.dumps({"resume": {"test": {"rmse": {"moyenne": 0.0628, "ecart_type": 0.0031}, "mae": {"moyenne": 0.0447, "ecart_type": 0.003}}}}), encoding="utf-8")
    fusion_retenue.write_text(json.dumps({"resume": {"test": {"rmse": {"moyenne": 0.0628, "ecart_type": 0.0014}, "mae": {"moyenne": 0.0444, "ecart_type": 0.0005}}}}), encoding="utf-8")

    params = {
        "sorties": {
            "unimodal_a": str(unimodal_a),
            "unimodal_b": str(unimodal_b),
            "fusion_simple": str(fusion_simple),
            "fusion_retenue": str(fusion_retenue),
            "ablations_json": str(tmp_path / "ablations.json"),
            "ablations_md": str(tmp_path / "ablations.md"),
            "dossier_plots_ablations": str(tmp_path / "plots"),
        }
    }
    json_path, md_path = construire_ablations(params)
    rapport = json.loads(json_path.read_text(encoding="utf-8"))

    assert len(rapport["configurations"]) == 8
    assert rapport["configurations"][0]["ecart_rmse"] == 0.0
    assert rapport["configurations"][7]["statut"] == "deux variantes mesurées"
    assert "Ablations" in md_path.read_text(encoding="utf-8")
