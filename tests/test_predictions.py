"""Tests du format des prédictions de test (Tâche 5), sans données réelles."""

import json
from datetime import date, timedelta

import numpy as np

from src.evaluation.predictions import assembler_payload, assigner_regimes


def test_assembler_payload_687_lignes(tmp_path):
    """Le fichier sérialisé garde 687 observations alignées par date."""
    n = 687
    rng = np.random.default_rng(0)
    debut = date(2023, 1, 1)
    dates = [(debut + timedelta(days=i)).isoformat() for i in range(n)]
    y_vrai = rng.normal(3.0, 0.2, size=n)
    seuils = [2.9, 3.1]
    noms = ["bas", "moyen", "haut"]
    regimes = assigner_regimes(y_vrai, seuils, noms)
    observations = {
        "dates": dates,
        "y_vrai": y_vrai,
        "a": np.zeros(n, dtype=int),
        "s": np.zeros(n),
        "regime": regimes,
        "annee": [int(d[:4]) for d in dates],
    }
    predictions = {
        "unimodal_a": {
            "graines": {
                "42": rng.normal(3.0, 0.2, size=n).tolist(),
                "43": rng.normal(3.0, 0.2, size=n).tolist(),
                "44": rng.normal(3.0, 0.2, size=n).tolist(),
            }
        }
    }
    payload = assembler_payload(
        observations, predictions, {"split": "test", "graines": [42, 43, 44]}
    )

    assert payload["meta"]["n"] == 687
    assert len(payload["observations"]["dates"]) == 687
    assert len(payload["observations"]["y_vrai"]) == 687
    assert len(payload["predictions"]["unimodal_a"]["graines"]["42"]) == 687
    assert set(payload["observations"]["regime"]) <= set(noms)

    chemin = tmp_path / "predictions_test.json"
    chemin.write_text(json.dumps(payload), encoding="utf-8")
    relu = json.loads(chemin.read_text(encoding="utf-8"))
    assert relu["meta"]["n"] == 687
    assert relu["observations"]["dates"][-1] == dates[-1]


def test_assigner_regimes_bornes():
    """Les seuils sont strictement croissants et les bornes sont stables."""
    regimes = assigner_regimes(
        [-1.0, 0.0, 1.0, 2.0], [0.0, 1.0], ["bas", "moyen", "haut"]
    )
    assert regimes == ["bas", "moyen", "haut", "haut"]
