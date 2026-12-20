"""Tests de la boucle d'entraînement et des métriques (T4.3a).

Sans réseau, sur des petits échantillons synthétiques, une seule époque.
Les paramètres de l'entraînement sont ceux de configs/model.yaml,
avec époques réduites à 1 pour le petit échantillon.
"""

from pathlib import Path

import pytest
import torch
import yaml

from src.evaluation.evaluation import metriques
from src.training.entrainement import entrainer

RACINE = Path(__file__).resolve().parents[1]


def _parametres():
    """Charge configs/model.yaml et adapte l'échantillon (1 époque)."""
    with (RACINE / "configs" / "model.yaml").open("r", encoding="utf-8") as fichier:
        config = yaml.safe_load(fichier)
    parametres = dict(config["entrainement"])
    parametres["epoques"] = 1
    parametres["taille_lot"] = 4
    return parametres


def test_entrainement_boucle_tourne():
    torch.manual_seed(0)
    X_train = torch.randn(8, 3)
    y_train = torch.randn(8, 1)
    X_val = torch.randn(4, 3)
    y_val = torch.randn(4, 1)
    modele = torch.nn.Linear(3, 1)
    modele, historique, meilleur_epoch = entrainer(
        modele,
        (X_train, y_train),
        (X_val, y_val),
        _parametres(),
    )
    assert len(historique) == 1
    assert meilleur_epoch == 1
    assert set(historique[0]) == {"epoch", "perte", "rmse", "duree_s"}


def test_graine_deterministe():
    X_train = torch.randn(8, 3)
    y_train = torch.randn(8, 1)
    X_val = torch.randn(4, 3)
    y_val = torch.randn(4, 1)
    parametres = _parametres()

    torch.manual_seed(0)
    modele_1 = torch.nn.Linear(3, 1)
    torch.manual_seed(0)
    modele_2 = torch.nn.Linear(3, 1)

    modele_1, _, _ = entrainer(
        modele_1, (X_train, y_train), (X_val, y_val), parametres
    )
    modele_2, _, _ = entrainer(
        modele_2, (X_train, y_train), (X_val, y_val), parametres
    )

    for p1, p2 in zip(modele_1.parameters(), modele_2.parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_metriques_correctes():
    pred = torch.tensor([[1.0], [2.0]])
    cible = torch.tensor([[1.0], [3.0]])
    resultat = metriques(pred, cible)
    assert resultat["rmse"] == pytest.approx(0.7071067811865476)
    assert resultat["mae"] == pytest.approx(0.5)
