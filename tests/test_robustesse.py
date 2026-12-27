"""Tests robustesse (Tâche 5D) : helpers purs sans torch, plus les anciens."""

import numpy as np
import pytest

from src.evaluation.robustesse import corrompre_s, permuter_s, rmse_numpy


def test_corruption_s_bornee_et_identite_a_zero():
    s = np.linspace(0.0, 1.0, 15)
    for type_corruption in ("gaussien", "saturation", "valeurs_aberrantes"):
        assert np.allclose(corrompre_s(s, type_corruption, 0.0, 42), s)
        corrompu = corrompre_s(s, type_corruption, 1.0, 42)
        assert corrompu.min() >= 0.0
        assert corrompu.max() <= 1.0


def test_corruption_s_reproductible_et_effet_croissant():
    s = np.full(200, 0.5)
    premier = corrompre_s(s, "gaussien", 0.25, 42)
    assert np.array_equal(premier, corrompre_s(s, "gaussien", 0.25, 42))
    faible = np.mean(np.abs(corrompre_s(s, "gaussien", 0.05, 42) - s))
    fort = np.mean(np.abs(corrompre_s(s, "gaussien", 0.5, 42) - s))
    assert fort > faible
    # Saturation : pousse vers les extrêmes, de façon déterministe.
    sature = corrompre_s(np.array([0.25, 0.75]), "saturation", 1.0, 42)
    assert np.allclose(sature, [0.0, 1.0])
    # Valeurs aberrantes à 100 % : uniquement 0 ou 1.
    aberrant = corrompre_s(s, "valeurs_aberrantes", 1.0, 42)
    assert set(np.unique(aberrant)) <= {0.0, 1.0}


def test_permutation_s_sans_point_fixe():
    s = np.linspace(0.05, 0.95, 15)
    echange = permuter_s(s, 42)
    assert sorted(echange) == sorted(s)
    assert np.all(echange != s)
    assert np.array_equal(echange, permuter_s(s, 42))


def test_rmse_numpy():
    assert rmse_numpy([1.0, 2.0], [1.0, 2.0]) == 0.0
    assert np.isclose(rmse_numpy([0.0], [3.0]), 3.0)


def test_bruit_gaussien_reproductible():
    torch = pytest.importorskip("torch")
    from src.evaluation.robustesse import bruit_gaussien_a

    x = torch.zeros(5, 3)
    premier = bruit_gaussien_a(x, 0.25, 42)
    second = bruit_gaussien_a(x, 0.25, 42)
    assert torch.equal(premier, second)
    assert premier.shape == x.shape
    assert not torch.equal(premier, x)


def test_masquer_lignes_complete():
    torch = pytest.importorskip("torch")
    from src.evaluation.robustesse import masquer_lignes

    x = torch.ones(8, 3)
    masque = masquer_lignes(x, 1.0, 42)
    assert torch.count_nonzero(masque) == 0
    partiel = masquer_lignes(x, 0.25, 42)
    assert 0 < torch.count_nonzero(partiel) < x.numel()
