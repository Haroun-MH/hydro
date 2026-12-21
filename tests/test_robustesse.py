import torch

from src.evaluation.robustesse import bruit_gaussien_a, masquer_lignes


def test_bruit_gaussien_reproductible():
    x = torch.zeros(5, 3)
    premier = bruit_gaussien_a(x, 0.25, 42)
    second = bruit_gaussien_a(x, 0.25, 42)
    assert torch.equal(premier, second)
    assert premier.shape == x.shape
    assert not torch.equal(premier, x)


def test_masquer_lignes_complete():
    x = torch.ones(8, 3)
    masque = masquer_lignes(x, 1.0, 42)
    assert torch.count_nonzero(masque) == 0
    partiel = masquer_lignes(x, 0.25, 42)
    assert 0 < torch.count_nonzero(partiel) < x.numel()
