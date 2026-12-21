import numpy as np

from src.evaluation.xai import shapley_modalites


def test_shapley_modalites_deux_modalites_exact():
    empty = np.zeros(4)
    only_a = np.array([1.0, 1.0, 1.0, 1.0])
    only_b = np.array([2.0, 2.0, 2.0, 2.0])
    both = np.array([4.0, 4.0, 4.0, 4.0])
    valeurs = shapley_modalites(empty, only_a, only_b, both)
    assert np.allclose(valeurs["A"], 1.5)
    assert np.allclose(valeurs["B"], 2.5)
