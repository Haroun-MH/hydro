import torch

from src.evaluation.selection_modele import benchmark


def test_benchmark_retourne_p50_p95():
    modele = torch.nn.Linear(3, 1)
    entree = torch.zeros(1, 3)
    p50, p95 = benchmark(modele, entree, repetitions=10)
    assert p50 >= 0
    assert p95 >= p50
