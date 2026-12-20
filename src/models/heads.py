"""Têtes de prédiction des modalités A et B."""

import torch
from torch import nn


class TeteA(nn.Module):
    """Tête de régression du modèle A : 32 -> 1 mètres."""

    def __init__(self, entree: int, sortie: int) -> None:
        super().__init__()
        self.couche = nn.Linear(entree, sortie)

    def forward(self, h_a: torch.Tensor) -> torch.Tensor:
        return self.couche(h_a)


class TeteB(nn.Module):
    """Dernière partie de la petite tête B : 8 -> 1 mètres."""

    def __init__(self, entree: int, sortie: int) -> None:
        super().__init__()
        self.couche = nn.Linear(entree, sortie)

    def forward(self, h_b: torch.Tensor) -> torch.Tensor:
        return self.couche(h_b)
