"""Fusions multimodales avec une interface commune.

Toutes les fusions exposent :
    forward(h_a, h_b, y_a, y_b, s, a) -> y
avec h_a (N, 32), h_b (N, 8), y_a (N, 1), y_b (N, 1), s (N, 1), a (N, 1).
"""

import torch
from torch import nn
from torch.nn import functional as F


class FusionConcatenation(nn.Module):
    """Fusion simple : concatène h_A, h_B et le masque a, puis projette vers 1."""

    def __init__(self, entree: int, sortie: int) -> None:
        super().__init__()
        self.couche = nn.Linear(entree, sortie)

    def forward(
        self,
        h_a: torch.Tensor,
        h_b: torch.Tensor,
        y_a: torch.Tensor,
        y_b: torch.Tensor,
        s: torch.Tensor,
        a: torch.Tensor,
    ) -> torch.Tensor:
        h_b_masque = h_b * a
        return self.couche(F.relu(torch.cat([h_a, h_b_masque, a], dim=1)))


class FusionTardive(nn.Module):
    """Variante de comparaison (Tâche 3) : y_A + a * beta * (s - s_ref).

    beta et s_ref viennent de configs/model.yaml ; ce ne sont pas des poids
    appris. Avec beta = 0, la sortie est exactement y_A.
    """

    def __init__(self, beta: float, s_ref: float) -> None:
        super().__init__()
        self.register_buffer("beta", torch.tensor(float(beta)))
        self.register_buffer("s_ref", torch.tensor(float(s_ref)))

    def forward(
        self,
        h_a: torch.Tensor,
        h_b: torch.Tensor,
        y_a: torch.Tensor,
        y_b: torch.Tensor,
        s: torch.Tensor,
        a: torch.Tensor,
    ) -> torch.Tensor:
        return y_a + a * self.beta * (s - self.s_ref)


class FusionRetenue(nn.Module):
    """Fusion retenue : y_A + a * beta * (y_B - y_A).

    beta sera calibré sur les jours image du train seulement (T4.5). Avec
    beta = 0 ou a = 0, la sortie est exactement y_A.
    """

    def __init__(self, beta: float) -> None:
        super().__init__()
        self.register_buffer("beta", torch.tensor(float(beta)))

    def forward(
        self,
        h_a: torch.Tensor,
        h_b: torch.Tensor,
        y_a: torch.Tensor,
        y_b: torch.Tensor,
        s: torch.Tensor,
        a: torch.Tensor,
    ) -> torch.Tensor:
        return y_a + a * self.beta * (y_b - y_a)
