"""Encodeurs des modalités A (tabulaire) et B (image)."""

import torch
from torch import nn


class EncodeurA(nn.Module):
    """Encodeur tabulaire A : MLP 3 -> 32 -> 32, sortie h_A."""

    def __init__(self, entrees: int, cache: int, dropout: float) -> None:
        super().__init__()
        self.reseau = nn.Sequential(
            nn.Linear(entrees, cache),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(cache, cache),
            nn.ReLU(),
        )

    def forward(self, x_a: torch.Tensor) -> torch.Tensor:
        return self.reseau(x_a)


class EncodeurB(nn.Module):
    """Première partie de la petite tête B : 1 -> 8, sortie h_B.

    L'ensemble EncodeurB (1 -> 8) + TeteB (8 -> 1) forme la tête 1 -> 8 -> 1,
    entraînée seulement sur les jours où une image existe.
    """

    def __init__(self, entrees: int, cache: int) -> None:
        super().__init__()
        self.reseau = nn.Sequential(
            nn.Linear(entrees, cache),
            nn.ReLU(),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.reseau(s)


class IndicateurImage:
    """Indicateur image figé, sans aucun poids appris.

    s = part des pixels valides dont le VV est sous le seuil d'eau.
    a = 1 si au moins un pixel valide existe dans l'image, sinon 0.
    """

    def __init__(self, seuil_vv_db: float) -> None:
        self.seuil_vv_db = float(seuil_vv_db)

    def __call__(
        self, vv: torch.Tensor, valides: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        masque = valides.bool()
        nb_valides = masque.sum(dim=1, keepdim=True)
        nb_eau = ((vv < self.seuil_vv_db) & masque).sum(dim=1, keepdim=True)
        s = nb_eau.float() / nb_valides.clamp_min(1).float()
        a = (nb_valides > 0).float()
        return s, a
