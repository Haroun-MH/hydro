"""Assemblage modulaire du modèle multimodal depuis configs/model.yaml."""

from pathlib import Path

import torch
import yaml
from torch import nn

from src.models.encoders import EncodeurA, EncodeurB, IndicateurImage
from src.models.fusion import FusionConcatenation, FusionRetenue, FusionTardive
from src.models.heads import TeteA, TeteB


def charger_config_modele(chemin: str | Path) -> dict:
    """Lit le fichier YAML des réglages du modèle."""
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def compter_parametres(module: nn.Module) -> int:
    """Nombre de paramètres entraînables d'un module."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _construire_fusion(nom: str, config: dict) -> nn.Module:
    fusion = config["fusion"]
    if nom == "concatenation":
        reglages = fusion["concatenation"]
        return FusionConcatenation(
            reglages["entree"],
            reglages["sortie"],
            config["modalites"]["B"]["cache"],
        )
    if nom == "tardive":
        reglages = fusion["tardive"]
        return FusionTardive(reglages["beta"], reglages["s_ref"])
    if nom == "retenue":
        reglages = fusion["retenue"]
        return FusionRetenue(reglages["beta"])
    raise ValueError(f"Fusion inconnue : {nom}")


class ModeleMultimodal(nn.Module):
    """Modèle A + petite tête B + fusion choisie (concat, tardive ou retenue)."""

    def __init__(self, config: dict, nom_fusion: str) -> None:
        super().__init__()
        modalites = config["modalites"]
        tetes = config["tetes"]

        reglages_a = modalites["A"]
        self.encodeur_a = EncodeurA(
            reglages_a["entrees"], reglages_a["cache"], reglages_a["dropout"]
        )
        self.tete_a = TeteA(tetes["A"]["entree"], tetes["A"]["sortie"])

        reglages_b = modalites["B"]
        self.encodeur_b = EncodeurB(reglages_b["entrees"], reglages_b["cache"])
        self.tete_b = TeteB(tetes["B"]["entree"], tetes["B"]["sortie"])
        self.indicateur_b = IndicateurImage(reglages_b["seuil_vv_db"])

        self.fusion = _construire_fusion(nom_fusion, config)

    def predire_a(self, x_a: torch.Tensor) -> torch.Tensor:
        """Sortie du modèle A seul, en mètres."""
        return self.tete_a(self.encodeur_a(x_a))

    def predire_b(self, s: torch.Tensor) -> torch.Tensor:
        """Sortie de la petite tête B seule (jours image), en mètres."""
        return self.tete_b(self.encodeur_b(s))

    def forward(
        self, x_a: torch.Tensor, s: torch.Tensor, a: torch.Tensor
    ) -> torch.Tensor:
        """Passe avant multimodale : retourne la prévision en mètres (N, 1)."""
        h_a = self.encodeur_a(x_a)
        y_a = self.tete_a(h_a)
        h_b = self.encodeur_b(s)
        y_b = self.tete_b(h_b)
        self.dernier_y_a = y_a
        self.dernier_y_b = y_b
        self.dernier_a = a
        return self.fusion(
            h_a=h_a, h_b=h_b, y_a=y_a, y_b=y_b, s=s, a=a
        )


def construire_modele(
    config: dict, fusion: str | None = None, graine: int | None = None
) -> ModeleMultimodal:
    """Fixe la graine puis assemble le modèle demandé.

    Par défaut : fusion active et graine lues dans configs/model.yaml.
    """
    nom_fusion = config["fusion"]["active"] if fusion is None else fusion
    graine_utilisee = (
        config["entrainement"]["graine"] if graine is None else graine
    )
    torch.manual_seed(int(graine_utilisee))
    return ModeleMultimodal(config, nom_fusion)
