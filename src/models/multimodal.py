"""Assemblage modulaire du modèle multimodal depuis configs/model.yaml."""

import math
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


def decalage_b_depuis_config(config: dict, nom_fusion: str) -> float:
    """Décalage de centrage de B lu dans la config (0 si absent).

    La tête B de la fusion retenue est entraînée sur la cible centrée
    ``y - moyenne(y_image)`` : ses poids bruts prédisent donc un écart, pas
    des mètres. Le décalage (``decalage_b``, alias ``moyenne_cible_b``) doit
    être rajouté à chaque prédiction B. Il ne concerne que la fusion
    retenue : la concaténation est entraînée conjointement sur la cible non
    centrée, son décalage reste donc toujours 0.
    """
    if nom_fusion != "retenue":
        return 0.0
    reglages = (config.get("fusion") or {}).get("retenue") or {}
    valeur = reglages.get("decalage_b", reglages.get("moyenne_cible_b", 0.0))
    valeur = float(valeur)
    if not math.isfinite(valeur):
        raise ValueError("fusion.retenue.decalage_b doit être fini.")
    return valeur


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
        # Buffer (pas un paramètre) : persisté dans le state_dict, donc dans
        # chaque checkpoint, sans changer le nombre de paramètres appris.
        # Les anciens checkpoints sans cette clé sont gérés au chargement
        # (voir src.evaluation.predictions._charger_fusion_retenue).
        self.register_buffer(
            "decalage_b",
            torch.tensor(decalage_b_depuis_config(config, nom_fusion)),
        )

    def predire_a(self, x_a: torch.Tensor) -> torch.Tensor:
        """Sortie du modèle A seul, en mètres."""
        return self.tete_a(self.encodeur_a(x_a))

    def predire_b(self, s: torch.Tensor) -> torch.Tensor:
        """Sortie de la petite tête B seule (jours image), en mètres.

        Inclut le décalage de centrage : sans lui, la tête retenue (entraînée
        sur cible centrée) renverrait environ 0 au lieu d'environ 4,2 m.
        """
        return self.tete_b(self.encodeur_b(s)) + self.decalage_b

    def forward(
        self, x_a: torch.Tensor, s: torch.Tensor, a: torch.Tensor
    ) -> torch.Tensor:
        """Passe avant multimodale : retourne la prévision en mètres (N, 1)."""
        h_a = self.encodeur_a(x_a)
        y_a = self.tete_a(h_a)
        h_b = self.encodeur_b(s)
        # y_b en mètres (décalage rajouté) avant la fusion : c'est ce qui
        # corrige la fusion retenue assemblée sur les jours image.
        y_b = self.tete_b(h_b) + self.decalage_b
        self.dernier_y_a = y_a
        self.dernier_y_b = y_b
        self.dernier_a = a
        return self.fusion(
            h_a=h_a, h_b=h_b, y_a=y_a, y_b=y_b, s=s, a=a
        )


def construire_modele(
    config: dict,
    fusion: str | None = None,
    graine: int | None = None,
    decalage_b: float | None = None,
) -> ModeleMultimodal:
    """Fixe la graine puis assemble le modèle demandé.

    Par défaut : fusion active et graine lues dans configs/model.yaml.
    ``decalage_b`` (fusion retenue seulement) écrase la valeur de la config :
    c'est la moyenne de la cible sur les jours image du train.
    """
    nom_fusion = config["fusion"]["active"] if fusion is None else fusion
    graine_utilisee = (
        config["entrainement"]["graine"] if graine is None else graine
    )
    torch.manual_seed(int(graine_utilisee))
    modele = ModeleMultimodal(config, nom_fusion)
    if decalage_b is not None:
        if nom_fusion != "retenue":
            raise ValueError("decalage_b ne concerne que la fusion retenue.")
        if not math.isfinite(float(decalage_b)):
            raise ValueError("decalage_b doit être fini.")
        with torch.no_grad():
            modele.decalage_b.fill_(float(decalage_b))
    return modele
