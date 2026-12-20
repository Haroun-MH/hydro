"""Tests unitaires des modèles multimodaux (T4.1), sans données réelles.

Quatre tests : dimensions, modalité image manquante, sur-apprentissage d'un
petit lot, reproductibilité avec la même graine.
"""

import copy
from pathlib import Path

import torch
from torch.nn import functional as F

from src.models.multimodal import (
    charger_config_modele,
    compter_parametres,
    construire_modele,
)

RACINE = Path(__file__).resolve().parents[1]
CHEMIN_CONFIG = RACINE / "configs" / "model.yaml"


def _config() -> dict:
    return copy.deepcopy(charger_config_modele(CHEMIN_CONFIG))


def test_dimensions_et_nombre_de_parametres():
    """Les sorties ont la bonne forme et les tailles de réseaux sont celles prévues."""
    config = _config()
    lot_a = torch.randn(8, config["modalites"]["A"]["entrees"])
    lot_s = torch.rand(8, config["modalites"]["B"]["entrees"])
    lot_a_present = torch.ones(8, 1)

    for nom_fusion in ("concatenation", "tardive", "retenue"):
        modele = construire_modele(config, fusion=nom_fusion)
        modele.eval()
        sortie = modele(lot_a, lot_s, lot_a_present)
        assert sortie.shape == (8, config["tetes"]["A"]["sortie"])
        assert torch.isfinite(sortie).all()
        assert modele.encodeur_a(lot_a).shape == (8, config["modalites"]["A"]["cache"])
        assert modele.encodeur_b(lot_s).shape == (8, config["modalites"]["B"]["cache"])

    modele = construire_modele(config, fusion="retenue")
    assert compter_parametres(modele.encodeur_a) == 1184
    assert compter_parametres(modele.tete_a) == 33
    assert compter_parametres(modele.encodeur_a) + compter_parametres(modele.tete_a) == 1217
    assert compter_parametres(modele.encodeur_b) == 16
    assert compter_parametres(modele.tete_b) == 9
    assert compter_parametres(modele.encodeur_b) + compter_parametres(modele.tete_b) == 25


def test_modalite_image_manquante_ignore_beta():
    """Avec a = 0, la fusion retombe exactement sur le modèle A, même si beta != 0."""
    config = _config()
    config["fusion"]["retenue"]["beta"] = 0.5
    modele = construire_modele(config, fusion="retenue")
    modele.eval()

    lot_a = torch.randn(8, config["modalites"]["A"]["entrees"])
    lot_s = torch.rand(8, config["modalites"]["B"]["entrees"])
    a_absente = torch.zeros(8, 1)
    a_presente = torch.ones(8, 1)

    y_a = modele.predire_a(lot_a)
    y_absente = modele(lot_a, lot_s, a_absente)
    assert torch.allclose(y_absente, y_a)

    y_b = modele.predire_b(lot_s)
    attendu = y_a + a_presente * config["fusion"]["retenue"]["beta"] * (y_b - y_a)
    y_presente = modele(lot_a, lot_s, a_presente)
    assert torch.allclose(y_presente, attendu)


def test_sur_apprentissage_petit_lot():
    """Le modèle arrive à réduire fortement la perte sur un lot de 8 lignes."""
    config = _config()
    modele = construire_modele(config, fusion="retenue")
    modele.eval()

    generateur = torch.Generator().manual_seed(config["entrainement"]["graine"])
    lot_a = torch.randn(8, config["modalites"]["A"]["entrees"], generator=generateur)
    lot_s = torch.rand(8, config["modalites"]["B"]["entrees"], generator=generateur)
    lot_a_present = torch.ones(8, 1)
    cible = torch.randn(8, 1, generator=generateur)

    optimiseur = torch.optim.Adam(
        modele.parameters(),
        lr=config["entrainement"]["learning_rate"],
        weight_decay=config["entrainement"]["weight_decay"],
    )
    perte_initiale = F.mse_loss(modele(lot_a, lot_s, lot_a_present), cible).item()

    modele.train()
    for _ in range(300):
        optimiseur.zero_grad()
        perte = F.mse_loss(modele(lot_a, lot_s, lot_a_present), cible)
        perte.backward()
        optimiseur.step()

    assert perte.item() < perte_initiale * 0.05


def test_reproductibilite_meme_graine():
    """Deux constructions avec la même graine donnent les mêmes poids et sorties."""
    config = _config()
    modele_1 = construire_modele(config, fusion="retenue")
    modele_2 = construire_modele(config, fusion="retenue")
    modele_1.eval()
    modele_2.eval()

    for poids_1, poids_2 in zip(modele_1.parameters(), modele_2.parameters(), strict=True):
        assert torch.equal(poids_1, poids_2)

    generateur = torch.Generator().manual_seed(7)
    lot_a = torch.randn(5, config["modalites"]["A"]["entrees"], generator=generateur)
    lot_s = torch.rand(5, config["modalites"]["B"]["entrees"], generator=generateur)
    lot_a_present = torch.ones(5, 1)
    assert torch.equal(
        modele_1(lot_a, lot_s, lot_a_present),
        modele_2(lot_a, lot_s, lot_a_present),
    )

    modele_autre = construire_modele(config, fusion="retenue", graine=43)
    assert any(
        not torch.equal(poids_1, poids_autre)
        for poids_1, poids_autre in zip(
            modele_1.parameters(), modele_autre.parameters(), strict=True
        )
    )
