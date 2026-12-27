
"""Tests unitaires des modèles multimodaux (T4.1), sans données réelles.

Six tests : dimensions, batch réel, modalité image manquante,
beta nul, sur-apprentissage et reproductibilité.
"""

import copy
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.data.dataset import MultimodalDataset, collate_multimodal
from src.models.multimodal import (
    charger_config_modele,
    compter_parametres,
    construire_modele,
)
from tests.test_dataset import _creer_dataset

RACINE = Path(__file__).resolve().parents[1]
CHEMIN_CONFIG = RACINE / "configs" / "model.yaml"


def _config() -> dict:
    return copy.deepcopy(charger_config_modele(CHEMIN_CONFIG))


def test_dimensions_et_nombre_de_parametres():
    """Vérifie les dimensions et le nombre de paramètres des modèles."""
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
        assert modele.encodeur_a(lot_a).shape == (
            8, config["modalites"]["A"]["cache"]
        )
        assert modele.encodeur_b(lot_s).shape == (
            8, config["modalites"]["B"]["cache"]
        )

    modele = construire_modele(config, fusion="retenue")

    assert compter_parametres(modele.encodeur_a) == 1184
    assert compter_parametres(modele.tete_a) == 33
    assert compter_parametres(modele.encodeur_a) + compter_parametres(
        modele.tete_a
    ) == 1217

    assert compter_parametres(modele.encodeur_b) == 16
    assert compter_parametres(modele.tete_b) == 9
    assert compter_parametres(modele.encodeur_b) + compter_parametres(
        modele.tete_b
    ) == 25


def test_dimensions_avec_vrai_batch_dataloader(tmp_path):
    """Vérifie les dimensions avec un batch réel d'un dataset synthétique."""
    _, _, table_path, index_path, params_path, model_path, stats_path = _creer_dataset(
        tmp_path
    )
    dataset = MultimodalDataset(
        split="train",
        table_path=table_path,
        index_path=index_path,
        params_path=params_path,
        model_config_path=model_path,
        normalization_path=stats_path,
    )
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        collate_fn=collate_multimodal,
    )
    batch = next(iter(loader))

    lot_a = batch["modalites"]["A"]
    lot_b = batch["modalites"]["B"]
    masque_b = batch["masque"]["B"]
    cible = batch["cible"]

    assert lot_a.shape == (8, 3)
    assert lot_b.shape == (8, 1)
    assert masque_b.shape == (8, 1)
    assert cible.shape == (8, 1)

    for nom_fusion in ("concatenation", "tardive", "retenue"):
        modele = construire_modele(_config(), fusion=nom_fusion)
        modele.eval()

        sortie = modele(lot_a, lot_b, masque_b)

        assert sortie.shape == cible.shape
        assert torch.isfinite(sortie).all()


def test_modalite_image_manquante_ignore_beta():
    """Avec a = 0, la fusion retombe exactement sur le modèle A."""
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
    attendu = (
        y_a
        + a_presente * config["fusion"]["retenue"]["beta"] * (y_b - y_a)
    )
    y_presente = modele(lot_a, lot_s, a_presente)

    assert torch.allclose(y_presente, attendu)

    # La concaténation doit ignorer B lorsque l'image est absente.
    modele_concat = construire_modele(config, fusion="concatenation")
    modele_concat.eval()

    s_1 = torch.zeros(8, 1)
    s_2 = torch.ones(8, 1)

    sortie_1 = modele_concat(lot_a, s_1, a_absente)
    sortie_2 = modele_concat(lot_a, s_2, a_absente)

    assert torch.allclose(sortie_1, sortie_2)


def test_beta_zero_retourne_exactement_modele_a():
    """Avec beta = 0, la fusion retenue retourne exactement la prédiction A."""
    config = _config()
    config["fusion"]["retenue"]["beta"] = 0.0

    modele = construire_modele(config, fusion="retenue")
    modele.eval()

    lot_a = torch.randn(8, 3)
    lot_s = torch.rand(8, 1)
    masque = torch.ones(8, 1)

    y_a = modele.predire_a(lot_a)
    y_fusion = modele(lot_a, lot_s, masque)

    assert torch.allclose(y_fusion, y_a)


def test_sur_apprentissage_petit_lot():
    """Vérifie que le modèle réduit fortement la perte sur un petit lot."""
    config = _config()
    modele = construire_modele(config, fusion="retenue")
    modele.eval()

    generateur = torch.Generator().manual_seed(
        config["entrainement"]["graine"]
    )
    lot_a = torch.randn(
        8, config["modalites"]["A"]["entrees"], generator=generateur
    )
    lot_s = torch.rand(
        8, config["modalites"]["B"]["entrees"], generator=generateur
    )
    lot_a_present = torch.ones(8, 1)
    cible = torch.randn(8, 1, generator=generateur)

    optimiseur = torch.optim.Adam(
        modele.parameters(),
        lr=config["entrainement"]["learning_rate"],
        weight_decay=config["entrainement"]["weight_decay"],
    )

    perte_initiale = F.mse_loss(
        modele(lot_a, lot_s, lot_a_present), cible
    ).item()

    modele.train()

    for _ in range(100):
        optimiseur.zero_grad()
        perte = F.mse_loss(modele(lot_a, lot_s, lot_a_present), cible)
        perte.backward()
        optimiseur.step()

    assert perte.item() < perte_initiale * 0.20


def test_reproductibilite_meme_graine():
    """Vérifie la reproductibilité avec une même graine."""
    config = _config()

    def entrainer_une_fois():
        modele = construire_modele(config, fusion="retenue", graine=42)
        modele.train()

        generateur = torch.Generator().manual_seed(7)
        lot_a = torch.randn(5, 3, generator=generateur)
        lot_s = torch.rand(5, 1, generator=generateur)
        masque = torch.ones(5, 1)
        cible = torch.randn(5, 1, generator=generateur)

        optimiseur = torch.optim.Adam(modele.parameters(), lr=0.001)

        for _ in range(10):
            optimiseur.zero_grad()
            perte = F.mse_loss(modele(lot_a, lot_s, masque), cible)
            perte.backward()
            optimiseur.step()

        return [p.detach().clone() for p in modele.parameters()]

    poids_run_1 = entrainer_une_fois()
    poids_run_2 = entrainer_une_fois()

    for p1, p2 in zip(poids_run_1, poids_run_2, strict=True):
        assert torch.equal(p1, p2)

    modele_1 = construire_modele(config, fusion="retenue")
    modele_2 = construire_modele(config, fusion="retenue")
    modele_1.eval()
    modele_2.eval()

    for poids_1, poids_2 in zip(
        modele_1.parameters(), modele_2.parameters(), strict=True
    ):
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
            modele_1.parameters(),
            modele_autre.parameters(),
            strict=True,
        )
    )


def test_fumee_multimodal_forward_backward_modalite_manquante():
    """Fumée CI : forward + backward du modèle multimodal, image manquante.

    Contrairement à un simple nn.Linear, ce test exerce les encodeurs A/B,
    la fusion retenue et le repli exact a = 0 sur le modèle A.
    """
    config = _config()
    config["fusion"]["retenue"]["beta"] = 0.5
    modele = construire_modele(config, fusion="retenue")
    modele.train()

    generateur = torch.Generator().manual_seed(42)
    lot_a = torch.randn(8, 3, generator=generateur)
    lot_s = torch.rand(8, 1, generator=generateur)
    # Moitié des jours sans image (a = 0), moitié avec (a = 1).
    masque_b = torch.tensor([[0.0], [1.0]] * 4)
    cible = torch.randn(8, 1, generator=generateur)

    sortie = modele(lot_a, lot_s, masque_b)
    assert sortie.shape == cible.shape
    assert torch.isfinite(sortie).all()
    # Repli exact sur A quand l'image manque, malgré beta != 0.
    assert torch.allclose(sortie[masque_b.squeeze(1) == 0],
                          modele.predire_a(lot_a)[masque_b.squeeze(1) == 0])

    perte = F.mse_loss(sortie, cible)
    perte.backward()
    gradients = [p.grad for p in modele.parameters() if p.requires_grad]
    assert gradients and all(g is not None for g in gradients)
    assert all(torch.isfinite(g).all() for g in gradients)
