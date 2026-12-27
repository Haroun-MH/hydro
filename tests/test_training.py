"""Tests de la boucle d'entraînement et des métriques (T4.3a).

Sans réseau, sur des petits échantillons synthétiques, une seule époque.
Les paramètres de l'entraînement sont ceux de configs/model.yaml,
avec époques réduites à 1 pour le petit échantillon.
"""
import json
from pathlib import Path

import pytest
import torch
import yaml

from src.evaluation.evaluation import metriques
from src.training.entrainement import appliquer_bruit_a, entrainer
from src.training.fusion_retenue import calibrer_beta

RACINE = Path(__file__).resolve().parents[1]


def _parametres():
    """Charge configs/model.yaml et adapte l'échantillon (1 époque)."""
    with (RACINE / "configs" / "model.yaml").open("r", encoding="utf-8") as fichier:
        config = yaml.safe_load(fichier)
    parametres = dict(config["entrainement"])
    parametres["epoques"] = 1
    parametres["taille_lot"] = 4
    return parametres


def test_entrainement_boucle_tourne():
    torch.manual_seed(0)
    X_train = torch.randn(8, 3)
    y_train = torch.randn(8, 1)
    X_val = torch.randn(4, 3)
    y_val = torch.randn(4, 1)
    modele = torch.nn.Linear(3, 1)
    modele, historique, meilleur_epoch = entrainer(
        modele,
        (X_train, y_train),
        (X_val, y_val),
        _parametres(),
    )
    assert len(historique) == 1
    assert meilleur_epoch == 1
    assert set(historique[0]) == {
        "epoch",
        "perte",
        "rmse",
        "duree_s",
        "memoire_rss_mb",
}

def test_graine_deterministe():
    X_train = torch.randn(8, 3)
    y_train = torch.randn(8, 1)
    X_val = torch.randn(4, 3)
    y_val = torch.randn(4, 1)
    parametres = _parametres()

    torch.manual_seed(0)
    modele_1 = torch.nn.Linear(3, 1)
    torch.manual_seed(0)
    modele_2 = torch.nn.Linear(3, 1)

    modele_1, _, _ = entrainer(
        modele_1, (X_train, y_train), (X_val, y_val), parametres
    )
    modele_2, _, _ = entrainer(
        modele_2, (X_train, y_train), (X_val, y_val), parametres
    )

    for p1, p2 in zip(modele_1.parameters(), modele_2.parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_metriques_correctes():
    pred = torch.tensor([[1.0], [2.0]])
    cible = torch.tensor([[1.0], [3.0]])
    resultat = metriques(pred, cible)
    assert resultat["rmse"] == pytest.approx(0.7071067811865476)
    assert resultat["mae"] == pytest.approx(0.5)


def test_baselines_json_par_split():
    params = yaml.safe_load(
        (RACINE / "configs" / "params.yaml").read_text(encoding="utf-8")
    )
    chemin = RACINE / params["sorties"]["baselines_simples"]
    data = json.loads(chemin.read_text(encoding="utf-8"))

    attendu_n = {"train": 4595, "validation": 1096, "test": 687}
    assert len(data["baselines"]) == 3
    for baseline in data["baselines"]:
        assert set(baseline["splits"]) == set(attendu_n)
        for nom, n in attendu_n.items():
            assert baseline["splits"][nom]["n"] == n
            assert baseline["splits"][nom]["rmse"] > 0
        rmses = {round(baseline["splits"][s]["rmse"], 6) for s in attendu_n}
        assert len(rmses) > 1, "RMSE identiques entre splits : suspect"


def test_calibrer_beta_bornes():
    # Cas exact beta = 0.5
    beta, beta_libre = calibrer_beta([1.5, 2.5], [1.0, 2.0], [2.0, 3.0])
    assert beta == pytest.approx(0.5)
    assert beta_libre == pytest.approx(0.5)
    # Cas où B est pire et tire dans le mauvais sens -> borné à 0.0
    beta, beta_libre = calibrer_beta([1.0, 2.0], [1.0, 2.0], [5.0, 6.0])
    assert beta == 0.0
    assert beta_libre == pytest.approx(0.0)
    # Cas dégénéré où y_B == y_A
    assert calibrer_beta([1.0], [2.0], [2.0]) == (0.0, 0.0)


def test_config_modele_protocole_complet():
    """Les hyper-paramètres du protocole (tag task5) restent dans model.yaml."""
    config = yaml.safe_load(
        (RACINE / "configs" / "model.yaml").read_text(encoding="utf-8")
    )
    entrainement = config["entrainement"]
    for cle in (
        "learning_rate_encodeur",
        "epoques_gel_encodeurs",
        "planificateur_lr",
        "precision_mixte",
        "modality_dropout",
        "poids_perte_auxiliaire",
    ):
        assert cle in entrainement, f"entrainement.{cle} manquant"
    assert entrainement["bruit_normalise"] == pytest.approx(0.01)
    assert config["entrainement_lineaire"]["learning_rate"] == pytest.approx(0.01)
    assert "patience" in config["entrainement_lineaire"]


def test_augmentation_retiree_chaque_epoque():
    """Le bruit tensoriel est seedé par époque : différent, mais reproductible."""
    x = torch.zeros(4, 5)
    bruit_epoque_1 = appliquer_bruit_a(
        x, 0.5, torch.Generator().manual_seed(42 + 1 * 10007)
    )
    bruit_epoque_1_bis = appliquer_bruit_a(
        x, 0.5, torch.Generator().manual_seed(42 + 1 * 10007)
    )
    bruit_epoque_2 = appliquer_bruit_a(
        x, 0.5, torch.Generator().manual_seed(42 + 2 * 10007)
    )
    assert torch.equal(bruit_epoque_1, bruit_epoque_1_bis)
    assert not torch.equal(bruit_epoque_1, bruit_epoque_2)
    # Seules les 3 colonnes de A sont bruitées ; s et a restent intacts.
    assert torch.equal(bruit_epoque_1[:, 3:], torch.zeros(4, 2))
    assert torch.equal(x, torch.zeros(4, 5))


class _DatasetSynthetique(torch.utils.data.Dataset):
    """Échantillons dict au format MultimodalDataset, avec suivi d'époque."""

    def __init__(self, n):
        self.n = n
        self.epoques_vues = []

    def definir_epoque(self, epoque, graine=None):
        self.epoques_vues.append(epoque)
        return self

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return {
            "modalites": {
                "A": torch.full((3,), float(index)),
                "B": torch.zeros(1),
            },
            "masque": {"A": torch.ones(1), "B": torch.zeros(1)},
            "cible": torch.tensor([float(index)]),
            "date": f"2019-01-{index + 1:02d}",
        }


class _ModeleMultimodalSynthetique(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encodeur_a = torch.nn.Linear(3, 1)

    def forward(self, x_a, s, a):
        return self.encodeur_a(x_a) + a * s


def test_entrainement_dataset_dataloader_collate():
    """Chemin Dataset : DataLoader + shuffle + collate_multimodal + époques."""
    parametres = _parametres()
    parametres["epoques"] = 2
    parametres["epoques_gel_encodeurs"] = 0
    train = _DatasetSynthetique(8)
    validation = _DatasetSynthetique(4)
    modele, historique, meilleur_epoch = entrainer(
        _ModeleMultimodalSynthetique(), train, validation, parametres
    )
    assert len(historique) == 2
    assert meilleur_epoch in (1, 2)
    # Le bruit est re-tiré par époque sur le train, jamais sur la validation.
    assert train.epoques_vues == [1, 2]
    assert validation.epoques_vues == [None]
