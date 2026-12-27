"""Régression du bug de centrage de B (cible centrée sans décalage rajouté).

B est entraînée sur ``y - moyenne(y_image)`` : toute prédiction B utilisée
par la fusion retenue, l'évaluation officielle ou Shapley doit rajouter
``decalage_b``. Données synthétiques uniquement ; la partie résolution du
décalage est testable sans torch, le reste est sauté sans torch.
"""

import json

import numpy as np
import pytest

from src.evaluation.predictions import resoudre_decalage_b


def _config(beta=0.5, decalage_b=None):
    retenue = {"beta": beta}
    if decalage_b is not None:
        retenue["decalage_b"] = decalage_b
    return {
        "modalites": {
            "A": {"entrees": 3, "cache": 32, "dropout": 0.0},
            "B": {"entrees": 1, "cache": 8, "seuil_vv_db": -15.0},
        },
        "tetes": {"A": {"entree": 32, "sortie": 1}, "B": {"entree": 8, "sortie": 1}},
        "fusion": {
            "active": "retenue",
            "retenue": retenue,
            "tardive": {"beta": 0.0, "s_ref": 0.0},
            "concatenation": {"entree": 41, "sortie": 1},
        },
        "entrainement": {
            "graine": 42,
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "gradient_clip": 1.0,
        },
        "entrainement_b": {"epoques": 50},
    }


# --- Résolution du décalage (pure, sans torch) ---


def test_resoudre_decalage_priorites():
    assert resoudre_decalage_b(decalage_explicite=4.2) == (4.2, "explicite")
    assert resoudre_decalage_b(etat={"decalage_b": 4.1}) == (4.1, "checkpoint")
    assert resoudre_decalage_b(
        metadonnees={"moyenne_cible_b": 4.0}, etat={"decalage_b": 4.1}
    ) == (4.0, "metadonnees_checkpoint")
    config = {"fusion": {"retenue": {"decalage_b": 3.9}}}
    assert resoudre_decalage_b(config=config) == (3.9, "config")
    assert resoudre_decalage_b(rapport={"decalage_b": 3.8}) == (
        3.8,
        "rapport_unimodal_b",
    )
    assert resoudre_decalage_b(moyenne_derivee=3.7) == (
        3.7,
        "moyenne_jours_image_train",
    )


def test_resoudre_decalage_ancien_checkpoint_sans_source_erreur():
    # Ancien checkpoint : pas de clé decalage_b, aucune autre source.
    # On doit échouer explicitement, jamais retomber sur 0 en silence.
    with pytest.raises(ValueError, match="decalage_b"):
        resoudre_decalage_b(etat={"tete.couche.bias": 0.0})


def test_arithmetique_fusion_avec_et_sans_decalage():
    y_a, y_b_brut, decalage, beta = 4.10, 0.05, 4.20, 0.5
    corrige = y_a + beta * ((y_b_brut + decalage) - y_a)
    bugue = y_a + beta * (y_b_brut - y_a)
    assert np.isclose(corrige, 4.175)
    # Le bug déplaçait la prédiction d'environ beta * decalage.
    assert np.isclose(corrige - bugue, beta * decalage)


# --- Modèles (torch requis) ---


def test_unimodal_b_forward_en_metres_et_persiste():
    torch = pytest.importorskip("torch")
    from src.training.unimodal_b import ModeleUnimodalB, charger_modele_b

    config = _config()
    modele = ModeleUnimodalB(config, decalage_b=4.2)
    modele.eval()
    s = torch.rand(5, 1)
    with torch.no_grad():
        assert torch.allclose(modele(s), modele.predire_brut(s) + 4.2)
    assert "decalage_b" in modele.state_dict()


def test_charger_modele_b_ancien_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from src.training.unimodal_b import ModeleUnimodalB, charger_modele_b

    config = _config()
    ancien = ModeleUnimodalB(config, decalage_b=4.2).state_dict()
    del ancien["decalage_b"]  # format d'avant le correctif
    chemin = tmp_path / "unimodal_b_seed42.pt"
    torch.save(ancien, chemin)
    with pytest.raises(ValueError, match="decalage_b"):
        charger_modele_b(config, chemin)
    modele = charger_modele_b(config, chemin, decalage_b=4.2)
    assert float(modele.decalage_b) == pytest.approx(4.2)


def test_fusion_retenue_predire_b_et_forward_corriges():
    torch = pytest.importorskip("torch")
    from src.models.multimodal import construire_modele

    config = _config(beta=0.5)
    modele = construire_modele(config, fusion="retenue", graine=42, decalage_b=4.2)
    modele.eval()
    x_a = torch.randn(6, 3)
    s = torch.rand(6, 1)
    with torch.no_grad():
        y_a = modele.predire_a(x_a)
        y_b = modele.predire_b(s)
        # y_b en mètres (autour du décalage), pas centré autour de 0.
        assert torch.allclose(y_b - 4.2, modele.tete_b(modele.encodeur_b(s)))
        attendu = y_a + 0.5 * (y_b - y_a)
        assert torch.allclose(modele(x_a, s, torch.ones(6, 1)), attendu)
        # a = 0 : repli exact sur A, décalage sans effet.
        assert torch.allclose(modele(x_a, s, torch.zeros(6, 1)), y_a)
    assert float(modele.state_dict()["decalage_b"]) == pytest.approx(4.2)


def test_concatenation_ignore_le_decalage_config():
    torch = pytest.importorskip("torch")
    from src.models.multimodal import construire_modele

    # La concaténation est entraînée sur cible non centrée : même si la
    # config retenue porte un décalage, elle ne doit pas l'appliquer.
    config = _config(decalage_b=4.2)
    modele = construire_modele(config, fusion="concatenation", graine=42)
    assert float(modele.decalage_b) == 0.0


def test_entrainement_b_et_loo_predictions_en_metres():
    torch = pytest.importorskip("torch")
    from src.training.fusion_retenue import _entrainer_b_sur_train_image
    from src.training.unimodal_b import _leave_one_out

    config = _config()
    rng = np.random.default_rng(0)
    s = torch.tensor(rng.uniform(0, 1, (15, 1)), dtype=torch.float32)
    y = torch.tensor(4.2 + 0.1 * rng.normal(size=(15, 1)), dtype=torch.float32)
    modele_b = _entrainer_b_sur_train_image(s, y, 42, config)
    assert float(modele_b.decalage_b) == pytest.approx(float(y.mean()), abs=1e-6)
    with torch.no_grad():
        predictions = modele_b(s).numpy().ravel()
    # Autour de 4,2 m, surtout pas autour de 0 (signature du bug).
    assert abs(predictions.mean() - 4.2) < 0.5
    loo = _leave_one_out(s, y, 42, config)
    assert abs(loo.mean() - 4.2) < 0.5


def test_charger_fusion_retenue_ancien_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from src.evaluation.predictions import _charger_fusion_retenue
    from src.models.multimodal import construire_modele

    config = _config(beta=0.5)
    dossier_modeles = tmp_path / "models"
    dossier_modeles.mkdir()
    ancien = construire_modele(
        config, fusion="retenue", graine=42, decalage_b=4.2
    ).state_dict()
    del ancien["decalage_b"]
    chemin = dossier_modeles / "fusion_retenue_seed42.pt"
    torch.save(ancien, chemin)

    # 1) Décalage explicite.
    modele = _charger_fusion_retenue(config, 42, chemin, decalage_b=4.2)
    assert float(modele.decalage_b) == pytest.approx(4.2)
    assert modele.source_decalage_b == "explicite"

    # 2) Décalage dérivé du rapport unimodal_b.json voisin.
    dossier_reports = tmp_path / "reports"
    dossier_reports.mkdir()
    (dossier_reports / "unimodal_b.json").write_text(
        json.dumps({"decalage_b": 4.15}), encoding="utf-8"
    )
    modele = _charger_fusion_retenue(config, 42, chemin)
    assert float(modele.decalage_b) == pytest.approx(4.15)
    assert modele.source_decalage_b == "rapport_unimodal_b"

    # 3) Nouveau checkpoint : décalage porté par le state_dict.
    nouveau = construire_modele(
        config, fusion="retenue", graine=42, decalage_b=4.3
    ).state_dict()
    torch.save(nouveau, chemin)
    modele = _charger_fusion_retenue(config, 42, chemin)
    assert float(modele.decalage_b) == pytest.approx(4.3)
    assert modele.source_decalage_b == "checkpoint"
