"""Tests XAI (Tâche 5E) sur données synthétiques, sans torch ni données."""

import numpy as np

from src.evaluation.xai import (
    choisir_attribut_aleatoire,
    courbes_fidelite,
    explication_a_change,
    ordre_aleatoire_different,
    shapley_modalites,
    shapley_par_regime,
    spearman_rangs,
)


def test_shapley_modalites_deux_modalites_exact():
    empty = np.zeros(4)
    only_a = np.array([1.0, 1.0, 1.0, 1.0])
    only_b = np.array([2.0, 2.0, 2.0, 2.0])
    both = np.array([4.0, 4.0, 4.0, 4.0])
    valeurs = shapley_modalites(empty, only_a, only_b, both)
    assert np.allclose(valeurs["A"], 1.5)
    assert np.allclose(valeurs["B"], 2.5)


def test_shapley_efficacite_somme_egale_ecart_total():
    rng = np.random.default_rng(0)
    vide = rng.normal(4.2, 0.1, 15)
    a = vide + rng.normal(0, 0.05, 15)
    b = vide + rng.normal(0, 0.05, 15)
    both = vide + rng.normal(0, 0.05, 15)
    valeurs = shapley_modalites(vide, a, b, both)
    assert np.allclose(valeurs["A"] + valeurs["B"], both - vide)


def test_shapley_par_regime_regime_vide_sans_nombre_fabrique():
    shapley = {"A": np.array([0.1, -0.2]), "B": np.array([0.01, 0.02])}
    par_regime = shapley_par_regime(
        shapley, [3.9, 4.0], [4.1, 4.3], ["bas", "moyen", "haut"]
    )
    assert par_regime["bas"]["n"] == 2
    assert par_regime["haut"]["n"] == 0
    assert par_regime["haut"]["A_moyen"] is None


def test_sanity_spearman_moins_un_signifie_changement():
    entraine = {"a": 0.08, "b": 0.01, "c": 0.001}
    aleatoire = {"a": 0.001, "b": 0.01, "c": 0.08}
    spearman = spearman_rangs(entraine, aleatoire)
    assert spearman == -1.0
    # Régression : l'ancien booléen abs(spearman) < 0.8 donnait False ici.
    assert explication_a_change(spearman, ["a", "b", "c"], ["c", "b", "a"])


def test_sanity_meme_explication_pas_de_changement():
    importance = {"a": 0.08, "b": 0.01, "c": 0.001}
    spearman = spearman_rangs(importance, dict(importance))
    assert spearman == 1.0
    assert not explication_a_change(spearman, ["a", "b", "c"], ["a", "b", "c"])


def test_sanity_ordre_different_signifie_changement():
    # Même si |spearman| est élevé, un ordre différent = explication changée.
    assert explication_a_change(0.9, ["a", "b", "c"], ["a", "c", "b"])
    assert explication_a_change(float("nan"), ["a", "b"], ["a", "b"])


def test_attribut_aleatoire_vraiment_aleatoire_et_graine():
    noms = ["a", "b", "c", "d"]
    tirages = {choisir_attribut_aleatoire(noms, "a", graine) for graine in range(50)}
    # Pas seulement « la colonne suivante » : plusieurs attributs possibles,
    # jamais l'attribut exclu, et reproductible à graine fixée.
    assert len(tirages) > 1
    assert "a" not in tirages
    assert choisir_attribut_aleatoire(noms, "a", 42) == choisir_attribut_aleatoire(
        noms, "a", 42
    )


def test_courbes_fidelite_importance_mieux_que_aleatoire():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    y = 2.0 * x[:, 0] + 0.5 * x[:, 1]

    def predire(v):
        return 2.0 * v[:, 0] + 0.5 * v[:, 1]

    courbes = courbes_fidelite(predire, x, y, [0, 1, 2], [2, 1, 0])
    suppression = courbes["suppression_importance"]["rmse_par_etape"]
    assert len(suppression) == 4
    assert suppression[0] < 1e-9  # rien d'occlus : prédiction exacte
    # Supprimer dans l'ordre d'importance dégrade plus vite (aire plus
    # grande) ; insérer dans cet ordre récupère plus vite (aire plus faible).
    assert (
        courbes["suppression_importance"]["aire_rmse"]
        > courbes["suppression_aleatoire"]["aire_rmse"]
    )
    assert (
        courbes["insertion_importance"]["aire_rmse"]
        < courbes["insertion_aleatoire"]["aire_rmse"]
    )
    # Suppression totale = insertion nulle, et réciproquement.
    assert np.isclose(
        courbes["suppression_importance"]["rmse_par_etape"][-1],
        courbes["insertion_importance"]["rmse_par_etape"][0],
    )
    assert np.isclose(
        courbes["insertion_importance"]["rmse_par_etape"][-1],
        courbes["suppression_importance"]["rmse_par_etape"][0],
    )


def test_ordre_aleatoire_different_de_l_importance():
    for graine in range(20):
        ordre = ordre_aleatoire_different(3, [0, 1, 2], graine)
        assert sorted(ordre) == [0, 1, 2]
        assert ordre != [0, 1, 2]
    assert ordre_aleatoire_different(3, [0, 1, 2], 42) == ordre_aleatoire_different(
        3, [0, 1, 2], 42
    )
