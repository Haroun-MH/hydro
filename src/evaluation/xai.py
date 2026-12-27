# ruff: noqa: E501
"""Explicabilité de la Tâche 5, Partie E.

Shapley exact à 2 modalités sur les jours image du train (y_B inclut le
décalage de centrage, voir ``predire_b``), importance par permutation sur A,
fidélité par courbes de suppression/insertion, sanity check par
randomisation des poids et galerie du test avec l'état de chaque modalité.
Les helpers purs (numpy) sont testables sans torch.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

try:
    import torch
except ImportError:  # helpers purs testables sans torch installé
    torch = None

COLONNES_A_DEFAUT = [
    "ablon_level_today_m",
    "upstream_flow_today_m3s",
    "orly_rain_previous_period_mm",
]


def _colonnes_a():
    try:
        from src.data.dataset import COLONNES_A

        return list(COLONNES_A)
    except ImportError:
        return list(COLONNES_A_DEFAUT)


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def shapley_modalites(prediction_vide, prediction_a, prediction_b, prediction_both):
    """Valeurs de Shapley exactes pour deux modalités."""
    p_empty = np.asarray(prediction_vide, dtype=float).ravel()
    p_a = np.asarray(prediction_a, dtype=float).ravel()
    p_b = np.asarray(prediction_b, dtype=float).ravel()
    p_both = np.asarray(prediction_both, dtype=float).ravel()
    if not (len(p_empty) == len(p_a) == len(p_b) == len(p_both)):
        raise ValueError("Tous les vecteurs de Shapley doivent avoir la même longueur.")
    phi_a = 0.5 * ((p_a - p_empty) + (p_both - p_b))
    phi_b = 0.5 * ((p_b - p_empty) + (p_both - p_a))
    return {"A": phi_a, "B": phi_b}


def shapley_par_regime(shapley, y, seuils, noms):
    """Shapley moyen (et moyen absolu) par régime de niveau.

    Un régime sans exemple donne ``n=0`` et des valeurs ``None`` : on ne
    fabrique pas de nombre là où les jours image ne couvrent pas le régime.
    """
    y = np.asarray(y, dtype=float).ravel()
    seuils = np.asarray(seuils, dtype=float).ravel()
    if len(noms) != len(seuils) + 1:
        raise ValueError("Il faut un nom de régime de plus que de seuils.")
    indices = np.digitize(y, seuils)
    resultat = {}
    for rang, nom in enumerate(noms):
        masque = indices == rang
        n = int(masque.sum())
        if n == 0:
            resultat[nom] = {
                "n": 0,
                "A_moyen": None,
                "B_moyen": None,
                "A_moyen_absolu": None,
                "B_moyen_absolu": None,
            }
            continue
        resultat[nom] = {
            "n": n,
            "A_moyen": float(np.mean(shapley["A"][masque])),
            "B_moyen": float(np.mean(shapley["B"][masque])),
            "A_moyen_absolu": float(np.mean(np.abs(shapley["A"][masque]))),
            "B_moyen_absolu": float(np.mean(np.abs(shapley["B"][masque]))),
        }
    return resultat


def rangs_par_attribut(importance):
    """Rang de chaque attribut (0 = plus important), égalités départagées
    par l'ordre d'insertion pour rester déterministe."""
    ordre = sorted(importance, key=lambda nom: -importance[nom])
    return {nom: rang for rang, nom in enumerate(ordre)}, ordre


def _rangs_moyens(valeurs):
    """Rangs moyens (gestion des égalités) pour Spearman."""
    valeurs = np.asarray(valeurs, dtype=float)
    ordre = np.argsort(valeurs, kind="stable")
    rangs = np.empty(len(valeurs), dtype=float)
    rangs[ordre] = np.arange(len(valeurs), dtype=float)
    # Égalités : rang moyen du groupe.
    for valeur in np.unique(valeurs):
        masque = valeurs == valeur
        if masque.sum() > 1:
            rangs[masque] = rangs[masque].mean()
    return rangs


def spearman_rangs(importance_1, importance_2):
    """Spearman entre deux dicts d'importance (mêmes attributs).

    Calculé sur les rangs par attribut : +1 = même ordre, -1 = ordre
    exactement inverse. ``nan`` si une importance est constante.
    """
    noms = list(importance_1)
    if set(noms) != set(importance_2) or len(noms) < 2:
        raise ValueError("Il faut les mêmes attributs (>= 2) des deux côtés.")
    r1 = _rangs_moyens([importance_1[nom] for nom in noms])
    r2 = _rangs_moyens([importance_2[nom] for nom in noms])
    if np.std(r1) == 0 or np.std(r2) == 0:
        return float("nan")
    return float(np.corrcoef(r1, r2)[0, 1])


def explication_a_change(spearman, ordre_entraine, ordre_aleatoire, seuil=0.8):
    """L'explication a-t-elle changé après randomisation des poids ?

    Oui si la corrélation des rangs est faible en valeur absolue
    (``|spearman| < seuil``), si l'ordre des attributs diffère, ou si
    Spearman est indéfini (importance constante). En particulier
    ``spearman = -1`` (ordre inversé) signifie que l'explication a changé :
    c'est le comportement attendu d'une explication fidèle au modèle.
    """
    if list(ordre_entraine) != list(ordre_aleatoire):
        return True
    if spearman is None or not np.isfinite(spearman):
        return True
    return bool(abs(float(spearman)) < float(seuil))


def choisir_attribut_aleatoire(noms, attribut_exclu, graine):
    """Attribut tiré uniformément (graine fixée) parmi les autres attributs.

    Vraiment aléatoire : ce n'est plus « la colonne suivante » déterministe.
    """
    candidats = [nom for nom in noms if nom != attribut_exclu]
    if not candidats:
        raise ValueError("Aucun attribut candidat hors attribut exclu.")
    rng = np.random.default_rng(graine)
    return candidats[int(rng.integers(len(candidats)))]


def ordre_aleatoire_different(n, ordre_reference, graine):
    """Permutation aléatoire graine-fixée, différente de l'ordre de référence
    (sinon la courbe « aléatoire » peut coïncider avec celle d'importance)."""
    if n < 2:
        return list(range(n))
    rng = np.random.default_rng(graine)
    for _ in range(100):
        ordre = [int(i) for i in rng.permutation(n)]
        if ordre != list(ordre_reference):
            return ordre
    return list(reversed(ordre_reference))


def _rmse(y, prediction):
    erreur = np.asarray(prediction, dtype=float).ravel() - np.asarray(y, dtype=float).ravel()
    return float(np.sqrt(np.mean(erreur**2)))


def courbes_fidelite(predire, x, y, ordre_importance, ordre_aleatoire, valeur_occlusion=0.0):
    """Courbes de suppression (deletion) et d'insertion progressives.

    ``predire`` prend un tableau numpy (n, p) et renvoie les prédictions.
    Suppression : on occlut les attributs un à un dans l'ordre donné
    (k = 0..p attributs occlus) ; insertion : on part de tout occlus et on
    restaure un à un. Chaque courbe est calculée pour l'ordre d'importance
    décroissante et pour un ordre aléatoire graine-fixé. Résumé : aire sous
    la courbe RMSE normalisée par p (``aire_rmse``) et écart final-initial.
    Une explication fidèle donne une suppression qui dégrade vite (aire
    élevée) et une insertion qui récupère vite (aire faible), mieux que
    l'ordre aléatoire.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("x doit être un tableau 2D (n, p).")
    p = x.shape[1]
    for ordre in (ordre_importance, ordre_aleatoire):
        if sorted(ordre) != list(range(p)):
            raise ValueError("Chaque ordre doit être une permutation des colonnes.")

    def courbe(ordre, mode):
        valeurs = []
        for k in range(p + 1):
            x_modifie = x.copy()
            if mode == "suppression":
                occlus = ordre[:k]
            else:  # insertion : seuls les k premiers sont restaurés
                occlus = ordre[k:]
            if occlus:
                x_modifie[:, occlus] = valeur_occlusion
            valeurs.append(_rmse(y, predire(x_modifie)))
        return valeurs

    resultat = {}
    for nom_ordre, ordre in (
        ("importance", list(ordre_importance)),
        ("aleatoire", list(ordre_aleatoire)),
    ):
        for mode in ("suppression", "insertion"):
            valeurs = courbe(ordre, mode)
            resultat[f"{mode}_{nom_ordre}"] = {
                "rmse_par_etape": valeurs,
                "aire_rmse": float(np.sum((np.asarray(valeurs[:-1]) + np.asarray(valeurs[1:])) / 2) / p) if p else valeurs[0],
                "delta_final_initial": float(valeurs[-1] - valeurs[0]),
            }
    resultat["ordre_importance"] = [int(i) for i in ordre_importance]
    resultat["ordre_aleatoire"] = [int(i) for i in ordre_aleatoire]
    return resultat


def importance_permutation(modele, x_a, y, graine=42):
    """RMSE de base puis permutation RMSE pour chaque variable A."""
    from src.evaluation.evaluation import metriques

    colonnes = _colonnes_a()
    rng = np.random.default_rng(graine)
    avec = modele(x_a)
    base = float(metriques(avec, y)["rmse"])
    importance = {}
    for indice, nom in enumerate(colonnes):
        x_permute = x_a.clone()
        ordre = rng.permutation(len(x_permute))
        x_permute[:, indice] = x_permute[ordre, indice]
        score = float(metriques(modele(x_permute), y)["rmse"])
        importance[nom] = score - base
    return base, importance


def construire_xai(params, params_path):
    from src.data.dataset import MultimodalDataset
    from src.evaluation.evaluation import metriques
    from src.evaluation.predictions import (
        _charger_fusion_retenue,
        _charger_unimodal_a,
        _extraire_observations,
    )
    from src.training.unimodal import ModeleUnimodalA

    colonnes = _colonnes_a()
    racine = Path(params_path).resolve().parents[1]
    model_config_path = racine / "configs" / "model.yaml"
    config = _charger_yaml(model_config_path)
    sorties = params["sorties"]

    dataset_train = MultimodalDataset(
        split="train",
        params_path=params_path,
        model_config_path=model_config_path,
        normalization_path=racine / "configs" / "normalization.json",
        table_path=racine / params["validation"]["decoupage"]["chemin_table_entrainement"],
        index_path=racine / sorties["fusion_index"],
    )
    dataset_test = MultimodalDataset(
        split="test",
        params_path=params_path,
        model_config_path=model_config_path,
        normalization_path=racine / "configs" / "normalization.json",
        table_path=racine / params["validation"]["decoupage"]["chemin_table_entrainement"],
        index_path=racine / sorties["fusion_index"],
    )
    train_obs = _extraire_observations(dataset_train)
    test_obs = _extraire_observations(dataset_test)

    dossiers_modeles = racine / "models"
    predictions_retenue = []
    predictions_a = []
    predictions_b = []
    importances_a = []
    base_rmse = []

    for graine in (42, 43, 44):
        modele_a = _charger_unimodal_a(
            config, dossiers_modeles / f"unimodal_a_seed{graine}.pt"
        )
        modele_retenue = _charger_fusion_retenue(
            config, graine, dossiers_modeles / f"fusion_retenue_seed{graine}.pt"
        )
        with torch.no_grad():
            predictions_a.append(modele_a(test_obs["x_a"]).numpy().ravel())
            predictions_retenue.append(
                modele_retenue(
                    test_obs["x_a"], test_obs["s"], test_obs["a"]
                ).numpy().ravel()
            )
            # Prédiction B seule (décalage inclus) : exposée dans la galerie
            # uniquement les jours où a = 1.
            predictions_b.append(modele_retenue.predire_b(test_obs["s"]).numpy().ravel())
        base, importance = importance_permutation(
            modele_a, test_obs["x_a"], test_obs["y"], graine=graine
        )
        base_rmse.append(base)
        importances_a.append(importance)

    mean_importance = {
        nom: float(np.mean([bloc[nom] for bloc in importances_a]))
        for nom in colonnes
    }

    # Shapley exact sur les 15 jours image du train. predire_b inclut le
    # décalage de centrage : y_b est en mètres, comparable à y_a et y_empty.
    images = dataset_train.donnees["a"].to_numpy() == 1
    x_a_img = train_obs["x_a"][torch.from_numpy(images)]
    s_img = train_obs["s"][torch.from_numpy(images)]
    y_img = train_obs["y"][torch.from_numpy(images)]
    modele_retenue = _charger_fusion_retenue(
        config, 42, dossiers_modeles / "fusion_retenue_seed42.pt"
    )
    with torch.no_grad():
        y_a = modele_retenue.predire_a(x_a_img).numpy().ravel()
        y_b = modele_retenue.predire_b(s_img).numpy().ravel()
        y_both = modele_retenue(x_a_img, s_img, torch.ones_like(s_img)).numpy().ravel()
        y_empty = np.full(len(y_a), float(y_img.numpy().ravel().mean()))
    shapley = shapley_modalites(y_empty, y_a, y_b, y_both)

    # Déclinaison par régime de niveau (seuils = quantiles du train, comme
    # l'évaluation rigoureuse si configurée, sinon terciles du train).
    evaluation = params.get("evaluation", {})
    quantiles = [float(q) for q in evaluation.get("regimes_quantiles", [1 / 3, 2 / 3])]
    noms_regimes = list(evaluation.get("regimes_noms", ["bas", "moyen", "haut"]))
    seuils_regimes = [
        float(v)
        for v in np.quantile(train_obs["y"].numpy().ravel(), quantiles)
    ]
    shapley_regimes = shapley_par_regime(
        shapley, y_img.numpy().ravel(), seuils_regimes, noms_regimes
    )

    # Fidélité : occlusion du meilleur attribut vs attribut vraiment
    # aléatoire (graine fixée), plus courbes suppression/insertion.
    modele_a = _charger_unimodal_a(
        config, dossiers_modeles / "unimodal_a_seed42.pt"
    )
    meilleur = max(mean_importance, key=mean_importance.get)
    indice_meilleur = colonnes.index(meilleur)
    graine_aleatoire = 20251227
    attribut_aleatoire = choisir_attribut_aleatoire(
        colonnes, meilleur, graine_aleatoire
    )
    indice_aleatoire = colonnes.index(attribut_aleatoire)
    x_top = test_obs["x_a"].clone()
    x_top[:, indice_meilleur] = 0
    x_random = test_obs["x_a"].clone()
    x_random[:, indice_aleatoire] = 0
    rmse_base = float(metriques(modele_a(test_obs["x_a"]), test_obs["y"])["rmse"])
    rmse_top = float(metriques(modele_a(x_top), test_obs["y"])["rmse"])
    rmse_random = float(metriques(modele_a(x_random), test_obs["y"])["rmse"])

    _, ordre_importance_noms = rangs_par_attribut(mean_importance)
    ordre_importance = [colonnes.index(nom) for nom in ordre_importance_noms]
    ordre_aleatoire = ordre_aleatoire_different(
        len(colonnes), ordre_importance, graine_aleatoire
    )

    def predire_a_numpy(x_numpy):
        with torch.no_grad():
            return modele_a(
                torch.tensor(x_numpy, dtype=torch.float32)
            ).numpy().ravel()

    courbes = courbes_fidelite(
        predire_a_numpy,
        test_obs["x_a"].numpy(),
        test_obs["y"].numpy().ravel(),
        ordre_importance,
        ordre_aleatoire,
    )
    courbes["attributs_ordre_importance"] = ordre_importance_noms
    courbes["attributs_ordre_aleatoire"] = [colonnes[i] for i in ordre_aleatoire]
    courbes["graine_ordre_aleatoire"] = graine_aleatoire

    # Sanity check : comparaison des rangs d'attributs sur modèle entraîné
    # et sur un modèle aléatoire de même architecture.
    torch.manual_seed(9876)
    modele_aleatoire = ModeleUnimodalA(config)
    _base_aleatoire, importance_aleatoire = importance_permutation(
        modele_aleatoire, test_obs["x_a"], test_obs["y"], graine=9876
    )
    rangs_entraine_dict, ordre_entraine_noms = rangs_par_attribut(mean_importance)
    rangs_aleatoires_dict, ordre_aleatoire_noms = rangs_par_attribut(
        importance_aleatoire
    )
    rangs_entraine = [colonnes.index(nom) for nom in ordre_entraine_noms]
    rangs_aleatoires = [colonnes.index(nom) for nom in ordre_aleatoire_noms]
    spearman = spearman_rangs(mean_importance, importance_aleatoire)
    a_change = explication_a_change(
        spearman, ordre_entraine_noms, ordre_aleatoire_noms
    )

    pred_mean = np.mean(predictions_retenue, axis=0)
    pred_a_mean = np.mean(predictions_a, axis=0)
    pred_b_mean = np.mean(predictions_b, axis=0)
    y_true = test_obs["y"].numpy().ravel()
    s_test = test_obs["s"].numpy().ravel()
    a_test = test_obs["a"].numpy().ravel()
    erreurs = np.abs(pred_mean - y_true)
    dates = dataset_test.donnees["input_date"].astype(str).tolist()
    pires = np.argsort(-erreurs)[:5]
    meilleurs = np.argsort(erreurs)[:5]

    def entree_galerie(i):
        i = int(i)
        present = bool(a_test[i] > 0.5)
        return {
            "date": dates[i],
            "y_vrai": float(y_true[i]),
            "prediction": float(pred_mean[i]),
            "erreur_absolue": float(erreurs[i]),
            "s": float(s_test[i]),
            "a": int(a_test[i]),
            "prediction_a": float(pred_a_mean[i]),
            # Sur le test a = 0 partout : pas de prédiction B utilisée, on
            # le dit explicitement plutôt que d'exposer une valeur fictive.
            "prediction_b": float(pred_b_mean[i]) if present else None,
            "modalite_b": (
                "presente (a=1)" if present else "absente (a=0) : B non utilisee"
            ),
        }

    galerie = {
        "bien_classes": [entree_galerie(i) for i in meilleurs],
        "mal_classes": [entree_galerie(i) for i in pires],
    }

    resultats = {
        "shapley_modalites": {
            "nb_exemples_image_train": int(len(y_a)),
            "A_moyen_absolu": float(np.mean(np.abs(shapley["A"]))),
            "B_moyen_absolu": float(np.mean(np.abs(shapley["B"]))),
            "A_valeurs": shapley["A"].tolist(),
            "B_valeurs": shapley["B"].tolist(),
            "decalage_b": float(modele_retenue.decalage_b),
            "source_decalage_b": getattr(
                modele_retenue, "source_decalage_b", "inconnue"
            ),
            "prediction_b_moyenne_m": float(np.mean(y_b)) if len(y_b) else None,
            "par_regime": shapley_regimes,
            "regimes": {
                "seuils_m": seuils_regimes,
                "noms": noms_regimes,
                "source_seuils": "quantiles de la cible sur le train",
            },
        },
        "importance_modalite_A": {
            "rmse_base_moyen": float(np.mean(base_rmse)),
            "augmentation_rmse": mean_importance,
        },
        "fidelite_occlusion": {
            "attribut_important": meilleur,
            "attribut_aleatoire": attribut_aleatoire,
            "graine_attribut_aleatoire": graine_aleatoire,
            "rmse_base": rmse_base,
            "rmse_sans_attribut_important": rmse_top,
            "rmse_sans_attribut_aleatoire": rmse_random,
            "courbes": courbes,
        },
        "sanity_check_randomisation": {
            "rang_entrainé": rangs_entraine,
            "rang_aleatoire": rangs_aleatoires,
            "rangs_par_attribut_entraine": rangs_entraine_dict,
            "rangs_par_attribut_aleatoire": rangs_aleatoires_dict,
            "ordre_entraine": ordre_entraine_noms,
            "ordre_aleatoire": ordre_aleatoire_noms,
            "spearman_rangs": spearman if np.isfinite(spearman) else None,
            "seuil_abs_spearman": 0.8,
            "change_explicativement": a_change,
            "explication_a_change": a_change,
            "lecture": (
                "True attendu : randomiser les poids doit changer "
                "l'explication (|spearman| faible ou ordre différent ; "
                "spearman = -1, ordre inversé, compte comme un changement)."
            ),
        },
        "galerie": galerie,
        "limites": [
            "La modalité image B est absente du test officiel.",
            "Les explications intra-image en Grad-CAM ne sont pas applicables à l'indicateur image scalaire s.",
        ],
    }

    dossier_plots = Path(sorties["dossier_plots_xai"])
    dossier_plots.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    noms = list(mean_importance)
    ax.bar(noms, [mean_importance[nom] for nom in noms], color="#7c3aed")
    ax.set_ylabel("Augmentation RMSE")
    ax.set_title("Importance par permutation — modalité A")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    plot = dossier_plots / "importance_modalite_a.png"
    fig.savefig(plot, dpi=150)
    plt.close(fig)
    plots = [plot.as_posix()]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, mode in zip(axes, ("suppression", "insertion"), strict=True):
        for nom_ordre, style in (("importance", "-o"), ("aleatoire", "--s")):
            valeurs = courbes[f"{mode}_{nom_ordre}"]["rmse_par_etape"]
            ax.plot(range(len(valeurs)), valeurs, style, label=nom_ordre)
        ax.set_xlabel("Nombre d'attributs occlus" if mode == "suppression" else "Nombre d'attributs restaurés")
        ax.set_title(f"Fidélité — {mode}")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("RMSE (m)")
    fig.tight_layout()
    plot_fidelite = dossier_plots / "fidelite_courbes.png"
    fig.savefig(plot_fidelite, dpi=150)
    plt.close(fig)
    plots.append(plot_fidelite.as_posix())
    resultats["plots"] = plots

    sortie_json = Path(sorties["xai_json"])
    sortie_json.parent.mkdir(parents=True, exist_ok=True)
    sortie_json.write_text(json.dumps(resultats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lignes = [
        "# Explicabilité — Tâche 5 (Partie E)",
        "",
        "## Contributions des modalités",
        f"- Moyenne absolue Shapley sur 15 jours image — A : {resultats['shapley_modalites']['A_moyen_absolu']:.4f}",
        f"- Moyenne absolue Shapley sur 15 jours image — B : {resultats['shapley_modalites']['B_moyen_absolu']:.4f}",
        f"- y_B inclut le décalage de centrage decalage_b = {float(modele_retenue.decalage_b):.4f} m (source : {resultats['shapley_modalites']['source_decalage_b']}).",
        "",
        "### Shapley par régime de niveau",
        "",
        "| Régime | n | φ_A moyen | φ_B moyen | |φ_A| moyen | |φ_B| moyen |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for nom_regime in noms_regimes:
        bloc = shapley_regimes[nom_regime]
        if bloc["n"] == 0:
            lignes.append(f"| {nom_regime} | 0 | — | — | — | — |")
        else:
            lignes.append(
                f"| {nom_regime} | {bloc['n']} | {bloc['A_moyen']:.4f} | {bloc['B_moyen']:.4f} | {bloc['A_moyen_absolu']:.4f} | {bloc['B_moyen_absolu']:.4f} |"
            )
    lignes.extend([
        "",
        "## Modalité A — importance par permutation",
        "",
    ])
    for nom in noms:
        lignes.append(f"- {nom} : +{mean_importance[nom]:.4f} RMSE")
    lignes.extend([
        "",
        "## Tests d'explication",
        f"- Fidélité (occlusion unique) : attr. important {meilleur} = {rmse_top:.4f} RMSE ; attr. aléatoire (graine {graine_aleatoire}) {attribut_aleatoire} = {rmse_random:.4f} RMSE.",
        "",
        "### Fidélité — courbes de suppression/insertion",
        "",
        "| Courbe | RMSE par étape | Aire RMSE normalisée | Δ final − initial |",
        "|---|---|---:|---:|",
    ])
    for cle_courbe in (
        "suppression_importance",
        "suppression_aleatoire",
        "insertion_importance",
        "insertion_aleatoire",
    ):
        bloc = courbes[cle_courbe]
        etapes = ", ".join(f"{v:.4f}" for v in bloc["rmse_par_etape"])
        lignes.append(
            f"| {cle_courbe} | {etapes} | {bloc['aire_rmse']:.4f} | {bloc['delta_final_initial']:+.4f} |"
        )
    lignes.extend([
        "",
        f"- Ordre d'importance : {ordre_importance_noms} ; ordre aléatoire (graine {graine_aleatoire}) : {courbes['attributs_ordre_aleatoire']}.",
        "- Lecture : suppression fidèle = RMSE qui monte vite (aire élevée) ; insertion fidèle = RMSE qui redescend vite (aire faible), mieux que l'ordre aléatoire.",
        f"- Sanity check : corrélation Spearman des rangs entraîné/aléatoire = {spearman:.3f} ; explication changée après randomisation : {a_change} (True attendu ; -1 = ordre inversé = changement).",
        "",
        "## Galerie",
        "- Bien classés :",
    ])
    lignes.extend([f"  - {ligne}" for ligne in galerie["bien_classes"]])
    lignes.append("- Mal classés :")
    lignes.extend([f"  - {ligne}" for ligne in galerie["mal_classes"]])
    lignes.extend([
        "",
        "Sur le test officiel, a = 0 partout : chaque entrée de galerie indique "
        "`modalite_b: absente (a=0)` et `prediction_b: null` ; s et la "
        "prédiction A restent fournis.",
        "",
        "## Limites",
        "- Aucune image n'est disponible dans le test officiel.",
        "- B est donc expliquée seulement sur les 15 jours image du train.",
        "",
    ])
    lignes.extend([f"- `{plot}`" for plot in plots])

    sortie_md = Path(sorties["xai_md"])
    sortie_md.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return sortie_json, sortie_md


def run(chemin_config):
    params = _charger_yaml(chemin_config)
    return construire_xai(params, chemin_config)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.evaluation.xai <chemin_config>")
    json_path, md_path = run(sys.argv[1])
    print("Ecrit :", json_path, md_path)
