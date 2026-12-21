# ruff: noqa: E501
"""Explicabilité de la Tâche 5, Partie E."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.stats import spearmanr

from src.data.dataset import COLONNES_A, MultimodalDataset
from src.evaluation.evaluation import metriques
from src.evaluation.predictions import (
    _charger_fusion_retenue,
    _charger_unimodal_a,
    _extraire_observations,
)
from src.training.unimodal import ModeleUnimodalA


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


def importance_permutation(modele, x_a, y, graine=42):
    """RMSE de base puis permutation RMSE pour chaque variable A."""
    rng = np.random.default_rng(graine)
    avec = modele(x_a)
    base = float(metriques(avec, y)["rmse"])
    importance = {}
    for indice, nom in enumerate(COLONNES_A):
        x_permute = x_a.clone()
        ordre = rng.permutation(len(x_permute))
        x_permute[:, indice] = x_permute[ordre, indice]
        score = float(metriques(modele(x_permute), y)["rmse"])
        importance[nom] = score - base
    return base, importance


def construire_xai(params, params_path):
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
        base, importance = importance_permutation(
            modele_a, test_obs["x_a"], test_obs["y"], graine=graine
        )
        base_rmse.append(base)
        importances_a.append(importance)

    mean_importance = {
        nom: float(np.mean([bloc[nom] for bloc in importances_a]))
        for nom in COLONNES_A
    }

    # Shapley exact sur les 15 jours image du train.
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

    # Fidélité : suppression du meilleur attribut vs attribut aléatoire.
    modele_a = _charger_unimodal_a(
        config, dossiers_modeles / "unimodal_a_seed42.pt"
    )
    meilleur = max(mean_importance, key=mean_importance.get)
    indice_meilleur = COLONNES_A.index(meilleur)
    indice_aleatoire = (indice_meilleur + 1) % len(COLONNES_A)
    x_top = test_obs["x_a"].clone()
    x_top[:, indice_meilleur] = 0
    x_random = test_obs["x_a"].clone()
    x_random[:, indice_aleatoire] = 0
    rmse_base = float(metriques(modele_a(test_obs["x_a"]), test_obs["y"])["rmse"])
    rmse_top = float(metriques(modele_a(x_top), test_obs["y"])["rmse"])
    rmse_random = float(metriques(modele_a(x_random), test_obs["y"])["rmse"])

    # Sanity check : comparaison des rangs d'attributs sur modèle entraîné
    # et sur un modèle aléatoire de même architecture.
    torch.manual_seed(9876)
    modele_aleatoire = ModeleUnimodalA(config)
    base_aleatoire, importance_aleatoire = importance_permutation(
        modele_aleatoire, test_obs["x_a"], test_obs["y"], graine=9876
    )
    noms = list(COLONNES_A)
    rangs_entraine = [noms.index(nom) for nom in sorted(noms, key=mean_importance.get, reverse=True)]
    rangs_aleatoires = [
        noms.index(nom)
        for nom in sorted(noms, key=importance_aleatoire.get, reverse=True)
    ]
    spearman = float(spearmanr(rangs_entraine, rangs_aleatoires).statistic)

    pred_mean = np.mean(predictions_retenue, axis=0)
    y_true = test_obs["y"].numpy().ravel()
    erreurs = np.abs(pred_mean - y_true)
    dates = dataset_test.donnees["input_date"].astype(str).tolist()
    pires = np.argsort(-erreurs)[:5]
    meilleurs = np.argsort(erreurs)[:5]

    galerie = {
        "bien_classes": [
            {"date": dates[int(i)], "y_vrai": float(y_true[i]), "prediction": float(pred_mean[i]), "erreur_absolue": float(erreurs[i])}
            for i in meilleurs
        ],
        "mal_classes": [
            {"date": dates[int(i)], "y_vrai": float(y_true[i]), "prediction": float(pred_mean[i]), "erreur_absolue": float(erreurs[i])}
            for i in pires
        ],
    }

    resultats = {
        "shapley_modalites": {
            "nb_exemples_image_train": int(len(y_a)),
            "A_moyen_absolu": float(np.mean(np.abs(shapley["A"]))),
            "B_moyen_absolu": float(np.mean(np.abs(shapley["B"]))),
            "A_valeurs": shapley["A"].tolist(),
            "B_valeurs": shapley["B"].tolist(),
        },
        "importance_modalite_A": {
            "rmse_base_moyen": float(np.mean(base_rmse)),
            "augmentation_rmse": mean_importance,
        },
        "fidelite_occlusion": {
            "attribut_important": meilleur,
            "attribut_aleatoire": COLONNES_A[indice_aleatoire],
            "rmse_base": rmse_base,
            "rmse_sans_attribut_important": rmse_top,
            "rmse_sans_attribut_aleatoire": rmse_random,
        },
        "sanity_check_randomisation": {
            "rang_entrainé": rangs_entraine,
            "rang_aleatoire": rangs_aleatoires,
            "spearman_rangs": spearman,
            "change_explicativement": bool(abs(spearman) < 0.8),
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
    resultats["plots"] = [plot.as_posix()]

    sortie_json = Path(sorties["xai_json"])
    sortie_json.parent.mkdir(parents=True, exist_ok=True)
    sortie_json.write_text(json.dumps(resultats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lignes = [
        "# Explicabilité — Tâche 5 (Partie E)",
        "",
        "## Contributions des modalités",
        f"- Moyenne absolue Shapley sur 15 jours image — A : {resultats['shapley_modalites']['A_moyen_absolu']:.4f}",
        f"- Moyenne absolue Shapley sur 15 jours image — B : {resultats['shapley_modalites']['B_moyen_absolu']:.4f}",
        "",
        "## Modalité A — importance par permutation",
        "",
    ]
    for nom in noms:
        lignes.append(f"- {nom} : +{mean_importance[nom]:.4f} RMSE")
    lignes.extend([
        "",
        "## Tests d'explication",
        f"- Fidélité : attr. important {meilleur} = {rmse_top:.4f} RMSE ; attr. aléatoire = {rmse_random:.4f} RMSE.",
        f"- Sanity check : corrélation Spearman des rangs entraîné/aléatoire = {spearman:.3f}.",
        "",
        "## Galerie",
        "- Bien classés :",
    ])
    lignes.extend([f"  - {ligne}" for ligne in galerie["bien_classes"]])
    lignes.append("- Mal classés :")
    lignes.extend([f"  - {ligne}" for ligne in galerie["mal_classes"]])
    lignes.extend([
        "",
        "## Limites",
        "- Aucune image n'est disponible dans le test officiel.",
        "- B est donc expliquée seulement sur les 15 jours image du train.",
        "",
        f"- `{plot.as_posix()}`",
    ])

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
