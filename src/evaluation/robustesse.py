# ruff: noqa: E501
"""Études de robustesse de la Tâche 5, Partie D."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.data.dataset import MultimodalDataset
from src.evaluation.evaluation import metriques
from src.evaluation.predictions import (
    _charger_fusion_retenue,
    _charger_fusion_simple,
    _charger_unimodal_a,
    _extraire_observations,
)


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def bruit_gaussien_a(x_a, intensite, graine):
    rng = np.random.default_rng(graine)
    bruit = rng.normal(0.0, float(intensite), size=x_a.shape)
    return x_a + torch.from_numpy(bruit.astype(np.float32))


def masquer_lignes(tensor, taux, graine):
    rng = np.random.default_rng(graine)
    masque = rng.random(tensor.shape[0]) >= float(taux)
    sortie = tensor.clone()
    sortie[~masque] = 0
    return sortie


def evaluer_courbe(params, params_path):
    racine = Path(params_path).resolve().parents[1]
    model_config_path = racine / "configs" / "model.yaml"
    config = _charger_yaml(model_config_path)
    sorties = params["sorties"]
    dataset_test = MultimodalDataset(
        split="test",
        params_path=params_path,
        model_config_path=model_config_path,
        normalization_path=racine / "configs" / "normalization.json",
        table_path=racine / params["validation"]["decoupage"]["chemin_table_entrainement"],
        index_path=racine / sorties["fusion_index"],
    )
    observations = _extraire_observations(dataset_test)
    y = observations["y"]
    x_a = observations["x_a"]
    s = observations["s"]
    a = observations["a"]

    dossiers_modeles = racine / "models"
    intensites = [0.0, 0.10, 0.25, 0.50, 1.0]
    taux_absence = [0.0, 0.25, 0.50, 1.0]
    resultats = {
        "bruit_modalite_a": [],
        "modalite_a_absente": [],
        "modalite_b_absente": [],
        "incoherence_modalites": [],
        "decalage_distribution": [],
    }

    for graine in (42, 43, 44):
        modele_a = _charger_unimodal_a(
            config, dossiers_modeles / f"unimodal_a_seed{graine}.pt"
        )
        modele_simple = _charger_fusion_simple(
            config, graine, dossiers_modeles / f"fusion_simple_seed{graine}.pt"
        )
        modele_retenue = _charger_fusion_retenue(
            config, graine, dossiers_modeles / f"fusion_retenue_seed{graine}.pt"
        )

        for intensite in intensites:
            x_bruite = bruit_gaussien_a(x_a, intensite, graine)
            predictions = {
                "unimodal_a": modele_a(x_bruite),
                "fusion_simple": modele_simple(torch.cat([x_bruite, s, a], dim=1)),
                "fusion_retenue": modele_retenue(x_bruite, s, a),
            }
            for nom, prediction in predictions.items():
                score = metriques(prediction, y)
                resultats["bruit_modalite_a"].append(
                    {"graine": graine, "intensite": intensite, "modele": nom, "rmse": float(score["rmse"])}
                )

        for taux in taux_absence:
            x_masque = masquer_lignes(x_a, taux, graine)
            predictions = {
                "unimodal_a": modele_a(x_masque),
                "fusion_simple": modele_simple(torch.cat([x_masque, s, a], dim=1)),
                "fusion_retenue": modele_retenue(x_masque, s, a),
            }
            for nom, prediction in predictions.items():
                score = metriques(prediction, y)
                resultats["modalite_a_absente"].append(
                    {"graine": graine, "taux_absence": taux, "modele": nom, "rmse": float(score["rmse"])}
                )

            s_masque = masquer_lignes(s, taux, graine)
            a_masque = (s_masque.abs() > 0).to(a.dtype)
            predictions_b = {
                "fusion_simple": modele_simple(torch.cat([x_a, s_masque, a_masque], dim=1)),
                "fusion_retenue": modele_retenue(x_a, s_masque, a_masque),
            }
            for nom, prediction in predictions_b.items():
                score = metriques(prediction, y)
                resultats["modalite_b_absente"].append(
                    {"graine": graine, "taux_absence": taux, "modele": nom, "rmse": float(score["rmse"])}
                )

        # Dans le test officiel, a == 0 partout : l'incohérence B est donc
        # explicitement marquée comme non mesurable plutôt que simulée avec a=1.
        if int(a.sum().item()) == 0:
            resultats["incoherence_modalites"].append(
                {
                    "statut": "non mesurable",
                    "motif": "aucune image presente dans le test officiel",
                    "graines": [42, 43, 44],
                }
            )

    # Décalage annuel disponible directement dans le test 2023/2024.
    annees = np.asarray(observations["annee"])
    for annee in sorted(set(annees.tolist())):
        indice = torch.from_numpy(annees == annee)
        for graine in (42, 43, 44):
            modele_a = _charger_unimodal_a(
                config, dossiers_modeles / f"unimodal_a_seed{graine}.pt"
            )
            modele_simple = _charger_fusion_simple(
                config, graine, dossiers_modeles / f"fusion_simple_seed{graine}.pt"
            )
            modele_retenue = _charger_fusion_retenue(
                config, graine, dossiers_modeles / f"fusion_retenue_seed{graine}.pt"
            )
            predictions = {
                "unimodal_a": modele_a(x_a[indice]),
                "fusion_simple": modele_simple(torch.cat([x_a[indice], s[indice], a[indice]], dim=1)),
                "fusion_retenue": modele_retenue(x_a[indice], s[indice], a[indice]),
            }
            for nom, prediction in predictions.items():
                score = metriques(prediction, y[indice])
                resultats["decalage_distribution"].append(
                    {"graine": graine, "annee": int(annee), "modele": nom, "rmse": float(score["rmse"])}
                )

    for cle in ("bruit_modalite_a", "modalite_a_absente", "modalite_b_absente", "decalage_distribution"):
        lignes = resultats[cle]
        resume = {}
        for ligne in lignes:
            cle_groupe = tuple(
                (k, ligne[k])
                for k in ligne
                if k not in ("graine", "rmse")
            )
            texte = repr(cle_groupe)
            resume.setdefault(texte, {"valeurs": [], "ligne": ligne})
            resume[texte]["valeurs"].append(ligne["rmse"])
        resultats[f"{cle}_resume"] = [
            {
                **dict(bloc["ligne"]),
                "rmse_moyenne": float(np.mean(bloc["valeurs"])),
                "rmse_ecart_type": float(np.std(bloc["valeurs"], ddof=0)),
            }
            for bloc in resume.values()
        ]

    dossier_plots = Path(sorties["dossier_plots_robustesse"])
    dossier_plots.mkdir(parents=True, exist_ok=True)
    plots = []
    for cle, axe in (
        ("bruit_modalite_a", "intensite"),
        ("modalite_a_absente", "taux_absence"),
    ):
        resume = resultats[f"{cle}_resume"]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for modele in ("unimodal_a", "fusion_simple", "fusion_retenue"):
            lignes = [ligne for ligne in resume if ligne["modele"] == modele]
            if not lignes:
                continue
            lignes = sorted(lignes, key=lambda ligne: ligne[axe])
            ax.plot(
                [ligne[axe] for ligne in lignes],
                [ligne["rmse_moyenne"] for ligne in lignes],
                marker="o",
                label=modele,
            )
        ax.set_xlabel(axe)
        ax.set_ylabel("RMSE (m)")
        ax.set_title(f"Robustesse — {cle}")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
        fig.tight_layout()
        chemin = dossier_plots / f"{cle}.png"
        fig.savefig(chemin, dpi=150)
        plt.close(fig)
        plots.append(chemin.as_posix())
    resultats["plots"] = plots

    sortie_json = Path(sorties["robustesse_json"])
    sortie_json.parent.mkdir(parents=True, exist_ok=True)
    sortie_json.write_text(json.dumps(resultats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lignes_md = [
        "# Robustesse — Tâche 5 (Partie D)",
        "",
        "- Bruit gaussien sur la modalité A normalisée : 0 %, 10 %, 25 %, 50 %, 100 %.",
        "- Modalités masquées aux taux 0 %, 25 %, 50 %, 100 %.",
        "- Décalage disponible : comparaison entre les années 2023 et 2024 du test.",
        "- Incohérence entre modalités : non mesurable sur le test officiel, puisque aucune image n'est présente.",
        "",
        "## Résumés",
        "",
    ]
    for cle in ("bruit_modalite_a_resume", "modalite_a_absente_resume", "decalage_distribution_resume"):
        lignes_md.append(f"### {cle}")
        for ligne in resultats[cle]:
            lignes_md.append(
                f"- {ligne}: RMSE {ligne['rmse_moyenne']:.4f} ± {ligne['rmse_ecart_type']:.4f}"
            )
        lignes_md.append("")
    lignes_md.extend([f"- `{plot}`" for plot in plots])

    sortie_md = Path(sorties["robustesse_md"])
    sortie_md.write_text("\n".join(lignes_md) + "\n", encoding="utf-8")
    return sortie_json, sortie_md


def run(chemin_config):
    params = _charger_yaml(chemin_config)
    return evaluer_courbe(params, chemin_config)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.evaluation.robustesse <chemin_config>")
    json_path, md_path = run(sys.argv[1])
    print("Ecrit :", json_path, md_path)
