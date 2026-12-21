"""Partie E : tableau comparatif, graphiques d'erreurs et courbes d'apprentissage.

Lit exclusivement les rapports JSON déclarés dans configs/params.yaml (aucun
chiffre en dur). Produit :
- reports/comparaison_tache4.json
- reports/comparaison_tache4.md
- reports/plots/comparaison_test_rmse.png
- reports/plots/courbes_apprentissage.png
- reports/plots/masquage_modalites.png
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def _charger_json(chemin):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def _tracer_comparaison_test(lignes_test, sortie_png):
    noms = [ligne["modele"] for ligne in lignes_test]
    moyennes = [ligne["test_rmse_moy"] for ligne in lignes_test]
    ecarts = [ligne["test_rmse_std"] for ligne in lignes_test]
    couleurs = ["#64748b", "#475569", "#0f766e", "#2563eb", "#7c3aed", "#b45309"]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(noms))
    ax.bar(
        x,
        moyennes,
        yerr=ecarts,
        capsize=4,
        color=couleurs[: len(noms)],
        alpha=0.9,
        edgecolor="#1e293b",
        linewidth=0.6,
    )
    for xi, moy, std in zip(x, moyennes, ecarts, strict=True):
        label = f"{moy:.4f}" if std == 0 else f"{moy:.4f}\n±{std:.4f}"
        ax.text(xi, moy + std + 0.0012, label, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(noms, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("RMSE sur le test (m)")
    ax.set_title("Comparaison des modèles sur le test officiel (2023-2024, n = 687)")
    ax.set_ylim(0, max(moyennes) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(sortie_png, dpi=150)
    plt.close(fig)


def _tracer_courbes(unimodal_a, fusion_simple, sortie_png):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, rapport, titre, couleur in (
        (axes[0], unimodal_a, "Unimodal A (tabulaire)", "#2563eb"),
        (axes[1], fusion_simple, "Fusion simple (concaténation)", "#7c3aed"),
    ):
        for g in rapport["par_graine"]:
            epoques = [h["epoch"] for h in g["historique"]]
            rmse_train = [np.sqrt(h["perte"]) for h in g["historique"]]
            rmse_val = [h["rmse"] for h in g["historique"]]
            ax.plot(
                epoques,
                rmse_train,
                color=couleur,
                alpha=0.45,
                linestyle="--",
                label=f"Train (graine {g['graine']})",
            )
            ax.plot(
                epoques,
                rmse_val,
                color=couleur,
                alpha=0.9,
                linewidth=1.5,
                label=f"Val (graine {g['graine']})",
            )
        ax.set_title(titre)
        ax.set_xlabel("Époque")
        ax.set_yscale("log")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=7, ncol=2)
    axes[0].set_ylabel("RMSE (m, échelle log)")
    fig.suptitle("Courbes d'apprentissage train vs validation (3 graines)")
    fig.tight_layout()
    fig.savefig(sortie_png, dpi=150)
    plt.close(fig)


def _tracer_masquage(fusion_retenue, unimodal_a, sortie_png):
    etude = fusion_retenue["etude_masquage"]
    labels = [
        "Test : A + B\n(normal)",
        "Test : sans B\n(a = 0)",
        "Test : sans A\n(x_A = 0)",
        "Train 15j : A seul\n(LOO)",
        "Train 15j : Fusion\nretenue (LOO)",
    ]
    valeurs = [
        fusion_retenue["resume"]["test"]["rmse"]["moyenne"],
        unimodal_a["resume"]["test"]["rmse"]["moyenne"],
        etude["test_sans_a_rmse"]["moyenne"],
        etude["train_15j_a_rmse"]["moyenne"],
        etude["train_15j_fusion_rmse"]["moyenne"],
    ]
    couleurs = ["#b45309", "#2563eb", "#dc2626", "#0f766e", "#7c3aed"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(labels))
    ax.bar(x, valeurs, color=couleurs, alpha=0.9, edgecolor="#1e293b", linewidth=0.6)
    for xi, v in zip(x, valeurs, strict=True):
        ax.text(xi, v + max(valeurs) * 0.02, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("RMSE (m)")
    ax.set_title("Étude de masquage des modalités (fusion retenue)")
    ax.set_ylim(0, max(valeurs) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(sortie_png, dpi=150)
    plt.close(fig)


def construire_comparaison(params):
    sorties = params["sorties"]
    baselines = _charger_json(sorties["baselines_simples"])
    unimodal_a = _charger_json(sorties["unimodal_a"])
    unimodal_b = _charger_json(sorties["unimodal_b"])
    fusion_simple = _charger_json(sorties["fusion_simple"])
    fusion_retenue = _charger_json(sorties["fusion_retenue"])

    lignes_test = []
    for b in baselines["baselines"]:
        t = b["splits"]["test"]
        lignes_test.append(
            {
                "modele": b["nom"],
                "modalites": "A" if b["nom"] != "persistance" else "niveau J",
                "protocole": "test officiel (n=687)",
                "test_rmse_moy": float(t["rmse"]),
                "test_rmse_std": 0.0,
                "test_mae_moy": float(t["mae"]),
                "test_mae_std": 0.0,
                "nombre_parametres": int(b["nombre_parametres"]),
                "temps_par_epoque_s": None,
            }
        )

    for rapport, nom, modalites in (
        (unimodal_a, "Unimodal A", "A"),
        (fusion_simple, "Fusion simple", "A + B"),
        (fusion_retenue, "Fusion retenue", "A + B"),
    ):
        t_rmse = rapport["resume"]["test"]["rmse"]
        t_mae = rapport["resume"]["test"]["mae"]
        temps = float(
            np.mean([g["temps_par_epoque_s"] for g in rapport["par_graine"]])
        )
        lignes_test.append(
            {
                "modele": nom,
                "modalites": modalites,
                "protocole": "test officiel (n=687, 3 graines)",
                "test_rmse_moy": float(t_rmse["moyenne"]),
                "test_rmse_std": float(t_rmse["ecart_type"]),
                "test_mae_moy": float(t_mae["moyenne"]),
                "test_mae_std": float(t_mae["ecart_type"]),
                "nombre_parametres": int(rapport["nombre_parametres"]),
                "temps_par_epoque_s": temps,
            }
        )

    dossier_plots = Path(sorties["dossier_plots"])
    dossier_plots.mkdir(parents=True, exist_ok=True)
    plot_comp = dossier_plots / "comparaison_test_rmse.png"
    plot_courbes = dossier_plots / "courbes_apprentissage.png"
    plot_masquage = dossier_plots / "masquage_modalites.png"
    _tracer_comparaison_test(lignes_test, plot_comp)
    _tracer_courbes(unimodal_a, fusion_simple, plot_courbes)
    _tracer_masquage(fusion_retenue, unimodal_a, plot_masquage)

    unimodal_b_ligne = {
        "modele": "Unimodal B",
        "modalites": "B",
        "protocole": (
            f"leave-one-out sur {unimodal_b['jours_image']} jours image du train "
            "(0 en val/test)"
        ),
        "rmse_moy": float(unimodal_b["resume"]["rmse"]["moyenne"]),
        "rmse_std": float(unimodal_b["resume"]["rmse"]["ecart_type"]),
        "mae_moy": float(unimodal_b["resume"]["mae"]["moyenne"]),
        "mae_std": float(unimodal_b["resume"]["mae"]["ecart_type"]),
        "persistance_memes_jours_rmse": float(
            unimodal_b["references_memes_jours"]["persistance"]["rmse"]
        ),
        "moyenne_autres_jours_rmse": float(
            unimodal_b["references_memes_jours"]["moyenne_des_autres_jours"]["rmse"]
        ),
        "nombre_parametres": int(unimodal_b["nombre_parametres"]),
    }

    resultat = {
        "tableau_test_officiel": lignes_test,
        "unimodal_b_hors_test": unimodal_b_ligne,
        "fusion_retenue_beta": fusion_retenue["beta"],
        "fusion_retenue_beta_libre": fusion_retenue["beta_libre"],
        "masquage": fusion_retenue["etude_masquage"],
        "plots": [
            plot_comp.as_posix(),
            plot_courbes.as_posix(),
            plot_masquage.as_posix(),
        ],
    }

    sortie_json = Path(sorties["comparaison_json"])
    sortie_json.parent.mkdir(parents=True, exist_ok=True)
    sortie_json.write_text(
        json.dumps(resultat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lignes_md = [
        "# Comparaison des modèles — Tâche 4 (Partie E)",
        "",
        "## Test officiel (2023-2024, n = 687)",
        "",
        "| Modèle | Modalités | RMSE test (m) | MAE test (m) | Paramètres | Temps / époque (s) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for ligne in lignes_test:
        rmse_txt = (
            f"{ligne['test_rmse_moy']:.4f}"
            if ligne["test_rmse_std"] == 0
            else f"{ligne['test_rmse_moy']:.4f} ± {ligne['test_rmse_std']:.4f}"
        )
        mae_txt = (
            f"{ligne['test_mae_moy']:.4f}"
            if ligne["test_mae_std"] == 0
            else f"{ligne['test_mae_moy']:.4f} ± {ligne['test_mae_std']:.4f}"
        )
        tps = (
            "—"
            if ligne["temps_par_epoque_s"] is None
            else f"{ligne['temps_par_epoque_s']:.4f}"
        )
        lignes_md.append(
            f"| {ligne['modele']} | {ligne['modalites']} | {rmse_txt} | {mae_txt} "
            f"| {ligne['nombre_parametres']} | {tps} |"
        )

    b_moy = fusion_retenue["beta"]["moyenne"]
    b_std = fusion_retenue["beta"]["ecart_type"]
    bl_moy = fusion_retenue["beta_libre"]["moyenne"]
    bl_std = fusion_retenue["beta_libre"]["ecart_type"]
    etude = fusion_retenue["etude_masquage"]
    lignes_md.extend(
        [
            "",
            "## Unimodal B (hors test : 0 jour image en validation et test)",
            "",
            f"- Protocole : {unimodal_b_ligne['protocole']}",
            f"- RMSE LOO : {unimodal_b_ligne['rmse_moy']:.4f} ± "
            f"{unimodal_b_ligne['rmse_std']:.4f} m "
            f"(MAE : {unimodal_b_ligne['mae_moy']:.4f} ± {unimodal_b_ligne['mae_std']:.4f} m)",
            f"- Persistance sur ces mêmes 15 jours : "
            f"{unimodal_b_ligne['persistance_memes_jours_rmse']:.4f} m",
            f"- Moyenne des autres jours : {unimodal_b_ligne['moyenne_autres_jours_rmse']:.4f} m",
            "",
            "## Fusion retenue et étude de masquage",
            "",
            f"- `beta` calibré (borné [0, 1]) : {b_moy:.6f} ± {b_std:.6f}",
            f"- `beta` libre (OLS) : {bl_moy:.6f} ± {bl_std:.6f}",
            f"- Écart max au test en masquant B (`a = 0`) : "
            f"{etude['test_max_ecart_sans_b_m']:.6f} m",
            f"- RMSE test en masquant A (`x_A = 0`) : "
            f"{etude['test_sans_a_rmse']['moyenne']:.4f} ± "
            f"{etude['test_sans_a_rmse']['ecart_type']:.4f} m",
            "",
            "## Graphiques",
            "",
            f"- `{plot_comp.as_posix()}`",
            f"- `{plot_courbes.as_posix()}`",
            f"- `{plot_masquage.as_posix()}`",
            "",
        ]
    )
    sortie_md = Path(sorties["comparaison_md"])
    sortie_md.write_text("\n".join(lignes_md), encoding="utf-8")
    return sortie_json, sortie_md


def run(chemin_config):
    params = _charger_yaml(chemin_config)
    return construire_comparaison(params)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.evaluation.comparaison <chemin_config>")
    json_path, md_path = run(sys.argv[1])
    print("Ecrit :", json_path, md_path)
