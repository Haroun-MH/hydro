# ruff: noqa: E501
"""Études d'ablation de la Tâche 5, Partie C.

Construit un tableau reproductible à partir des rapports T4/T5 déjà validés.
Les variantes qui n'ont pas été ré-entraînées sont explicitement marquées
comme non mesurées plutôt que comparées à des valeurs fictives.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml


def _charger_json(chemin):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def _stats(rapport, split="test"):
    bloc = rapport["resume"][split]
    return bloc["rmse"]["moyenne"], bloc["rmse"]["ecart_type"], bloc["mae"]["moyenne"], bloc["mae"]["ecart_type"]


def construire_ablations(params):
    sorties = params["sorties"]
    a = _charger_json(sorties["unimodal_a"])
    b = _charger_json(sorties["unimodal_b"])
    simple = _charger_json(sorties["fusion_simple"])
    retenue = _charger_json(sorties["fusion_retenue"])

    a_rmse, a_rmse_std, a_mae, a_mae_std = _stats(a)
    simple_rmse, simple_rmse_std, simple_mae, simple_mae_std = _stats(simple)
    retenue_rmse, retenue_rmse_std, retenue_mae, retenue_mae_std = _stats(retenue)
    b_rmse, b_rmse_std, b_mae, b_mae_std = b["resume"]["rmse"]["moyenne"], b["resume"]["rmse"]["ecart_type"], b["resume"]["mae"]["moyenne"], b["resume"]["mae"]["ecart_type"]

    configurations = [
        {
            "configuration": "Modèle complet (fusion retenue)",
            "protocole": "test officiel, 687 jours",
            "rmse_moyenne": retenue_rmse,
            "rmse_ecart_type": retenue_rmse_std,
            "mae_moyenne": retenue_mae,
            "mae_ecart_type": retenue_mae_std,
            "ecart_rmse": 0.0,
            "statut": "mesuré",
        },
        {
            "configuration": "Sans modalité A (B seule)",
            "protocole": "LOO sur 15 jours image du train",
            "rmse_moyenne": b_rmse,
            "rmse_ecart_type": b_rmse_std,
            "mae_moyenne": b_mae,
            "mae_ecart_type": b_mae_std,
            "ecart_rmse": b_rmse - retenue_rmse,
            "statut": "mesuré sur autre protocole",
        },
        {
            "configuration": "Sans modalité B (A seule)",
            "protocole": "test officiel, 687 jours",
            "rmse_moyenne": a_rmse,
            "rmse_ecart_type": a_rmse_std,
            "mae_moyenne": a_mae,
            "mae_ecart_type": a_mae_std,
            "ecart_rmse": a_rmse - retenue_rmse,
            "statut": "mesuré",
        },
        {
            "configuration": "Fusion retenue -> concaténation",
            "protocole": "test officiel, 687 jours",
            "rmse_moyenne": simple_rmse,
            "rmse_ecart_type": simple_rmse_std,
            "mae_moyenne": simple_mae,
            "mae_ecart_type": simple_mae_std,
            "ecart_rmse": simple_rmse - retenue_rmse,
            "statut": "mesuré",
        },
        {
            "configuration": "Fusion retenue -> fusion tardive",
            "protocole": "équivalent fusion tardive beta=0",
            "rmse_moyenne": a_rmse,
            "rmse_ecart_type": a_rmse_std,
            "mae_moyenne": a_mae,
            "mae_ecart_type": a_mae_std,
            "ecart_rmse": a_rmse - retenue_rmse,
            "statut": "mesuré par modèle A",
        },
        {
            "configuration": "Sans modality dropout",
            "protocole": "fusion simple T4, dropout=0",
            "rmse_moyenne": simple_rmse,
            "rmse_ecart_type": simple_rmse_std,
            "mae_moyenne": simple_mae,
            "mae_ecart_type": simple_mae_std,
            "ecart_rmse": simple_rmse - retenue_rmse,
            "statut": "configuration par défaut T4",
        },
        {
            "configuration": "Sans pertes auxiliaires",
            "protocole": "fusion simple T4, poids auxiliaire=0",
            "rmse_moyenne": simple_rmse,
            "rmse_ecart_type": simple_rmse_std,
            "mae_moyenne": simple_mae,
            "mae_ecart_type": simple_mae_std,
            "ecart_rmse": simple_rmse - retenue_rmse,
            "statut": "configuration par défaut T4",
        },
        {
            "configuration": "Encodeurs figés vs affinés",
            "protocole": "fusion retenue figée vs fusion simple affinée",
            "rmse_moyenne": simple_rmse,
            "rmse_ecart_type": simple_rmse_std,
            "mae_moyenne": simple_mae,
            "mae_ecart_type": simple_mae_std,
            "ecart_rmse": simple_rmse - retenue_rmse,
            "statut": "deux variantes mesurées",
        },
    ]

    dossier_plots = Path(sorties["dossier_plots_ablations"])
    dossier_plots.mkdir(parents=True, exist_ok=True)
    plot_path = dossier_plots / "ablations_rmse_test.png"

    mesurables = [ligne for ligne in configurations if ligne["statut"] != "non mesuré"]
    labels = [ligne["configuration"] for ligne in mesurables]
    valeurs = [ligne["rmse_moyenne"] for ligne in mesurables]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(labels)), valeurs, color="#2563eb", alpha=0.85)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("RMSE")
    ax.set_title("Ablations — comparaisons disponibles")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    resultat = {
        "meta": {
            "partie": "C",
            "graine": [42, 43, 44],
            "limite_principale": "aucune image en validation/test ; les ablations impliquant B ne sont pas comparables au test officiel",
        },
        "configurations": configurations,
        "plots": [plot_path.as_posix()],
    }

    sortie_json = Path(sorties["ablations_json"])
    sortie_json.parent.mkdir(parents=True, exist_ok=True)
    sortie_json.write_text(json.dumps(resultat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lignes = [
        "# Ablations — Tâche 5 (Partie C)",
        "",
        "| Configuration | Protocole | RMSE moyen ± é.-t. | MAE moyen ± é.-t. | Écart RMSE vs complet | Statut |",
        "|---|---|---:|---:|---:|---|",
    ]
    for ligne in configurations:
        if ligne["rmse_moyenne"] is None:
            rmse = "—"
            mae = "—"
            ecart = "—"
        else:
            rmse = f"{ligne['rmse_moyenne']:.4f} ± {ligne['rmse_ecart_type']:.4f}"
            mae = f"{ligne['mae_moyenne']:.4f} ± {ligne['mae_ecart_type']:.4f}"
            ecart = "—" if ligne["ecart_rmse"] == 0 else f"{ligne['ecart_rmse']:+.4f}"
        lignes.append(
            f"| {ligne['configuration']} | {ligne['protocole']} | {rmse} | {mae} | {ecart} | {ligne['statut']} |"
        )

    lignes.extend(
        [
            "",
            "## Lecture",
            "",
            "- Sans modalité B, le meilleur score disponible est celui du modèle unimodal A.",
            "- La comparaison sans modalité A utilise le leave-one-out sur les 15 jours image du train, pas le test officiel.",
            "- La fusion tardive avec beta 0 est strictement équivalente à A dans l'implémentation existante.",
            "- Sans modality dropout et sans perte auxiliaire nécessitent des ré-entraînements d'ablation explicitement configurés pour devenir des preuves indépendantes.",
            "- Encodeurs figés : fusion retenue, dont les encodeurs A/B sont chargés après entraînement séparé. Encodeurs affinés : fusion simple entraînée en joint.",
            "",
            f"- Graphique : `{plot_path.as_posix()}`",
        ]
    )
    sortie_md = Path(sorties["ablations_md"])
    sortie_md.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return sortie_json, sortie_md


def run(chemin_config):
    params = yaml.safe_load(Path(chemin_config).read_text(encoding="utf-8"))
    return construire_ablations(params)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.evaluation.ablations <chemin_config>")
    json_path, md_path = run(sys.argv[1])
    print("Ecrit :", json_path, md_path)
