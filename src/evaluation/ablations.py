# ruff: noqa: E501
"""Études d'ablation de la Tâche 5, Partie C.

Construit un tableau reproductible à partir des rapports T5 déjà validés.
Toutes les comparaisons sur le test officiel utilisent la même définition du
RMSE que l'évaluation rigoureuse (Partie A) et la sélection du modèle final
(Partie F) : RMSE de la prédiction moyennée sur les graines jour par jour
(champ ``prediction_agregee.metriques.rmse`` de
``reports/evaluation_rigoureuse.json``). La moyenne ± écart-type des RMSE par
graine est conservée comme mesure de variabilité inter-graines.

Les variantes qui n'ont pas été ré-entraînées isolément sont explicitement
marquées comme proxys T4 ou non mesurées plutôt que présentées comme des
ablations indépendantes.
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


def _stats_test(evaluation, nom):
    """Métriques d'un modèle sur le test officiel (source : Partie A)."""
    modele = evaluation["modeles"][nom]
    agrege = modele["prediction_agregee"]["metriques"]
    resume = modele["resume_graines"]
    return {
        "rmse_agrege_test": float(agrege["rmse"]),
        "mae_agrege_test": float(agrege["mae"]),
        "rmse_moyenne": float(resume["rmse"]["moyenne"]),
        "rmse_ecart_type": float(resume["rmse"]["ecart_type"]),
        "mae_moyenne": float(resume["mae"]["moyenne"]),
        "mae_ecart_type": float(resume["mae"]["ecart_type"]),
    }


def _stats_b(rapport_b):
    """Métriques LOO d'Unimodal B sur les 15 jours image du train."""
    resume = rapport_b["resume"]
    return {
        "rmse_agrege_test": None,
        "mae_agrege_test": None,
        "rmse_moyenne": float(resume["rmse"]["moyenne"]),
        "rmse_ecart_type": float(resume["rmse"]["ecart_type"]),
        "mae_moyenne": float(resume["mae"]["moyenne"]),
        "mae_ecart_type": float(resume["mae"]["ecart_type"]),
    }


def _configuration(nom, protocole, stats, complet_rmse, statut, ecart="vs_complet"):
    if ecart == "reference":
        ecart_rmse = 0.0
    elif ecart == "non_comparable":
        ecart_rmse = None
    else:
        ecart_rmse = stats["rmse_agrege_test"] - complet_rmse
    return {
        "configuration": nom,
        "protocole": protocole,
        **stats,
        "ecart_rmse": ecart_rmse,
        "statut": statut,
    }


def construire_ablations(params):
    sorties = params["sorties"]
    evaluation = _charger_json(sorties["evaluation_rigoureuse_json"])
    rapport_b = _charger_json(sorties["unimodal_b"])

    a = _stats_test(evaluation, "unimodal_a")
    simple = _stats_test(evaluation, "fusion_simple")
    retenue = _stats_test(evaluation, "fusion_retenue")
    b = _stats_b(rapport_b)

    n_test = evaluation.get("meta", {}).get("n")
    protocole_test = (
        f"test officiel (n={n_test}), RMSE prédiction moyennée sur les graines"
        if n_test is not None
        else "test officiel, RMSE prédiction moyennée sur les graines"
    )
    complet_rmse = retenue["rmse_agrege_test"]

    configurations = [
        _configuration(
            "Modèle complet (fusion retenue)",
            protocole_test,
            retenue,
            complet_rmse,
            "mesuré",
            ecart="reference",
        ),
        _configuration(
            "Sans modalité A (B seule)",
            "LOO sur 15 jours image du train (hors test)",
            b,
            complet_rmse,
            "mesuré sur autre protocole",
            ecart="non_comparable",
        ),
        _configuration(
            "Sans modalité B (A seule)",
            protocole_test,
            a,
            complet_rmse,
            "mesuré",
        ),
        _configuration(
            "Fusion retenue -> concaténation",
            protocole_test,
            simple,
            complet_rmse,
            "mesuré",
        ),
        _configuration(
            "Fusion retenue -> fusion tardive",
            protocole_test,
            a,
            complet_rmse,
            "mesuré par modèle A (beta=0)",
        ),
        _configuration(
            "Sans modality dropout",
            protocole_test,
            simple,
            complet_rmse,
            "proxy T4 (non ré-entraîné isolément)",
        ),
        _configuration(
            "Sans pertes auxiliaires",
            protocole_test,
            simple,
            complet_rmse,
            "proxy T4 (non ré-entraîné isolément)",
        ),
        _configuration(
            "Encodeurs figés vs affinés",
            protocole_test,
            simple,
            complet_rmse,
            "proxy T4 (deux variantes non isolées)",
        ),
    ]

    dossier_plots = Path(sorties["dossier_plots_ablations"])
    dossier_plots.mkdir(parents=True, exist_ok=True)
    plot_path = dossier_plots / "ablations_rmse_test.png"

    mesurables = [
        ligne for ligne in configurations if ligne["rmse_agrege_test"] is not None
    ]
    labels = [ligne["configuration"] for ligne in mesurables]
    valeurs = [ligne["rmse_agrege_test"] for ligne in mesurables]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(labels)), valeurs, color="#2563eb", alpha=0.85)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("RMSE test agrégé (m)")
    ax.set_title(
        "Ablations - RMSE agrégé (prédiction moyennée sur graines), test officiel"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    meta = {
        "partie": "C",
        "graine": [42, 43, 44],
        "definition_rmse_test": (
            "RMSE de la prédiction moyennée sur les graines jour par jour "
            "(prediction_agregee.metriques.rmse de reports/evaluation_rigoureuse.json). "
            "Définition unique partagée avec l'évaluation rigoureuse (Partie A), "
            "la sélection du modèle final (Partie F) et toutes les lignes test de "
            "cette table (Partie C)."
        ),
        "definition_rmse_graine": (
            "Moyenne ± écart-type (ddof=0) des RMSE calculés par graine "
            "(resume_graines.rmse) : mesure de variabilité inter-graines uniquement."
        ),
        "source_test": sorties["evaluation_rigoureuse_json"],
        "source_b": sorties["unimodal_b"],
        "protocole_b": (
            "Unimodal B est évalué en leave-one-out sur 15 jours image du train ; "
            "aucune image dans le test officiel."
        ),
        "limite_principale": (
            "aucune image en validation/test ; les ablations impliquant B ne sont "
            "pas comparables au test officiel"
        ),
    }
    resultat = {
        "meta": meta,
        "configurations": configurations,
        "plots": [plot_path.as_posix()],
    }

    sortie_json = Path(sorties["ablations_json"])
    sortie_json.parent.mkdir(parents=True, exist_ok=True)
    sortie_json.write_text(
        json.dumps(resultat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lignes = [
        "# Ablations — Tâche 5 (Partie C)",
        "",
        f"Définition commune du RMSE test : {meta['definition_rmse_test']}",
        "",
        "| Configuration | Protocole | RMSE test agrégé (m) | RMSE par graine (moy. ± é.-t.) | MAE test agrégé (m) | Écart RMSE agrégé vs complet (m) | Statut |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for ligne in configurations:
        if ligne["rmse_agrege_test"] is None:
            rmse_agrege = "—"
            mae_agrege = "—"
        else:
            rmse_agrege = f"{ligne['rmse_agrege_test']:.4f}"
            mae_agrege = f"{ligne['mae_agrege_test']:.4f}"
        rmse_graine = (
            f"{ligne['rmse_moyenne']:.4f} ± {ligne['rmse_ecart_type']:.4f}"
        )
        if ligne["ecart_rmse"] is None:
            ecart = "— (autre protocole)"
        elif ligne["ecart_rmse"] == 0:
            ecart = "—"
        else:
            ecart = f"{ligne['ecart_rmse']:+.4f}"
        lignes.append(
            f"| {ligne['configuration']} | {ligne['protocole']} | {rmse_agrege} | "
            f"{rmse_graine} | {mae_agrege} | {ecart} | {ligne['statut']} |"
        )

    lignes.extend(
        [
            "",
            "## Lecture",
            "",
            "- Toutes les comparaisons sur le test officiel utilisent le même RMSE agrégé que les Parties A et F (prédiction moyennée sur les graines) ; la moyenne ± écart-type par graine reste fournie comme indicateur de variabilité.",
            "- Sans modalité B, le meilleur score disponible sur le test est celui du modèle unimodal A ; l'écart est calculé avec la même définition.",
            "- La comparaison sans modalité A utilise le leave-one-out sur les 15 jours image du train, pas le test officiel : aucun écart chiffré n'est donc affiché face au modèle complet.",
            "- La fusion tardive avec beta 0 est strictement équivalente à A dans l'implémentation existante.",
            "- Sans modality dropout, sans perte auxiliaire et encodeurs figés vs affinés sont des proxys issus des configurations T4 : des ré-entraînements d'ablation dédiés sont requis pour devenir des preuves indépendantes.",
            "",
            f"- Graphique : `{plot_path.as_posix()}` (B seule exclue du graphique : autre protocole).",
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
