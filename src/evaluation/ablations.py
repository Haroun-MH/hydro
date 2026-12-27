# ruff: noqa: E501
"""Études d'ablation de la Tâche 5, Partie C.

Construit un tableau reproductible à partir des rapports T5 déjà validés.
Toutes les comparaisons sur le test officiel utilisent la même définition du
RMSE que l'évaluation rigoureuse (Partie A) et la sélection du modèle final
(Partie F) : RMSE de la prédiction moyennée sur les graines jour par jour
(champ ``prediction_agregee.metriques.rmse`` de
``reports/evaluation_rigoureuse.json``). La moyenne ± écart-type des RMSE par
graine est conservée comme mesure de variabilité inter-graines.

Variantes ré-entraînées isolément (un seul composant modifié à la fois, par
rapport à la référence fusion simple de la Tâche 4) :

- ``sans_modality_dropout`` : modality_dropout 0,1 -> 0 ;
- ``sans_pertes_auxiliaires`` : poids_perte_auxiliaire 0,3 -> 0 ;
- ``encodeurs_figes`` : encodeurs gelés pendant tout l'entraînement ;
- ``encodeurs_affines`` : aucun gel, encodeurs affinés dès la 1re époque
  (la référence T4 gèle 5 époques puis affine).

Le ré-entraînement (3 graines par variante, early stopping sur la
validation, test évalué une fois par graine après entraînement) se lance
explicitement, sur une machine disposant de torch et des données :

    python -m src.evaluation.ablations configs/params.yaml --reentrainer
    python -m src.evaluation.ablations configs/params.yaml \
        --reentrainer --variante sans_modality_dropout

Il écrit un artefact JSON par variante
(``reports/ablations_reentrainees/<variante>.json`` par défaut) et les
checkpoints ``models/ablations/<variante>_seed<graine>.pt``. Le tableau
utilise ces artefacts quand ils sont présents et valides ; sinon la ligne
reste un proxy explicitement étiqueté (nombres de la fusion simple T4),
jamais présenté comme une ablation indépendante.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

# Référence fusion simple T4 (configs/model.yaml au tag task4 ; ces clés ont
# disparu du model.yaml de main, d'où leur rappel ici, surchargeable via la
# section ``ablations`` de configs/params.yaml).
REFERENCE_DEFAUT = {
    "modality_dropout": 0.1,
    "poids_perte_auxiliaire": 0.3,
    "epoques_gel_encodeurs": 5,
}
GRAINES_DEFAUT = [42, 43, 44]
DOSSIER_ARTEFACTS_DEFAUT = "reports/ablations_reentrainees"
DOSSIER_MODELES_DEFAUT = "models/ablations"

# ``epoques_gel_encodeurs: "toutes"`` = gel pendant toutes les époques
# (résolu en nombre d'époques de la configuration au moment d'entraîner).
VARIANTES_DEFAUT = [
    {
        "nom": "sans_modality_dropout",
        "libelle": "Sans modality dropout",
        "surcharges": {"modality_dropout": 0.0},
    },
    {
        "nom": "sans_pertes_auxiliaires",
        "libelle": "Sans pertes auxiliaires",
        "surcharges": {"poids_perte_auxiliaire": 0.0},
    },
    {
        "nom": "encodeurs_figes",
        "libelle": "Encodeurs figés (gel pendant tout l'entraînement)",
        "surcharges": {"epoques_gel_encodeurs": "toutes"},
    },
    {
        "nom": "encodeurs_affines",
        "libelle": "Encodeurs affinés dès le début (sans gel)",
        "surcharges": {"epoques_gel_encodeurs": 0},
    },
]


def _charger_json(chemin):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def plan_variantes(params):
    """Plan de ré-entraînement des variantes, piloté par la configuration.

    Lit ``params["ablations"]`` (``reference``, ``graines``, ``variantes``)
    avec les valeurs T4 par défaut, et ``params["sorties"]``
    (``dossier_ablations_reentrainees``, ``dossier_modeles_ablations``).
    Chaque variante ne surcharge qu'un composant par rapport à la référence.
    """
    conf = (params or {}).get("ablations") or {}
    sorties = (params or {}).get("sorties") or {}
    reference = {**REFERENCE_DEFAUT, **(conf.get("reference") or {})}
    graines = [int(g) for g in conf.get("graines", GRAINES_DEFAUT)]
    dossier_artefacts = sorties.get(
        "dossier_ablations_reentrainees", DOSSIER_ARTEFACTS_DEFAUT
    )
    dossier_modeles = sorties.get(
        "dossier_modeles_ablations", DOSSIER_MODELES_DEFAUT
    )
    variantes = []
    for variante in conf.get("variantes") or VARIANTES_DEFAUT:
        nom = str(variante["nom"])
        variantes.append(
            {
                "nom": nom,
                "libelle": str(variante.get("libelle", nom)),
                "reference": dict(reference),
                "surcharges": dict(variante.get("surcharges") or {}),
                "graines": list(graines),
                "artefact": f"{dossier_artefacts}/{nom}.json",
                "checkpoints": {
                    str(graine): f"{dossier_modeles}/{nom}_seed{graine}.pt"
                    for graine in graines
                },
            }
        )
    return variantes


def appliquer_surcharges(config_modele, variante):
    """Copie de la configuration modèle avec référence + surcharge appliquées.

    La référence T4 est d'abord posée dans ``entrainement`` (les clés ont
    disparu du model.yaml de main), puis l'unique surcharge de la variante.
    ``epoques_gel_encodeurs: "toutes"`` devient le nombre d'époques maximal,
    donc un gel qui ne se relâche jamais.
    """
    config = copy.deepcopy(config_modele)
    entrainement = config.setdefault("entrainement", {})
    entrainement.update(variante.get("reference") or {})
    surcharges = dict(variante.get("surcharges") or {})
    if surcharges.get("epoques_gel_encodeurs") == "toutes":
        surcharges["epoques_gel_encodeurs"] = int(
            entrainement.get("epoques", 40)
        )
    entrainement.update(surcharges)
    return config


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


def _stats_artefact(artefact):
    """Métriques d'une variante ré-entraînée, ou None si l'artefact est invalide."""
    try:
        agrege = artefact["prediction_agregee_test"]
        resume_test = artefact["resume"]["test"]
        return {
            "rmse_agrege_test": float(agrege["rmse"]),
            "mae_agrege_test": float(agrege["mae"]),
            "rmse_moyenne": float(resume_test["rmse"]["moyenne"]),
            "rmse_ecart_type": float(resume_test["rmse"]["ecart_type"]),
            "mae_moyenne": float(resume_test["mae"]["moyenne"]),
            "mae_ecart_type": float(resume_test["mae"]["ecart_type"]),
        }
    except (KeyError, TypeError, ValueError):
        return None


def charger_artefact_variante(chemin):
    """Charge l'artefact d'une variante ré-entraînée ; None si absent/invalide."""
    chemin = Path(chemin)
    if not chemin.exists():
        return None
    try:
        artefact = _charger_json(chemin)
    except (OSError, json.JSONDecodeError):
        return None
    if _stats_artefact(artefact) is None:
        return None
    return artefact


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


def _ligne_variante(variante, protocole_test, stats_proxy, complet_rmse):
    """Ligne d'une variante : artefact ré-entraîné si présent, sinon proxy."""
    artefact = charger_artefact_variante(variante["artefact"])
    if artefact is not None:
        ligne = _configuration(
            variante["libelle"],
            protocole_test,
            _stats_artefact(artefact),
            complet_rmse,
            "mesuré (ré-entraîné isolément, "
            f"{len(artefact.get('graines') or variante['graines'])} graines)",
        )
        ligne["source"] = "artefact_reentraine"
        ligne["artefact"] = variante["artefact"]
    else:
        ligne = _configuration(
            variante["libelle"],
            protocole_test,
            stats_proxy,
            complet_rmse,
            "proxy T4 (non ré-entraîné isolément)",
        )
        ligne["source"] = "proxy"
        ligne["artefact"] = None
    ligne["variante"] = variante["nom"]
    ligne["artefact_attendu"] = variante["artefact"]
    ligne["surcharges"] = variante["surcharges"]
    ligne["reference"] = variante["reference"]
    return ligne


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
    variantes = plan_variantes(params)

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
    ]
    # Variantes isolées : artefact ré-entraîné si présent, proxy sinon.
    for variante in variantes:
        configurations.append(
            _ligne_variante(variante, protocole_test, simple, complet_rmse)
        )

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
            "cette table (Partie C), y compris les variantes ré-entraînées "
            "(prediction_agregee_test de leur artefact)."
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
        "variantes_reentrainement": [
            {
                "nom": variante["nom"],
                "libelle": variante["libelle"],
                "reference": variante["reference"],
                "surcharges": variante["surcharges"],
                "graines": variante["graines"],
                "artefact_attendu": variante["artefact"],
                "checkpoints": variante["checkpoints"],
            }
            for variante in variantes
        ],
        "commande_reentrainement": (
            "python -m src.evaluation.ablations configs/params.yaml "
            "--reentrainer"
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

    lignes_variantes = [
        ligne for ligne in configurations if ligne.get("variante")
    ]
    proxys = [ligne for ligne in lignes_variantes if ligne["source"] == "proxy"]
    reentrainees = [
        ligne for ligne in lignes_variantes if ligne["source"] != "proxy"
    ]
    lignes.extend(
        [
            "",
            "## Lecture",
            "",
            "- Toutes les comparaisons sur le test officiel utilisent le même RMSE agrégé que les Parties A et F (prédiction moyennée sur les graines) ; la moyenne ± écart-type par graine reste fournie comme indicateur de variabilité.",
            "- Sans modalité B, le meilleur score disponible sur le test est celui du modèle unimodal A ; l'écart est calculé avec la même définition.",
            "- La comparaison sans modalité A utilise le leave-one-out sur les 15 jours image du train, pas le test officiel : aucun écart chiffré n'est donc affiché face au modèle complet.",
            "- La fusion tardive avec beta 0 est strictement équivalente à A dans l'implémentation existante.",
        ]
    )
    if reentrainees:
        lignes.append(
            "- Variantes ré-entraînées isolément (un seul composant modifié "
            "par rapport à la référence fusion simple T4 : modality_dropout "
            "0,1, poids_perte_auxiliaire 0,3, gel des encodeurs 5 époques) : "
            + ", ".join(ligne["configuration"] for ligne in reentrainees)
            + "."
        )
    if proxys:
        lignes.append(
            "- Variantes encore en proxy T4 (artefact de ré-entraînement "
            "absent, nombres de la fusion simple repris tels quels) : "
            + ", ".join(ligne["configuration"] for ligne in proxys)
            + ". Lancer `python -m src.evaluation.ablations "
            "configs/params.yaml --reentrainer` sur une machine avec torch "
            "et les données, puis relancer cette étape pour les mesurer."
        )
    lignes.append(
        f"- Graphique : `{plot_path.as_posix()}` (B seule exclue du graphique : autre protocole)."
    )
    sortie_md = Path(sorties["ablations_md"])
    sortie_md.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return sortie_json, sortie_md


def _resume_scores(par_graine, split):
    resume = {}
    for metrique in ("rmse", "mae"):
        valeurs = [ligne["scores"][split][metrique] for ligne in par_graine]
        resume[metrique] = {
            "moyenne": float(np.mean(valeurs)),
            "ecart_type": float(np.std(valeurs, ddof=0)),
        }
    return resume


def reentrainer_variantes(params, chemin_config, noms=None):
    """Ré-entraîne les variantes isolées (3 graines) et écrit leurs artefacts.

    Nécessite torch et les données préparées : à lancer sur la machine de
    réalisation. Réutilise ModeleFusionSimple et la boucle ``entrainer``
    (early stopping sur la validation) ; le test n'est évalué qu'une fois
    par graine, après l'entraînement, comme en Tâche 4. Renvoie la liste
    des chemins d'artefacts écrits.
    """
    try:
        import torch

        from src.data.dataset import MultimodalDataset
        from src.evaluation.evaluation import metriques
        from src.training.entrainement import entrainer
        from src.training.fusion_simple import ModeleFusionSimple, _extraire
    except ImportError as exc:
        raise RuntimeError(
            "Ré-entraînement des ablations impossible ici : torch ou les "
            f"modules d'entraînement sont absents ({exc}). Lancer "
            "`python -m src.evaluation.ablations configs/params.yaml "
            "--reentrainer` sur la machine disposant de torch et des "
            "données ; sans artefact, le tableau garde des proxys étiquetés."
        ) from exc

    racine = Path(chemin_config).resolve().parents[1]
    config_base = yaml.safe_load(
        (racine / "configs" / "model.yaml").read_text(encoding="utf-8")
    )
    variantes = plan_variantes(params)
    if noms:
        inconnues = set(noms) - {variante["nom"] for variante in variantes}
        if inconnues:
            raise ValueError(
                f"Variante(s) inconnue(s) : {sorted(inconnues)} "
                f"(connues : {[v['nom'] for v in variantes]})."
            )
        variantes = [v for v in variantes if v["nom"] in set(noms)]

    donnees = {
        split: _extraire(MultimodalDataset(split=split))
        for split in ("train", "validation", "test")
    }
    artefacts_ecrits = []
    for variante in variantes:
        config = appliquer_surcharges(config_base, variante)
        par_graine = []
        predictions_test = []
        for graine in variante["graines"]:
            parametres = dict(config["entrainement"])
            parametres["graine"] = graine
            modele = ModeleFusionSimple(config, graine)
            modele, historique, meilleur_epoch = entrainer(
                modele, donnees["train"], donnees["validation"], parametres
            )
            modele.eval()
            scores = {}
            for split in ("validation", "test"):
                X, y = donnees[split]
                with torch.no_grad():
                    prediction = modele(X)
                    score = metriques(prediction, y)
                scores[split] = {
                    "rmse": float(score["rmse"]),
                    "mae": float(score["mae"]),
                }
                if split == "test":
                    predictions_test.append(
                        prediction.detach().cpu().numpy().ravel()
                    )
            chemin_checkpoint = racine / variante["checkpoints"][str(graine)]
            chemin_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(modele.state_dict(), chemin_checkpoint)
            par_graine.append(
                {
                    "graine": graine,
                    "meilleur_epoch": meilleur_epoch,
                    "epoques": len(historique),
                    "scores": scores,
                    "checkpoint": variante["checkpoints"][str(graine)],
                }
            )
        y_test = donnees["test"][1].detach().cpu().numpy().ravel()
        prediction_agregee = np.mean(np.vstack(predictions_test), axis=0)
        erreurs = prediction_agregee - y_test
        artefact = {
            "variante": variante["nom"],
            "libelle": variante["libelle"],
            "protocole": (
                "ré-entraînement isolé de la fusion simple : un seul "
                "composant modifié par rapport à la référence T4, early "
                "stopping sur la validation, test évalué une fois par "
                "graine après entraînement"
            ),
            "reference": variante["reference"],
            "surcharges": variante["surcharges"],
            "entrainement_effectif": {
                cle: config["entrainement"].get(cle)
                for cle in (
                    "modality_dropout",
                    "poids_perte_auxiliaire",
                    "epoques_gel_encodeurs",
                    "epoques",
                    "patience",
                    "learning_rate",
                    "taille_lot",
                )
            },
            "graines": variante["graines"],
            "par_graine": par_graine,
            "resume": {
                split: _resume_scores(par_graine, split)
                for split in ("validation", "test")
            },
            "prediction_agregee_test": {
                "definition": (
                    "RMSE/MAE de la prédiction moyennée sur les graines "
                    "jour par jour (même définition que la Partie A)"
                ),
                "n": int(len(y_test)),
                "rmse": float(np.sqrt(np.mean(erreurs**2))),
                "mae": float(np.mean(np.abs(erreurs))),
            },
        }
        chemin_artefact = Path(variante["artefact"])
        if not chemin_artefact.is_absolute():
            chemin_artefact = racine / chemin_artefact
        chemin_artefact.parent.mkdir(parents=True, exist_ok=True)
        chemin_artefact.write_text(
            json.dumps(artefact, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        artefacts_ecrits.append(chemin_artefact)
    return artefacts_ecrits


def run(chemin_config, reentrainer=False, variantes=None):
    params = yaml.safe_load(Path(chemin_config).read_text(encoding="utf-8"))
    if reentrainer:
        for chemin in reentrainer_variantes(params, chemin_config, variantes):
            print("Artefact écrit :", chemin)
    return construire_ablations(params)


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(
        description="Ablations Tâche 5 (Partie C)."
    )
    parseur.add_argument("config", help="chemin de configs/params.yaml")
    parseur.add_argument(
        "--reentrainer",
        action="store_true",
        help=(
            "ré-entraîner d'abord les variantes isolées (torch + données "
            "requis), puis construire le tableau"
        ),
    )
    parseur.add_argument(
        "--variante",
        action="append",
        dest="variantes",
        help="variante à ré-entraîner (répétable ; défaut : toutes)",
    )
    arguments = parseur.parse_args()
    if arguments.variantes and not arguments.reentrainer:
        parseur.error("--variante suppose --reentrainer")
    try:
        json_path, md_path = run(
            arguments.config,
            reentrainer=arguments.reentrainer,
            variantes=arguments.variantes,
        )
    except RuntimeError as exc:
        sys.exit(str(exc))
    print("Ecrit :", json_path, md_path)
