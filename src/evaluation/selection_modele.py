# ruff: noqa: E501
"""Sélection du modèle final de la Tâche 5, Partie F.

Le score de décision ne contient **aucun score de test** : il combine le
RMSE de validation (artefacts T4, repli explicite documenté si absent), la
robustesse au bruit sur la modalité A (``reports/robustesse_t5.json`` si
présent), la complexité (nombre de paramètres) et la latence CPU p95. Le
RMSE test de l'évaluation rigoureuse n'est reporté qu'à titre d'information
(``performance_rmse_test``), après la décision.

Le modèle livré est l'ensemble des graines : tous les checkpoints
``models/modele_final_t5_seed<graine>.pt`` plus un manifeste
``models/modele_final_t5_manifest.json`` décrivant l'agrégation (moyenne
des prédictions), cohérent avec les métriques agrégées reportées. Tous les
chemins écrits dans les artefacts sont relatifs à la racine du dépôt.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

# Dépendances lourdes tolérantes : les fonctions pures de score et de model
# card restent testables sans torch/mlflow ; construire_selection échoue
# alors avec un message clair.
try:
    import torch
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    from src import suivi
    from src.data.dataset import MultimodalDataset
    from src.evaluation.predictions import (
        _charger_fusion_retenue,
        _charger_fusion_simple,
        _charger_unimodal_a,
        _extraire_observations,
    )

    _ERREUR_DEPENDANCES = None
except ImportError as _exc:  # pragma: no cover - dépend de l'environnement
    torch = MlflowClient = MlflowException = suivi = None
    MultimodalDataset = None
    _charger_fusion_retenue = _charger_fusion_simple = None
    _charger_unimodal_a = _extraire_observations = None
    _ERREUR_DEPENDANCES = _exc

CANDIDATS = ["unimodal_a", "fusion_simple", "fusion_retenue"]
GRAINES_DEFAUT = [42, 43, 44]
POIDS_DEFAUT = {
    "performance_validation": 0.40,
    "robustesse": 0.25,
    "complexite_parametres": 0.15,
    "latence_p95": 0.20,
}


def _exiger_dependances():
    if _ERREUR_DEPENDANCES is not None:
        raise RuntimeError(
            "Sélection du modèle impossible ici : torch, mlflow ou les "
            f"modules de prédiction sont absents ({_ERREUR_DEPENDANCES}). "
            "Lancer cette étape sur la machine disposant de torch, des "
            "données et des checkpoints."
        )


def _charger_json(chemin):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def _resoudre(chemin, racine):
    """Chemin d'artefact à lire : relatif à la racine si besoin."""
    chemin = Path(chemin)
    if chemin.is_absolute() or chemin.exists():
        return chemin
    return Path(racine) / chemin


def _charger_json_optionnel(chemin, racine):
    chemin_resolu = _resoudre(chemin, racine)
    if not chemin_resolu.exists():
        return None
    return _charger_json(chemin_resolu)


def taille_checkpoint(chemin):
    return chemin.stat().st_size


def benchmark(modele, entree, repetitions=100):
    _exiger_dependances()
    modele.eval()
    for _ in range(20):
        with torch.no_grad():
            modele(*entree) if isinstance(entree, tuple) else modele(entree)
    durees = []
    for _ in range(repetitions):
        debut = time.perf_counter_ns()
        with torch.no_grad():
            modele(*entree) if isinstance(entree, tuple) else modele(entree)
        durees.append((time.perf_counter_ns() - debut) / 1_000_000)
    return float(np.percentile(durees, 50)), float(np.percentile(durees, 95))


def chemin_relatif(chemin, racine):
    """Chemin relatif à la racine du dépôt, en notation POSIX (jamais absolu)."""
    return Path(os.path.relpath(Path(chemin), Path(racine))).as_posix()


def empreinte_fichier(chemin):
    """SHA-256 d'un fichier, ou None s'il est absent."""
    chemin = Path(chemin)
    if not chemin.exists():
        return None
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def extraire_performances_validation(rapports, rapport_optimisation=None,
                                    candidats=CANDIDATS):
    """RMSE de validation par candidat, depuis les artefacts (jamais le test).

    Source principale : ``resume.validation.rmse.moyenne`` des rapports T4
    (moyenne sur les graines). Repli explicite, si un rapport T4 manque :
    la confirmation validation du meilleur essai Optuna pour **tous** les
    candidats (comparaison homogène, mais ce sont alors les configurations
    optimisées, pas forcément les checkpoints livrés — avertissement). Si
    aucune source complète n'existe, les valeurs manquantes valent None et
    le critère performance sera écarté du score (poids renormalisés),
    plutôt que de recourir au RMSE test.
    """
    avertissements = []

    def depuis_t4(candidat):
        rapport = (rapports or {}).get(candidat) or {}
        valeur = (
            ((rapport.get("resume") or {}).get("validation") or {})
            .get("rmse", {})
            .get("moyenne")
        )
        return float(valeur) if valeur is not None else None

    def depuis_optimisation(candidat):
        bloc = (
            ((rapport_optimisation or {}).get("configurations") or {})
            .get(candidat, {})
            .get("confirmation_validation", {})
            .get("resume", {})
            .get("rmse_validation", {})
            .get("moyenne")
        )
        return float(bloc) if bloc is not None else None

    valeurs_t4 = {candidat: depuis_t4(candidat) for candidat in candidats}
    if all(valeur is not None for valeur in valeurs_t4.values()):
        return {
            "valeurs": valeurs_t4,
            "sources": {
                candidat: "resume.validation.rmse.moyenne (rapport T4)"
                for candidat in candidats
            },
            "avertissements": avertissements,
        }
    valeurs_opt = {
        candidat: depuis_optimisation(candidat) for candidat in candidats
    }
    if all(valeur is not None for valeur in valeurs_opt.values()):
        avertissements.append(
            "RMSE de validation T4 absent pour au moins un candidat : repli "
            "sur la confirmation validation des meilleurs essais Optuna "
            "(configurations optimisées, pas nécessairement les checkpoints "
            "livrés)."
        )
        return {
            "valeurs": valeurs_opt,
            "sources": {
                candidat: (
                    "confirmation_validation.resume.rmse_validation.moyenne "
                    "(optimisation_t5.json, repli)"
                )
                for candidat in candidats
            },
            "avertissements": avertissements,
        }
    valeurs = {}
    sources = {}
    for candidat in candidats:
        if valeurs_t4[candidat] is not None:
            valeurs[candidat] = valeurs_t4[candidat]
            sources[candidat] = "resume.validation.rmse.moyenne (rapport T4)"
        elif valeurs_opt[candidat] is not None:
            valeurs[candidat] = valeurs_opt[candidat]
            sources[candidat] = (
                "confirmation_validation (optimisation_t5.json, repli)"
            )
        else:
            valeurs[candidat] = None
            sources[candidat] = "absente"
    avertissements.append(
        "RMSE de validation incomplet : le critère performance sera écarté "
        "du score de sélection (poids renormalisés). Le RMSE test n'est "
        "jamais utilisé comme repli."
    )
    return {
        "valeurs": valeurs,
        "sources": sources,
        "avertissements": avertissements,
    }


def extraire_robustesse(rapport_robustesse, candidats=CANDIDATS):
    """Dégradation moyenne du RMSE sous bruit gaussien sur la modalité A.

    Moyenne, sur les intensités > 0 de ``bruit_modalite_a_resume``, de
    (RMSE moyen à cette intensité - RMSE moyen sans bruit), par candidat.
    Plus petit = plus robuste. Valeurs None si le rapport est absent ou
    incomplet : le critère est alors écarté du score.
    """
    definition = (
        "dégradation moyenne du RMSE (m) sous bruit gaussien sur A, "
        "intensités > 0, par rapport à l'intensité 0 "
        "(bruit_modalite_a_resume de robustesse_t5.json)"
    )
    if not rapport_robustesse:
        return {
            "valeurs": {candidat: None for candidat in candidats},
            "definition": definition,
            "avertissements": [
                "Rapport de robustesse absent : critère robustesse écarté "
                "du score (poids renormalisés)."
            ],
        }
    par_modele = {}
    for ligne in rapport_robustesse.get("bruit_modalite_a_resume") or []:
        if ligne.get("modele") in candidats and ligne.get("rmse_moyenne") is not None:
            # Les lignes sont répétées par graine avec la même moyenne.
            par_modele.setdefault(ligne["modele"], {})[
                float(ligne["intensite"])
            ] = float(ligne["rmse_moyenne"])
    valeurs = {}
    for candidat in candidats:
        courbe = par_modele.get(candidat) or {}
        if 0.0 not in courbe or len(courbe) < 2:
            valeurs[candidat] = None
            continue
        degradations = [
            rmse - courbe[0.0]
            for intensite, rmse in courbe.items()
            if intensite > 0
        ]
        valeurs[candidat] = float(np.mean(degradations))
    avertissements = []
    if any(valeur is None for valeur in valeurs.values()):
        avertissements.append(
            "Robustesse incomplète dans robustesse_t5.json : critère "
            "robustesse écarté du score (poids renormalisés)."
        )
    return {
        "valeurs": valeurs,
        "definition": definition,
        "avertissements": avertissements,
    }


def calculer_scores(valeurs_par_critere, poids):
    """Score pondéré min-max (plus élevé = meilleur), critères incomplets écartés.

    ``valeurs_par_critere`` : {critère: {candidat: valeur ou None}} — toutes
    les valeurs sont à minimiser. Un critère dont une valeur manque est
    écarté et les poids restants sont renormalisés à somme 1.
    """
    if any(float(p) < 0 for p in poids.values()):
        raise ValueError("Les poids de sélection doivent être positifs ou nuls.")
    candidats = []
    for valeurs in valeurs_par_critere.values():
        for candidat in valeurs:
            if candidat not in candidats:
                candidats.append(candidat)
    retenus = {}
    ecartes = []
    for critere, valeurs in valeurs_par_critere.items():
        if float(poids.get(critere, 0.0)) <= 0:
            ecartes.append(critere)
            continue
        if any(valeurs.get(candidat) is None for candidat in candidats):
            ecartes.append(critere)
            continue
        retenus[critere] = {c: float(valeurs[c]) for c in candidats}
    if not retenus:
        raise ValueError("Aucun critère de sélection complet : score impossible.")
    total_poids = sum(float(poids[critere]) for critere in retenus)
    poids_effectifs = {
        critere: float(poids[critere]) / total_poids for critere in retenus
    }
    normalises = {}
    for critere, valeurs in retenus.items():
        mini, maxi = min(valeurs.values()), max(valeurs.values())
        if maxi == mini:
            normalises[critere] = {candidat: 0.0 for candidat in candidats}
        else:
            normalises[critere] = {
                candidat: (valeurs[candidat] - mini) / (maxi - mini)
                for candidat in candidats
            }
    scores = {
        candidat: 1.0
        - sum(
            poids_effectifs[critere] * normalises[critere][candidat]
            for critere in retenus
        )
        for candidat in candidats
    }
    return {
        "scores": scores,
        "poids_effectifs": poids_effectifs,
        "normalises": normalises,
        "criteres_ecartes": ecartes,
    }


def construire_manifeste_ensemble(modele_final, graines, dossier="models"):
    """Manifeste de l'ensemble livré : un checkpoint par graine + agrégation."""
    return {
        "type": "ensemble_graines",
        "modele": modele_final,
        "graines": [int(g) for g in graines],
        "checkpoints": [
            {
                "graine": int(graine),
                "chemin": f"{dossier}/modele_final_t5_seed{graine}.pt",
                "checkpoint_source": f"{dossier}/{modele_final}_seed{graine}.pt",
            }
            for graine in graines
        ],
        "agregation": (
            "moyenne arithmétique des prédictions des graines, jour par "
            "jour (même agrégation que les métriques reportées)"
        ),
    }


def _fmt(valeur, decimales=4):
    if valeur is None:
        return "n/a"
    return f"{float(valeur):.{decimales}f}"


def rediger_model_card(contexte):
    """Model card Markdown à partir d'un contexte déjà calculé (fonction pure)."""
    final = contexte["modele_final"]
    lignes = [
        "# Model card — modèle final Tâche 5",
        "",
        "## Usage prévu",
        "- Prévision du niveau d'eau à Ablon à J+1.",
        "- Entrées : niveau Ablon J, débit amont J, pluie précédente.",
        "- Modalité satellite optionnelle : indicateur scalaire Sentinel s.",
        "",
        "## Modèle sélectionné",
        f"- Modèle : `{final}`",
        f"- Score de sélection : {contexte['scores'][final]:.4f} "
        "(plus élevé = meilleur ; aucun score de test dans la décision)",
        "- Critères et poids effectifs : "
        + ", ".join(
            f"{critere} {poids:.2f}"
            for critere, poids in contexte["poids_effectifs"].items()
        )
        + ".",
        f"- RMSE validation (décision) : "
        f"{_fmt(contexte['performance_validation'].get(final))} m "
        f"(source : {contexte['sources_validation'].get(final)}).",
        f"- RMSE test (rapporté après décision, hors score) : "
        f"{_fmt(contexte['performance_test'].get(final))} m "
        "(prédiction moyennée sur les graines).",
        f"- Nombre de paramètres : {contexte['tailles'][final]}",
        f"- Livraison : ensemble des graines {contexte['manifeste']['graines']} "
        f"(manifeste `{contexte['chemin_manifeste']}`) ; agrégation : "
        f"{contexte['manifeste']['agregation']}.",
        "- Checkpoints livrés : "
        + ", ".join(
            f"`{entree['chemin']}` (graine {entree['graine']})"
            for entree in contexte["manifeste"]["checkpoints"]
        )
        + ".",
        "",
        "## Données",
        "- Train : 2007-2019.",
        "- Validation : 2020-2022.",
        "- Test : 2023-2024, n=687.",
        "- 15 jours image dans le train uniquement ; aucun en validation/test.",
        f"- Version des données : `{contexte['version_donnees']['dvc_lock']}` "
        f"SHA-256 `{contexte['version_donnees']['dvc_lock_sha256']}`.",
        "",
        "## Performances par candidat",
        "",
        "| Modèle | RMSE validation (m) | Robustesse : dégradation bruit A (m) | Paramètres | p50 CPU (ms) | p95 CPU (ms) | Score | RMSE test rapporté (m) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for candidat in contexte["candidats"]:
        bench = contexte["benchmarks"][candidat]
        lignes.append(
            f"| {candidat} | {_fmt(contexte['performance_validation'].get(candidat))} "
            f"| {_fmt(contexte['robustesse'].get(candidat))} "
            f"| {contexte['tailles'][candidat]} "
            f"| {_fmt(bench['p50_ms'])} | {_fmt(bench['p95_ms'])} "
            f"| {contexte['scores'][candidat]:.4f} "
            f"| {_fmt(contexte['performance_test'].get(candidat))} |"
        )
    lignes.extend(
        [
            "",
            "Latence mesurée par checkpoint (une graine) ; l'ensemble livré "
            "enchaîne les graines, soit environ autant de fois cette latence.",
            "",
            f"## Performances par sous-groupe — {final} (test, rapporté)",
            "",
            "### Par régime de niveau",
            "",
            "| Régime | n | RMSE (m) | MAE (m) | Biais (m) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for regime, bloc in (contexte.get("par_regime") or {}).items():
        if bloc.get("n", 0) == 0:
            continue
        lignes.append(
            f"| {regime} | {bloc['n']} | {_fmt(bloc.get('rmse'))} "
            f"| {_fmt(bloc.get('mae'))} | {_fmt(bloc.get('biais'))} |"
        )
    lignes.extend(
        [
            "",
            "### Par année",
            "",
            "| Année | n | RMSE (m) | MAE (m) | Biais (m) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for annee, bloc in (contexte.get("par_annee") or {}).items():
        if bloc.get("n", 0) == 0:
            continue
        lignes.append(
            f"| {annee} | {bloc['n']} | {_fmt(bloc.get('rmse'))} "
            f"| {_fmt(bloc.get('mae'))} | {_fmt(bloc.get('biais'))} |"
        )
    lignes.extend(
        [
            "",
            "## Robustesse",
            f"- Terme du score : {contexte['definition_robustesse']}.",
            "- Bruit normalisé sur la modalité A testé à 0-100 % ; masquage "
            "A/B testé à 0-100 % ; décalage annuel 2023 vs 2024 analysé.",
            "- Limite : ces courbes sont mesurées sur le test ; le terme de "
            "robustesse du score hérite de cette limite (aucune courbe "
            "équivalente sur la validation n'est disponible).",
            "- Aucun jour image dans le test : robustesse B limitée.",
            "",
            "## Explicabilité",
            "- Valeurs de Shapley exactes sur les 15 jours image du train.",
            "- Importance par permutation sur la modalité A.",
            "- Tests de fidélité et sanity check inclus dans les rapports T5.",
            "",
            "## Limites et risques",
            "- Une seule station.",
            "- Peu de scènes réelles et forte rareté des images ; aucun gain "
            "multimodal n'est démontré sur validation/test.",
            "- Évaluation B hors test.",
            "- Risque de dégradation sous distributions hydrologiques nouvelles.",
            "- Le modèle ne remplace pas l'avis d'un opérateur.",
        ]
    )
    if contexte.get("avertissements"):
        lignes.extend(["", "## Avertissements de sélection"])
        lignes.extend(f"- {message}" for message in contexte["avertissements"])
    lignes.extend(
        [
            "",
            "## Recommandation de déploiement",
            "- Déployer uniquement avec surveillance des données, seuils de dérive et bascule vers le modèle unimodal A si la modalité B devient instable.",
            "",
        ]
    )
    return "\n".join(lignes)


def construire_selection(params, params_path):
    _exiger_dependances()
    racine = Path(params_path).resolve().parents[1]
    model_config_path = racine / "configs" / "model.yaml"
    config = _charger_yaml(model_config_path)
    sorties = params["sorties"]
    dossier_modeles = racine / "models"
    conf_selection = params.get("selection") or {}
    graines = [int(g) for g in conf_selection.get("graines", GRAINES_DEFAUT)]
    poids = {**POIDS_DEFAUT, **(conf_selection.get("poids") or {})}

    dataset_test = MultimodalDataset(
        split="test",
        params_path=params_path,
        model_config_path=model_config_path,
        normalization_path=racine / "configs" / "normalization.json",
        table_path=racine / params["validation"]["decoupage"]["chemin_table_entrainement"],
        index_path=racine / sorties["fusion_index"],
    )
    observations = _extraire_observations(dataset_test)
    x_a = observations["x_a"][:1]
    s = observations["s"][:1]
    a = observations["a"][:1]

    evaluation = _charger_json(_resoudre(sorties["evaluation_rigoureuse_json"], racine))
    rapports = {
        "unimodal_a": _charger_json_optionnel(sorties["unimodal_a"], racine),
        "fusion_simple": _charger_json_optionnel(sorties["fusion_simple"], racine),
        "fusion_retenue": _charger_json_optionnel(sorties["fusion_retenue"], racine),
    }
    rapport_optimisation = _charger_json_optionnel(
        sorties.get("optimisation_json", "reports/optimisation_t5.json"), racine
    )
    rapport_robustesse = _charger_json_optionnel(
        sorties.get("robustesse_json", "reports/robustesse_t5.json"), racine
    )

    def modele_benchmark(nom):
        graine = graines[0]
        if nom == "unimodal_a":
            modele = _charger_unimodal_a(
                config, dossier_modeles / f"unimodal_a_seed{graine}.pt"
            )
            entree = x_a
        elif nom == "fusion_simple":
            modele = _charger_fusion_simple(
                config, graine, dossier_modeles / f"fusion_simple_seed{graine}.pt"
            )
            entree = torch.cat([x_a, s, a], dim=1)
        else:
            modele = _charger_fusion_retenue(
                config, graine, dossier_modeles / f"fusion_retenue_seed{graine}.pt"
            )
            entree = (x_a, s, a)
        p50, p95 = benchmark(modele, entree)
        rapport = rapports.get(nom) or {}
        if rapport.get("nombre_parametres") is None:
            raise ValueError(
                f"nombre_parametres absent du rapport de {nom} : "
                "impossible de calculer le critère complexité."
            )
        return {
            "p50_ms": p50,
            "p95_ms": p95,
            "taille_octets": taille_checkpoint(
                dossier_modeles / f"{nom}_seed{graine}.pt"
            ),
            "nombre_parametres": rapport["nombre_parametres"],
            "graine_benchmark": graine,
        }

    benchmarks = {candidat: modele_benchmark(candidat) for candidat in CANDIDATS}
    tailles = {c: benchmarks[c]["nombre_parametres"] for c in CANDIDATS}
    p95 = {c: benchmarks[c]["p95_ms"] for c in CANDIDATS}

    performance = extraire_performances_validation(
        rapports, rapport_optimisation, CANDIDATS
    )
    robustesse = extraire_robustesse(rapport_robustesse, CANDIDATS)
    avertissements = performance["avertissements"] + robustesse["avertissements"]

    valeurs_par_critere = {
        "performance_validation": performance["valeurs"],
        "robustesse": robustesse["valeurs"],
        "complexite_parametres": tailles,
        "latence_p95": p95,
    }
    bilan_scores = calculer_scores(valeurs_par_critere, poids)
    scores = bilan_scores["scores"]
    modele_final = max(scores, key=scores.get)

    # Test : rapporté seulement, jamais dans la décision.
    performance_test = {
        candidat: float(
            evaluation["modeles"][candidat]["prediction_agregee"]["metriques"]["rmse"]
        )
        for candidat in CANDIDATS
    }
    bloc_final = evaluation["modeles"][modele_final]
    version_donnees = {
        "dvc_lock": "dvc.lock",
        "dvc_lock_sha256": empreinte_fichier(racine / "dvc.lock"),
    }
    if version_donnees["dvc_lock_sha256"] is None:
        avertissements.append(
            "dvc.lock absent : version des données non identifiable par hash."
        )

    manifeste = construire_manifeste_ensemble(modele_final, graines)
    manifeste["version_donnees"] = version_donnees
    manifeste["score_selection"] = scores[modele_final]
    chemin_manifeste_relatif = sorties.get(
        "manifeste_modele_final_json", "models/modele_final_t5_manifest.json"
    )
    chemin_manifeste = _resoudre(chemin_manifeste_relatif, racine)
    # Copie de tous les checkpoints de l'ensemble (graines cohérentes avec
    # les métriques agrégées), chemins relatifs dans les artefacts.
    dossier_modeles.mkdir(parents=True, exist_ok=True)
    for entree in manifeste["checkpoints"]:
        source = racine / entree["checkpoint_source"]
        destination = racine / entree["chemin"]
        destination.write_bytes(source.read_bytes())
    chemin_manifeste.parent.mkdir(parents=True, exist_ok=True)
    chemin_manifeste.write_text(
        json.dumps(manifeste, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    chemin_manifeste_relatif = chemin_relatif(chemin_manifeste, racine)

    resultats = {
        "criteres": {
            **poids,
            "sens": "score plus eleve = meilleur",
            "note": (
                "Décision sans score de test : performance = RMSE de "
                "validation, robustesse = dégradation sous bruit A, "
                "complexité = nombre de paramètres, latence = p95 CPU."
            ),
        },
        "poids_effectifs": bilan_scores["poids_effectifs"],
        "criteres_ecartes": bilan_scores["criteres_ecartes"],
        "criteres_valeurs": valeurs_par_critere,
        "criteres_normalises": bilan_scores["normalises"],
        "performance_rmse_validation": performance["valeurs"],
        "sources_performance_validation": performance["sources"],
        "robustesse_degradation_bruit_a": robustesse["valeurs"],
        "definition_robustesse": robustesse["definition"],
        "performance_rmse_test": performance_test,
        "taille_nombre_parametres": tailles,
        "benchmarks_cpu": benchmarks,
        "scores_normalises": scores,
        "modele_final": modele_final,
        "decision": {
            "base": (
                "score pondéré validation + robustesse + complexité + "
                "latence (voir criteres_valeurs et poids_effectifs)"
            ),
            "test_utilise_pour_decision": False,
            "test_rapporte_seulement": True,
        },
        "justification": (
            "Sélection pondérée sur RMSE de validation, robustesse au bruit "
            "A, nombre de paramètres et latence CPU p95 ; le RMSE test est "
            "rapporté après décision et n'entre pas dans le score. Le "
            "modèle livré est l'ensemble des graines décrit par le manifeste."
        ),
        "avertissements": avertissements,
        "performances_par_sous_groupe": {
            "modele": modele_final,
            "par_regime": bloc_final.get("par_regime"),
            "par_annee": bloc_final.get("par_annee"),
            "source": sorties["evaluation_rigoureuse_json"],
        },
        "version_donnees": version_donnees,
        "manifeste_ensemble": manifeste,
        "modele_final_checkpoints": manifeste["checkpoints"],
        "modele_final_checkpoint": chemin_manifeste_relatif,
    }

    sortie_json = Path(sorties["selection_json"])
    sortie_json.parent.mkdir(parents=True, exist_ok=True)
    sortie_json.write_text(
        json.dumps(resultats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    contexte_card = {
        "candidats": CANDIDATS,
        "modele_final": modele_final,
        "scores": scores,
        "poids_effectifs": bilan_scores["poids_effectifs"],
        "performance_validation": performance["valeurs"],
        "sources_validation": performance["sources"],
        "performance_test": performance_test,
        "robustesse": robustesse["valeurs"],
        "definition_robustesse": robustesse["definition"],
        "tailles": tailles,
        "benchmarks": benchmarks,
        "manifeste": manifeste,
        "chemin_manifeste": chemin_manifeste_relatif,
        "version_donnees": version_donnees,
        "par_regime": bloc_final.get("par_regime"),
        "par_annee": bloc_final.get("par_annee"),
        "avertissements": avertissements,
    }
    sortie_card = Path(sorties["model_card_md"])
    sortie_card.parent.mkdir(parents=True, exist_ok=True)
    sortie_card.write_text(rediger_model_card(contexte_card), encoding="utf-8")

    # Enregistrement MLflow à la fin de l'étape, sans toucher au test pour
    # décider (le RMSE test n'est loggé qu'à titre de rapport).
    run_id = suivi.enregistrer(
        params,
        {
            "modele_final": modele_final,
            "graines_ensemble": ",".join(str(g) for g in graines),
            **{
                f"poids_{critere}": poids_effectif
                for critere, poids_effectif in bilan_scores[
                    "poids_effectifs"
                ].items()
            },
        },
        {
            "rmse_validation": performance["valeurs"][modele_final]
            if performance["valeurs"][modele_final] is not None
            else float("nan"),
            "rmse_test_rapporte": performance_test[modele_final],
            "robustesse_degradation_bruit_a": robustesse["valeurs"][modele_final]
            if robustesse["valeurs"][modele_final] is not None
            else float("nan"),
            "p50_cpu_ms": benchmarks[modele_final]["p50_ms"],
            "p95_cpu_ms": benchmarks[modele_final]["p95_ms"],
            "nombre_parametres": tailles[modele_final],
            "score_selection": scores[modele_final],
        },
    )

    nom_registre = "hydro-t5-final"
    client = MlflowClient()
    try:
        client.create_registered_model(nom_registre)
    except MlflowException as exc:
        if "already exists" not in str(exc).lower():
            raise
    version = client.create_model_version(
        name=nom_registre,
        source=str(chemin_manifeste.resolve()),
        run_id=run_id,
        description=(
            "Ensemble des graines du modèle final sélectionné en Tâche 5 "
            "(manifeste JSON, chemins relatifs au dépôt)."
        ),
    )
    resultats["mlflow"] = {
        "run_id": run_id,
        "registered_model_name": nom_registre,
        "model_version": str(version.version),
    }

    sortie_json.write_text(
        json.dumps(resultats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return sortie_json, sortie_card


def run(chemin_config):
    params = _charger_yaml(chemin_config)
    return construire_selection(params, chemin_config)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.evaluation.selection_modele <chemin_config>")
    try:
        json_path, card_path = run(sys.argv[1])
    except RuntimeError as exc:
        sys.exit(str(exc))
    print("Ecrit :", json_path, card_path)
