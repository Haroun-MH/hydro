# ruff: noqa: E501
"""Sélection du modèle final de la Tâche 5, Partie F."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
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


def _charger_json(chemin):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def taille_checkpoint(chemin):
    return chemin.stat().st_size


def benchmark(modele, entree, repetitions=100):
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


def construire_selection(params, params_path):
    racine = Path(params_path).resolve().parents[1]
    model_config_path = racine / "configs" / "model.yaml"
    config = _charger_yaml(model_config_path)
    sorties = params["sorties"]
    dossier_modeles = racine / "models"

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

    evaluation = _charger_json(sorties["evaluation_rigoureuse_json"])
    unimodal_a = _charger_json(sorties["unimodal_a"])
    fusion_simple = _charger_json(sorties["fusion_simple"])
    fusion_retenue = _charger_json(sorties["fusion_retenue"])

    def modele_benchmark(nom):
        graine = 42
        if nom == "unimodal_a":
            modele = _charger_unimodal_a(config, dossier_modeles / "unimodal_a_seed42.pt")
            entree = x_a
        elif nom == "fusion_simple":
            modele = _charger_fusion_simple(config, graine, dossier_modeles / "fusion_simple_seed42.pt")
            entree = torch.cat([x_a, s, a], dim=1)
        else:
            modele = _charger_fusion_retenue(config, graine, dossier_modeles / "fusion_retenue_seed42.pt")
            entree = (x_a, s, a)
        p50, p95 = benchmark(modele, entree)
        return {
            "p50_ms": p50,
            "p95_ms": p95,
            "taille_octets": taille_checkpoint(dossier_modeles / f"{nom.replace('_', '_')}_seed42.pt"),
            "nombre_parametres": (
                unimodal_a["nombre_parametres"] if nom == "unimodal_a"
                else fusion_simple["nombre_parametres"] if nom == "fusion_simple"
                else fusion_retenue["nombre_parametres"]
            ),
        }

    benchmarks = {
        "unimodal_a": modele_benchmark("unimodal_a"),
        "fusion_simple": modele_benchmark("fusion_simple"),
        "fusion_retenue": modele_benchmark("fusion_retenue"),
    }

    candidats = ["unimodal_a", "fusion_simple", "fusion_retenue"]
    performances = {
        candidat: float(evaluation["modeles"][candidat]["prediction_agregee"]["metriques"]["rmse"])
        for candidat in candidats
    }
    tailles = {candidat: benchmarks[candidat]["nombre_parametres"] for candidat in candidats}
    p95 = {candidat: benchmarks[candidat]["p95_ms"] for candidat in candidats}

    def normaliser(valeurs):
        mini = min(valeurs.values())
        maxi = max(valeurs.values())
        if maxi == mini:
            return {cle: 0.0 for cle in valeurs}
        return {cle: (valeurs[cle] - mini) / (maxi - mini) for cle in valeurs}

    rp = normaliser(performances)
    rt = normaliser(tailles)
    rl = normaliser(p95)
    scores = {
        candidat: 1.0 - (0.50 * rp[candidat] + 0.20 * rt[candidat] + 0.30 * rl[candidat])
        for candidat in candidats
    }
    modele_final = max(scores, key=scores.get)

    resultats = {
        "criteres": {
            "performance_rmse": 0.50,
            "taille_parametres": 0.20,
            "latence_p95": 0.30,
            "sens": "score plus eleve = meilleur",
        },
        "performance_rmse_test": performances,
        "taille_nombre_parametres": tailles,
        "benchmarks_cpu": benchmarks,
        "scores_normalises": scores,
        "modele_final": modele_final,
        "justification": (
            "Sélection pondérée sur RMSE test, nombre de paramètres et latence CPU p95. "
            "La fusion retenue est conservée si elle maximise le score global."
        ),
    }

    sortie_json = Path(sorties["selection_json"])
    sortie_json.parent.mkdir(parents=True, exist_ok=True)
    sortie_json.write_text(json.dumps(resultats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    model_card = [
        "# Model card — modèle final Tâche 5",
        "",
        "## Usage prévu",
        "- Prévision du niveau d'eau à Ablon à J+1.",
        "- Entrées : niveau Ablon J, débit amont J, pluie précédente.",
        "- Modalité satellite optionnelle : indicateur scalaire Sentinel s.",
        "",
        "## Modèle sélectionné",
        f"- Modèle : `{modele_final}`",
        f"- Score de sélection : {scores[modele_final]:.4f}",
        f"- RMSE test : {performances[modele_final]:.4f} m",
        f"- Nombre de paramètres : {tailles[modele_final]}",
        "",
        "## Données",
        "- Train : 2007-2019.",
        "- Validation : 2020-2022.",
        "- Test : 2023-2024, n=687.",
        "- 15 jours image dans le train uniquement.",
        "",
        "## Performances",
        "",
        "| Modèle | RMSE test (m) | Paramètres | p50 CPU (ms) | p95 CPU (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for candidat in candidats:
        benchmark_c = benchmarks[candidat]
        model_card.append(
            f"| {candidat} | {performances[candidat]:.4f} | {tailles[candidat]} | "
            f"{benchmark_c['p50_ms']:.4f} | {benchmark_c['p95_ms']:.4f} |"
        )
    model_card.extend([
        "",
        "## Robustesse",
        "- Bruit normalisé sur la modalité A testé à 0-100 %.",
        "- Masquage A/B testé à 0-100 %.",
        "- Aucun jour image dans le test : robustesse B limitée.",
        "- Décalage annuel analysé entre 2023 et 2024.",
        "",
        "## Explicabilité",
        "- Valeurs de Shapley exactes sur les 15 jours image du train.",
        "- Importance par permutation sur la modalité A.",
        "- Tests de fidélité et sanity check inclus dans les rapports T5.",
        "",
        "## Limites et risques",
        "- Une seule station.",
        "- Peu de scènes réelles et forte rareté des images.",
        "- Évaluation B hors test.",
        "- Risque de dégradation sous distributions hydrologiques nouvelles.",
        "- Le modèle ne remplace pas l'avis d'un opérateur.",
        "",
        "## Recommandation de déploiement",
        "- Déployer uniquement avec surveillance des données, seuils de dérive et bascule vers le modèle unimodal A si la modalité B devient instable.",
    ])
    sortie_card = Path(sorties["model_card_md"])
    sortie_card.write_text("\n".join(model_card) + "\n", encoding="utf-8")

    # Copie/recommandation du checkpoint final comme artefact versionné localement.
    source = dossier_modeles / f"{modele_final}_seed42.pt"
    sortie_modele = racine / "models" / "modele_final_t5.pt"
    sortie_modele.write_bytes(source.read_bytes())
    resultats["modele_final_checkpoint"] = sortie_modele.as_posix()

    # Enregistrement MLflow à la fin de l'étape, sans toucher au test.
    run_id = suivi.enregistrer(
        params,
        {
            "modele_final": modele_final,
            "seed_final": 42,
            "critere_performance_poids": 0.50,
            "critere_taille_poids": 0.20,
            "critere_latence_poids": 0.30,
        },
        {
            "rmse_test": performances[modele_final],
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
        source=str(sortie_modele),
        run_id=run_id,
        description="Modèle final sélectionné à partir de Tâche 5.",
    )
    resultats["mlflow"] = {
        "run_id": run_id,
        "registered_model_name": nom_registre,
        "model_version": str(version.version),
    }

    sortie_json.write_text(json.dumps(resultats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return sortie_json, sortie_card


def run(chemin_config):
    params = _charger_yaml(chemin_config)
    return construire_selection(params, chemin_config)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.evaluation.selection_modele <chemin_config>")
    json_path, card_path = run(sys.argv[1])
    print("Ecrit :", json_path, card_path)
