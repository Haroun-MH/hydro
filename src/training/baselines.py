"""Construit les baselines simples et écrit reports/baselines_simples.json.

Les deux baselines utilisent le même découpage officiel et la même métrique :
RMSE (principale) et MAE (secondaire).
"""

import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.alignment.alignement import attribuer_split
from src.data.dataset import MultimodalDataset
from src.evaluation.evaluation import metriques
from src.training.entrainement import entrainer

RACINE = Path(__file__).resolve().parents[2]


def _charger_yaml(chemin):
    with Path(chemin).open("r", encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def _extraire(donnees):
    X = torch.stack([d["modalites"]["A"] for d in donnees])
    y = torch.stack([d["cible"] for d in donnees])
    return X, y


def _metriques_persistance(tableau, decoupage):
    dates = pd.to_datetime(tableau["input_date"], errors="raise")
    splits = attribuer_split(dates, decoupage)
    sous_test = tableau.loc[splits == "test"]
    pred = sous_test["ablon_level_today_m"].to_numpy(dtype=float)
    cible = sous_test["target_ablon_level_m_tomorrow"].to_numpy(dtype=float)
    pred_tensor = torch.tensor(pred, dtype=torch.float32).reshape(-1, 1)
    cible_tensor = torch.tensor(cible, dtype=torch.float32).reshape(-1, 1)
    return metriques(pred_tensor, cible_tensor)


def construire_resultats(params_path, model_config_path):
    params = _charger_yaml(params_path)
    model_config = _charger_yaml(model_config_path)
    decoupage = params["validation"]["decoupage"]

    table_path = RACINE / decoupage["chemin_table_entrainement"]
    tableau = pd.read_csv(table_path)
    met_perso = _metriques_persistance(tableau, decoupage)

    ds_train = MultimodalDataset(split="train")
    ds_val = MultimodalDataset(split="validation")
    ds_test = MultimodalDataset(split="test")
    X_train, y_train = _extraire(ds_train)
    X_val, y_val = _extraire(ds_val)
    X_test, y_test = _extraire(ds_test)

    modele = torch.nn.Linear(X_train.shape[1], 1)
    config_entrainement = model_config["entrainement"]
    modele, historique, meilleur_epoch = entrainer(
        modele,
        (X_train, y_train),
        (X_val, y_val),
        config_entrainement,
    )

    with torch.no_grad():
        prediction_test = modele(X_test)
    met_reg = metriques(prediction_test, y_test)
    nb_parametres = sum(p.numel() for p in modele.parameters())

    resultat = {
        "baselines": [
            {
                "nom": "persistance",
                "rmse": met_perso["rmse"],
                "mae": met_perso["mae"],
            },
            {
                "nom": "regression_lineaire",
                "rmse": met_reg["rmse"],
                "mae": met_reg["mae"],
                "nombre_parametres": nb_parametres,
            },
        ],
        "regression_lineaire": {
            "meilleur_epoch": meilleur_epoch,
            "epoques": len(historique),
            "historique": historique,
        },
    }
    return resultat


def run(chemin_config):
    params = _charger_yaml(chemin_config)
    model_config_path = Path(chemin_config).resolve().parent / "model.yaml"
    resultat = construire_resultats(chemin_config, model_config_path)

    sortie = Path(params["sorties"]["baselines_simples"])
    sortie.parent.mkdir(parents=True, exist_ok=True)
    with sortie.open("w", encoding="utf-8") as fichier:
        json.dump(resultat, fichier, ensure_ascii=False, indent=2)
        fichier.write("\n")
    return sortie


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.training.baselines <chemin_config>")
    run(sys.argv[1])
