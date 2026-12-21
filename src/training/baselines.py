"""Construit les baselines simples et ecrit reports/baselines_simples.json.

Chaque baseline est evaluee sur train, validation et test (RMSE et MAE en metres,
plus le nombre d'echantillons). L'early stopping utilise la validation seulement.
Les scores du test sont calcules en dernier, une seule fois par modele final.
"""

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.dataset import CIBLE, MultimodalDataset
from src.evaluation.evaluation import metriques
from src.training.entrainement import entrainer

RACINE = Path(__file__).resolve().parents[2]
SPLITS = ("train", "validation", "test")


def _charger_yaml(chemin):
    with Path(chemin).open("r", encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def _tenseur(valeurs):
    return torch.tensor(np.asarray(valeurs, dtype=np.float32)).reshape(-1, 1)


def _scores(prediction, cible):
    m = metriques(_tenseur(prediction), _tenseur(cible))
    return {"rmse": float(m["rmse"]), "mae": float(m["mae"]), "n": int(len(cible))}


def _extraire(dataset):
    X = torch.stack([dataset[i]["modalites"]["A"] for i in range(len(dataset))])
    y = torch.stack([dataset[i]["cible"] for i in range(len(dataset))])
    return X, y


def construire_resultats(params_path, model_config_path):
    model_config = _charger_yaml(model_config_path)

    datasets = {nom: MultimodalDataset(split=nom) for nom in SPLITS}
    donnees = {nom: _extraire(ds) for nom, ds in datasets.items()}
    X_train, y_train = donnees["train"]
    X_val, y_val = donnees["validation"]

    # 1) Persistance : demain = aujourd'hui (aucun apprentissage)
    persistance = {
        nom: _scores(
            ds.donnees["ablon_level_today_m"].to_numpy(),
            ds.donnees[CIBLE].to_numpy(),
        )
        for nom, ds in datasets.items()
    }

    # 2) Regression lineaire entrainee (early stopping sur la VALIDATION)
    params_lin = {
        **model_config["entrainement"],
        **model_config.get("entrainement_lineaire", {}),
    }
    modele = torch.nn.Linear(X_train.shape[1], 1)
    modele, historique, meilleur_epoch = entrainer(
        modele, (X_train, y_train), (X_val, y_val), params_lin
    )
    modele.eval()
    lineaire = {}
    for nom in SPLITS:
        X, y = donnees[nom]
        with torch.no_grad():
            prediction = modele(X).numpy().ravel()
        lineaire[nom] = _scores(prediction, y.numpy().ravel())

    # 3) Regression lineaire exacte : moindres carres sur le train seul, avec biais
    def _augmente(X):
        return np.hstack([np.ones((len(X), 1)), X.numpy()])

    coefficients, *_ = np.linalg.lstsq(
        _augmente(X_train), y_train.numpy().ravel(), rcond=None
    )
    exacte = {}
    for nom in SPLITS:
        X, y = donnees[nom]
        prediction = _augmente(X) @ coefficients
        exacte[nom] = _scores(prediction, y.numpy().ravel())

    return {
        "baselines": [
            {"nom": "persistance", "nombre_parametres": 0, "splits": persistance},
            {
                "nom": "regression_lineaire",
                "nombre_parametres": sum(p.numel() for p in modele.parameters()),
                "splits": lineaire,
            },
            {
                "nom": "regression_lineaire_exacte",
                "nombre_parametres": int(len(coefficients)),
                "splits": exacte,
            },
        ],
        "regression_lineaire": {
            "meilleur_epoch": meilleur_epoch,
            "epoques": len(historique),
            "historique": historique,
        },
    }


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
    print("Ecrit :", run(sys.argv[1]))
