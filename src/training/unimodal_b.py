"""Partie B : modele unimodal B (indicateur image s -> tete 1-8-1).

Seulement 15 jours ont une image, tous dans le train (0 en validation et en
test). Evaluation par validation croisee leave-one-out sur ces 15 jours, avec
un nombre d'epoques fixe (pas d'early stopping : pas de jour image hors train).
La cible est centree sur la moyenne des jours d'entrainement du pli.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from src.data.dataset import CIBLE, MultimodalDataset
from src.models.encoders import EncodeurB
from src.models.heads import TeteB
from src.models.multimodal import compter_parametres

GRAINES = (42, 43, 44)


class ModeleUnimodalB(nn.Module):
    """Encodeur B (1 -> 8) suivi de la tete B (8 -> 1)."""

    def __init__(self, config):
        super().__init__()
        b = config["modalites"]["B"]
        t = config["tetes"]["B"]
        self.encodeur = EncodeurB(b["entrees"], b["cache"])
        self.tete = TeteB(t["entree"], t["sortie"])

    def forward(self, x):
        return self.tete(self.encodeur(x))


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def _scores(prediction, cible):
    erreur = np.asarray(prediction) - np.asarray(cible)
    return {
        "rmse": float(np.sqrt(np.mean(erreur**2))),
        "mae": float(np.mean(np.abs(erreur))),
    }


def _stats(valeurs):
    return {
        "moyenne": float(np.mean(valeurs)),
        "ecart_type": float(np.std(valeurs, ddof=0)),
    }


def _leave_one_out(X, y, graine, config):
    entr = config["entrainement"]
    epoques = int(config["entrainement_b"]["epoques"])
    n = len(y)
    predictions = np.zeros(n)
    for i in range(n):
        garde = torch.arange(n) != i
        moyenne = y[garde].mean()
        torch.manual_seed(graine)
        modele = ModeleUnimodalB(config)
        optimiseur = torch.optim.Adam(
            modele.parameters(),
            lr=float(entr["learning_rate"]),
            weight_decay=float(entr["weight_decay"]),
        )
        modele.train()
        for _ in range(epoques):
            optimiseur.zero_grad()
            perte = F.mse_loss(modele(X[garde]), y[garde] - moyenne)
            perte.backward()
            torch.nn.utils.clip_grad_norm_(
                modele.parameters(), float(entr["gradient_clip"])
            )
            optimiseur.step()
        modele.eval()
        with torch.no_grad():
            predictions[i] = float(modele(X[i : i + 1]) + moyenne)
    return predictions


def construire_resultats(model_config_path):
    config = _charger_yaml(model_config_path)
    donnees = MultimodalDataset(split="train").donnees
    images = donnees[donnees["a"] == 1].reset_index(drop=True)
    X = torch.tensor(images["s"].to_numpy(dtype=np.float32)).reshape(-1, 1)
    y = torch.tensor(images[CIBLE].to_numpy(dtype=np.float32)).reshape(-1, 1)
    cible = y.numpy().ravel()
    n = len(cible)

    par_graine = []
    for graine in GRAINES:
        pred = _leave_one_out(X, y, graine, config)
        par_graine.append({"graine": graine, "scores": _scores(pred, cible)})

    pred_moyenne = np.array([np.delete(cible, i).mean() for i in range(n)])
    pred_persistance = images["ablon_level_today_m"].to_numpy(dtype=float)

    return {
        "modele": "unimodal-B",
        "evaluation": "leave-one-out sur les jours image du train",
        "jours_image": n,
        "dates": images["input_date"].tolist(),
        "valeurs_s_suspectes": images.loc[images["s"] >= 0.99, "input_date"].tolist(),
        "nombre_parametres": compter_parametres(ModeleUnimodalB(config)),
        "epoques_fixes": int(config["entrainement_b"]["epoques"]),
        "graines": list(GRAINES),
        "resume": {
            "rmse": _stats([g["scores"]["rmse"] for g in par_graine]),
            "mae": _stats([g["scores"]["mae"] for g in par_graine]),
        },
        "references_memes_jours": {
            "moyenne_des_autres_jours": _scores(pred_moyenne, cible),
            "persistance": _scores(pred_persistance, cible),
        },
        "par_graine": par_graine,
    }


def run(chemin_config):
    params = _charger_yaml(chemin_config)
    model_config_path = Path(chemin_config).resolve().parent / "model.yaml"
    resultat = construire_resultats(model_config_path)
    sortie = Path(params["sorties"]["unimodal_b"])
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(
        json.dumps(resultat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return sortie


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.training.unimodal_b <chemin_config>")
    print("Ecrit :", run(sys.argv[1]))
