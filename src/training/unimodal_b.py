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

from src import suivi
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


def _entrainer_tous_les_jours_image(X, y, graine, config):
    """Entraîne B sur les 15 jours image, cible centrée sur leur moyenne."""
    entr = config["entrainement"]
    epoques = int(config["entrainement_b"]["epoques"])
    moyenne = y.mean()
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
        perte = F.mse_loss(modele(X), y - moyenne)
        perte.backward()
        torch.nn.utils.clip_grad_norm_(
            modele.parameters(), float(entr["gradient_clip"])
        )
        optimiseur.step()
    modele.eval()
    return modele


def _evaluer_splits_officiels(modele):
    """Même découpage que les autres modèles. s vaut déjà 0 quand l'image manque."""
    splits = {}
    for nom in ("train", "validation", "test"):
        donnees = MultimodalDataset(split=nom)
        s = torch.tensor(donnees.donnees["s"].to_numpy(dtype=np.float32)).reshape(-1, 1)
        cible = donnees.donnees[CIBLE].to_numpy(dtype=np.float32)
        with torch.no_grad():
            prediction = modele(s).numpy().ravel()
        splits[nom] = {**_scores(prediction, cible), "n": int(len(cible))}
    return splits


def construire_resultats(model_config_path):
    config = _charger_yaml(model_config_path)
    donnees = MultimodalDataset(split="train").donnees
    images = donnees[donnees["a"] == 1].reset_index(drop=True)
    X = torch.tensor(images["s"].to_numpy(dtype=np.float32)).reshape(-1, 1)
    y = torch.tensor(images[CIBLE].to_numpy(dtype=np.float32)).reshape(-1, 1)
    cible = y.numpy().ravel()
    n = len(cible)
    dossier_modeles = Path(model_config_path).resolve().parents[1] / "models"
    dossier_modeles.mkdir(exist_ok=True)

    par_graine = []
    par_graine_officiel = []
    for graine in GRAINES:
        pred = _leave_one_out(X, y, graine, config)
        par_graine.append({"graine": graine, "scores": _scores(pred, cible)})
        modele = _entrainer_tous_les_jours_image(X, y, graine, config)
        splits = _evaluer_splits_officiels(modele)
        par_graine_officiel.append({"graine": graine, "splits": splits})
        torch.save(modele.state_dict(), dossier_modeles / f"unimodal_b_seed{graine}.pt")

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
        "test_officiel": {
            "protocole": (
                "mêmes splits train/validation/test ; sans image, s = 0 "
                "(le réseau tourne quand même)"
            ),
            "par_graine": par_graine_officiel,
            "resume": {
                nom: {
                    "rmse": _stats(
                        [g["splits"][nom]["rmse"] for g in par_graine_officiel]
                    ),
                    "mae": _stats(
                        [g["splits"][nom]["mae"] for g in par_graine_officiel]
                    ),
                }
                for nom in ("train", "validation", "test")
            },
        },
    }


def run(chemin_config):
    params = _charger_yaml(chemin_config)
    model_config_path = Path(chemin_config).resolve().parent / "model.yaml"
    resultat = construire_resultats(model_config_path)
    parametres_b = {
        "evaluation": resultat["evaluation"],
        "jours_image": resultat["jours_image"],
        "epoques_fixes": resultat["epoques_fixes"],
        "nombre_parametres": resultat["nombre_parametres"],
    }
    for g in resultat["par_graine"]:
        officiel = next(
            item
            for item in resultat["test_officiel"]["par_graine"]
            if item["graine"] == g["graine"]
        )
        chemin_modele = (
            Path(chemin_config).resolve().parents[1]
            / "models"
            / f"unimodal_b_seed{g['graine']}.pt"
        )
        suivi.enregistrer_resume(
            params,
            "unimodal-B",
            g["graine"],
            parametres_b,
            {
                "loo_rmse": g["scores"]["rmse"],
                "loo_mae": g["scores"]["mae"],
                "test_rmse": officiel["splits"]["test"]["rmse"],
                "test_mae": officiel["splits"]["test"]["mae"],
            },
            artefacts=[model_config_path, chemin_modele],
        )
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
