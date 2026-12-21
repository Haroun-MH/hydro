"""Partie B : modele unimodal A (encodeur A + tete A), 3 graines.

Meme decoupage, meme metrique (RMSE, MAE en metres) et meme boucle
d'entrainement que les references simples. Le test n'est evalue qu'une
fois par graine, apres l'entrainement (early stopping sur la validation).
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from src import suivi
from src.data.dataset import MultimodalDataset
from src.evaluation.evaluation import metriques
from src.models.encoders import EncodeurA
from src.models.heads import TeteA
from src.models.multimodal import compter_parametres
from src.training.entrainement import entrainer

SPLITS = ("train", "validation", "test")
GRAINES = (42, 43, 44)


class ModeleUnimodalA(nn.Module):
    """Encodeur A suivi de la tete A (meme architecture que dans la fusion)."""

    def __init__(self, config):
        super().__init__()
        a = config["modalites"]["A"]
        t = config["tetes"]["A"]
        self.encodeur = EncodeurA(a["entrees"], a["cache"], a["dropout"])
        self.tete = TeteA(t["entree"], t["sortie"])

    def forward(self, x):
        return self.tete(self.encodeur(x))


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def _extraire(dataset):
    X = torch.stack([dataset[i]["modalites"]["A"] for i in range(len(dataset))])
    y = torch.stack([dataset[i]["cible"] for i in range(len(dataset))])
    return X, y


def _stats(valeurs):
    return {
        "moyenne": float(np.mean(valeurs)),
        "ecart_type": float(np.std(valeurs, ddof=0)),
    }


def construire_resultats(model_config_path):
    config = _charger_yaml(model_config_path)

    # Configuration generale utilisee pour le suivi MLflow.
    suivi_config_path = Path(model_config_path).resolve().parent / "params.yaml"
    suivi_config = _charger_yaml(suivi_config_path)

    donnees = {nom: _extraire(MultimodalDataset(split=nom)) for nom in SPLITS}

    par_graine = []

    for graine in GRAINES:
        parametres = dict(config["entrainement"])
        parametres["graine"] = graine

        torch.manual_seed(graine)

        modele = ModeleUnimodalA(config)

        modele, historique, meilleur_epoch = entrainer(
            modele,
            donnees["train"],
            donnees["validation"],
            parametres,
        )

        modele.eval()
        scores = {}

        # Evaluation de chaque split apres l'entrainement.
        # Le test n'intervient pas dans l'early stopping.
        for nom in SPLITS:
            X, y = donnees[nom]

            with torch.no_grad():
                m = metriques(modele(X), y)

            scores[nom] = {
                "rmse": float(m["rmse"]),
                "mae": float(m["mae"]),
            }

        # Sauvegarde du meilleur modele puis enregistrement dans MLflow.
        dossier_modeles = Path(model_config_path).resolve().parents[1] / "models"
        dossier_modeles.mkdir(exist_ok=True)
        chemin_modele = dossier_modeles / f"unimodal_a_seed{graine}.pt"
        torch.save(modele.state_dict(), chemin_modele)
        suivi.enregistrer_entrainement(
            suivi_config,
            "unimodal-A",
            graine,
            parametres,
            historique,
            scores,
            artefacts=[chemin_modele, model_config_path],
        )

        par_graine.append(
            {
                "graine": graine,
                "meilleur_epoch": meilleur_epoch,
                "epoques": len(historique),
                "temps_par_epoque_s": float(
                    np.mean([h["duree_s"] for h in historique])
                ),
                "scores": scores,
                "historique": historique,
            }
        )

    resume = {
        nom: {
            "rmse": _stats([g["scores"][nom]["rmse"] for g in par_graine]),
            "mae": _stats([g["scores"][nom]["mae"] for g in par_graine]),
        }
        for nom in SPLITS
    }

    return {
        "modele": "unimodal-A",
        "nombre_parametres": compter_parametres(ModeleUnimodalA(config)),
        "graines": list(GRAINES),
        "resume": resume,
        "par_graine": par_graine,
    }


def run(chemin_config):
    params = _charger_yaml(chemin_config)

    model_config_path = Path(chemin_config).resolve().parent / "model.yaml"

    resultat = construire_resultats(model_config_path)

    sortie = Path(params["sorties"]["unimodal_a"])
    sortie.parent.mkdir(parents=True, exist_ok=True)

    sortie.write_text(
        json.dumps(resultat, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return sortie


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.training.unimodal <chemin_config>")

    print("Ecrit :", run(sys.argv[1]))
