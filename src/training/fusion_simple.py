"""Partie B : fusion simple par concatenation [h_A ; h_B ; a] -> 1, 3 graines.

Meme decoupage, meme metrique, meme boucle d'entrainement que le modele A.
L'entree est un tenseur de 5 colonnes : 3 valeurs A, s, a.
Le test est evalue une seule fois par graine, apres l'entrainement.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from src.data.dataset import MultimodalDataset
from src.evaluation.evaluation import metriques
from src.models.multimodal import compter_parametres, construire_modele
from src.training.entrainement import entrainer

SPLITS = ("train", "validation", "test")
GRAINES = (42, 43, 44)


class ModeleFusionSimple(nn.Module):
    """Enveloppe : decoupe l'entree (N, 5) puis appelle le modele multimodal."""

    def __init__(self, config, graine):
        super().__init__()
        self.modele = construire_modele(config, fusion="concatenation", graine=graine)

    def forward(self, x):
        return self.modele(x[:, :3], x[:, 3:4], x[:, 4:5])


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def _extraire(dataset):
    n = len(dataset)
    x_a = torch.stack([dataset[i]["modalites"]["A"] for i in range(n)])
    s = torch.tensor(dataset.donnees["s"].to_numpy(dtype=np.float32)).reshape(-1, 1)
    a = torch.tensor(dataset.donnees["a"].to_numpy(dtype=np.float32)).reshape(-1, 1)
    y = torch.stack([dataset[i]["cible"] for i in range(n)])
    return torch.cat([x_a, s, a], dim=1), y


def _stats(valeurs):
    return {
        "moyenne": float(np.mean(valeurs)),
        "ecart_type": float(np.std(valeurs, ddof=0)),
    }


def construire_resultats(model_config_path):
    config = _charger_yaml(model_config_path)
    donnees = {nom: _extraire(MultimodalDataset(split=nom)) for nom in SPLITS}

    par_graine = []
    for graine in GRAINES:
        parametres = dict(config["entrainement"])
        parametres["graine"] = graine
        modele = ModeleFusionSimple(config, graine)
        modele, historique, meilleur_epoch = entrainer(
            modele, donnees["train"], donnees["validation"], parametres
        )
        modele.eval()
        scores = {}
        for nom in SPLITS:  # le test est calcule en dernier
            X, y = donnees[nom]
            with torch.no_grad():
                m = metriques(modele(X), y)
            scores[nom] = {"rmse": float(m["rmse"]), "mae": float(m["mae"])}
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
        "modele": "fusion-simple",
        "nombre_parametres": compter_parametres(ModeleFusionSimple(config, 42)),
        "graines": list(GRAINES),
        "resume": resume,
        "par_graine": par_graine,
    }


def run(chemin_config):
    params = _charger_yaml(chemin_config)
    model_config_path = Path(chemin_config).resolve().parent / "model.yaml"
    resultat = construire_resultats(model_config_path)
    sortie = Path(params["sorties"]["fusion_simple"])
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(
        json.dumps(resultat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return sortie


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.training.fusion_simple <chemin_config>")
    print("Ecrit :", run(sys.argv[1]))
