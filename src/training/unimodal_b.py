"""Partie B : modele unimodal B (indicateur image s -> tete 1-8-1).

Seulement 15 jours ont une image, tous dans le train (0 en validation et en
test). Evaluation par validation croisee leave-one-out sur ces 15 jours, avec
un nombre d'epoques fixe (pas d'early stopping : pas de jour image hors train).
La cible est centree sur la moyenne des jours d'entrainement du pli.

Centrage : les poids de B prédisent ``y - moyenne(y_image)``. Le décalage
``decalage_b`` (= ``moyenne_cible_b``) est donc stocké dans le modèle comme
buffer, persisté dans chaque checkpoint, et rajouté par ``forward`` : toute
sortie de B est en mètres. Ne jamais utiliser la sortie brute sans décalage
(c'était le bug : prédictions B autour de 0 au lieu d'environ 4,2 m).
"""

import json
import math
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


def _decalage_b_config(config):
    """Décalage explicite de la config, ou None s'il n'y est pas."""
    reglages = config.get("entrainement_b") or {}
    if "decalage_b" in reglages:
        return float(reglages["decalage_b"])
    if "moyenne_cible_b" in reglages:
        return float(reglages["moyenne_cible_b"])
    return None


class ModeleUnimodalB(nn.Module):
    """Encodeur B (1 -> 8) suivi de la tete B (8 -> 1), sortie en mètres.

    ``decalage_b`` est la moyenne de la cible des jours image ayant servi à
    centrer l'entraînement. Il est rajouté dans ``forward`` et persisté dans
    le ``state_dict`` (buffer, pas un paramètre appris).
    """

    def __init__(self, config, decalage_b=None):
        super().__init__()
        b = config["modalites"]["B"]
        t = config["tetes"]["B"]
        self.encodeur = EncodeurB(b["entrees"], b["cache"])
        self.tete = TeteB(t["entree"], t["sortie"])
        if decalage_b is None:
            decalage_b = _decalage_b_config(config)
        decalage_b = 0.0 if decalage_b is None else float(decalage_b)
        if not math.isfinite(decalage_b):
            raise ValueError("decalage_b doit être fini.")
        self.register_buffer("decalage_b", torch.tensor(decalage_b))

    def predire_brut(self, x):
        """Sortie centrée, sans décalage (diagnostic uniquement, pas des m)."""
        return self.tete(self.encodeur(x))

    def forward(self, x):
        return self.predire_brut(x) + self.decalage_b


def charger_modele_b(config, chemin, decalage_b=None):
    """Charge un checkpoint B, anciens formats compris.

    Nouveaux checkpoints : le buffer ``decalage_b`` est dans le state_dict
    (ou, si le fichier est un dict ``{"state_dict": ..., "decalage_b": ...}``,
    dans les métadonnées). Anciens checkpoints sans décalage : il faut le
    fournir explicitement (``decalage_b=...``, moyenne de la cible sur les
    jours image du train) ou le mettre dans la config ; à défaut on lève une
    erreur plutôt que de retomber silencieusement sur 0, qui est le bug.
    """
    charge = torch.load(chemin, map_location="cpu")
    metadonnees = {}
    etat = charge
    if isinstance(charge, dict) and "state_dict" in charge:
        etat = charge["state_dict"]
        metadonnees = charge
    explicite = decalage_b
    if explicite is None:
        explicite = metadonnees.get(
            "decalage_b", metadonnees.get("moyenne_cible_b")
        )
    if explicite is None and "decalage_b" not in etat:
        explicite = _decalage_b_config(config)
    if explicite is None and "decalage_b" not in etat:
        raise ValueError(
            f"Checkpoint B ancien sans decalage_b ({chemin}) : fournir "
            "decalage_b=moyenne de la cible sur les jours image du train, "
            "sinon les prédictions B restent centrées autour de 0."
        )
    modele = ModeleUnimodalB(config, decalage_b=explicite)
    incompatible = modele.load_state_dict(etat, strict=False)
    manquantes = set(incompatible.missing_keys) - {"decalage_b"}
    if manquantes or incompatible.unexpected_keys:
        raise ValueError(
            f"Chargement impossible de {chemin} : manquantes="
            f"{sorted(manquantes)}, inattendues={incompatible.unexpected_keys}."
        )
    if explicite is not None:
        with torch.no_grad():
            modele.decalage_b.fill_(float(explicite))
    modele.eval()
    return modele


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
        # Décalage du pli : forward renvoie des mètres, la perte ci-dessous
        # contre y (non centrée) est identique à l'ancienne perte centrée.
        modele = ModeleUnimodalB(config, decalage_b=float(moyenne))
        optimiseur = torch.optim.Adam(
            modele.parameters(),
            lr=float(entr["learning_rate"]),
            weight_decay=float(entr["weight_decay"]),
        )
        modele.train()
        for _ in range(epoques):
            optimiseur.zero_grad()
            perte = F.mse_loss(modele(X[garde]), y[garde])
            perte.backward()
            torch.nn.utils.clip_grad_norm_(
                modele.parameters(), float(entr["gradient_clip"])
            )
            optimiseur.step()
        modele.eval()
        with torch.no_grad():
            predictions[i] = float(modele(X[i : i + 1]))
    return predictions


def _entrainer_tous_les_jours_image(X, y, graine, config):
    """Entraîne B sur les 15 jours image, cible centrée sur leur moyenne."""
    entr = config["entrainement"]
    epoques = int(config["entrainement_b"]["epoques"])
    moyenne = y.mean()
    torch.manual_seed(graine)
    modele = ModeleUnimodalB(config, decalage_b=float(moyenne))
    optimiseur = torch.optim.Adam(
        modele.parameters(),
        lr=float(entr["learning_rate"]),
        weight_decay=float(entr["weight_decay"]),
    )
    modele.train()
    for _ in range(epoques):
        optimiseur.zero_grad()
        perte = F.mse_loss(modele(X), y)
        perte.backward()
        torch.nn.utils.clip_grad_norm_(
            modele.parameters(), float(entr["gradient_clip"])
        )
        optimiseur.step()
    modele.eval()
    return modele


def _evaluer_splits_officiels(modele):
    """Même découpage que les autres modèles. s vaut déjà 0 quand l'image manque.

    ``modele`` inclut son décalage de centrage (forward en mètres) : sans
    cela, le RMSE officiel valait environ la moyenne de la cible (~4,24 m).
    """
    splits = {}
    for nom in ("train", "validation", "test"):
        donnees = MultimodalDataset(split=nom)
        s = torch.tensor(donnees.donnees["s"].to_numpy(dtype=np.float32)).reshape(-1, 1)
        cible = donnees.donnees[CIBLE].to_numpy(dtype=np.float32)
        with torch.no_grad():
            prediction = modele(s).numpy().ravel()
        splits[nom] = {
            **_scores(prediction, cible),
            "n": int(len(cible)),
            "jours_image": int((donnees.donnees["a"] == 1).sum()),
            "decalage_b": float(modele.decalage_b),
        }
    return splits


def construire_resultats(model_config_path):
    config = _charger_yaml(model_config_path)
    donnees = MultimodalDataset(split="train").donnees
    images = donnees[donnees["a"] == 1].reset_index(drop=True)
    X = torch.tensor(images["s"].to_numpy(dtype=np.float32)).reshape(-1, 1)
    y = torch.tensor(images[CIBLE].to_numpy(dtype=np.float32)).reshape(-1, 1)
    cible = y.numpy().ravel()
    n = len(cible)
    moyenne_cible_b = float(cible.mean()) if n else 0.0
    dossier_modeles = Path(model_config_path).resolve().parents[1] / "models"
    dossier_modeles.mkdir(exist_ok=True)

    par_graine = []
    par_graine_officiel = []
    for graine in GRAINES:
        pred = _leave_one_out(X, y, graine, config)
        par_graine.append({"graine": graine, "scores": _scores(pred, cible)})
        modele = _entrainer_tous_les_jours_image(X, y, graine, config)
        splits = _evaluer_splits_officiels(modele)
        par_graine_officiel.append(
            {
                "graine": graine,
                "decalage_b": float(modele.decalage_b),
                "moyenne_cible_b": moyenne_cible_b,
                "splits": splits,
            }
        )
        torch.save(modele.state_dict(), dossier_modeles / f"unimodal_b_seed{graine}.pt")

    pred_moyenne = np.array([np.delete(cible, i).mean() for i in range(n)])
    pred_persistance = images["ablon_level_today_m"].to_numpy(dtype=float)

    return {
        "modele": "unimodal-B",
        "evaluation": "leave-one-out sur les jours image du train",
        "jours_image": n,
        "decalage_b": moyenne_cible_b,
        "moyenne_cible_b": moyenne_cible_b,
        "centrage_cible": (
            "B est entraîné sur y - moyenne_cible_b ; decalage_b "
            "(= moyenne_cible_b) est stocké dans chaque checkpoint et "
            "rajouté à toute prédiction B (sortie en mètres)."
        ),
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
        "decalage_b": resultat["decalage_b"],
        "moyenne_cible_b": resultat["moyenne_cible_b"],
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
