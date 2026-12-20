"""Boucle d'entraînement avec early stopping.

La boucle utilise les paramètres de configs/model.yaml : graine, nombre
d'époques, taille de lot, learning rate, weight decay, patience et gradient
clip. Elle évalue sur la validation à chaque époque et garde le meilleur
point de contrôle.
"""

import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from src.evaluation.evaluation import rmse


def _iter_batches(X, y, taille_lot):
    n = X.shape[0]
    for debut in range(0, n, taille_lot):
        x = X[debut : debut + taille_lot]
        yy = y[debut : debut + taille_lot]
        yield x, yy


def _fixer_graine(graine):
    """Fixe la graine partout : Python, NumPy et torch."""
    graine = int(graine)
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)


def entrainer(modele, dtrain, dval, parametres):
    """Entraîne le modèle sur dtrain et early-stops sur dval.

    dtrain et dval sont des tuples (X, y), avec y de forme (N, 1).
    Renvoie le modèle restauré au meilleur point de contrôle, l'historique
    des époques et l'époche du meilleur point.
    """
    taille_lot = int(parametres["taille_lot"])
    _fixer_graine(parametres["graine"])
    if parametres.get("perte", "mse") != "mse":
        raise ValueError("Seule la perte 'mse' est supportée par cette boucle.")

    optimiseur = torch.optim.Adam(
        modele.parameters(),
        lr=float(parametres["learning_rate"]),
        weight_decay=float(parametres["weight_decay"]),
    )
    clip = float(parametres.get("gradient_clip", 1.0))
    patience = int(parametres["patience"])
    epochs_max = int(parametres["epoques"])

    meilleure_rmse = float("inf")
    meilleur_epoch = None
    meilleur_etat = None
    historique = []
    patience_actuelle = 0

    for epoch in range(1, epochs_max + 1):
        debut = time.perf_counter()
        modele.train()
        total_perte = 0.0
        nb_exemples = 0

        for x_batch, y_batch in _iter_batches(dtrain[0], dtrain[1], taille_lot):
            optimiseur.zero_grad()
            prediction = modele(x_batch)
            perte = F.mse_loss(prediction, y_batch)
            perte.backward()
            torch.nn.utils.clip_grad_norm_(modele.parameters(), clip)
            optimiseur.step()
            total_perte += perte.item() * len(x_batch)
            nb_exemples += len(x_batch)

        perte_epoch = total_perte / nb_exemples if nb_exemples else 0.0

        modele.eval()
        predictions_val = []
        with torch.no_grad():
            for x_batch, _ in _iter_batches(dval[0], dval[1], taille_lot):
                predictions_val.append(modele(x_batch))
        prediction_val = torch.cat(predictions_val, dim=0)
        rmse_val = rmse(prediction_val, dval[1])

        duree = time.perf_counter() - debut
        historique.append(
            {
                "epoch": epoch,
                "perte": perte_epoch,
                "rmse": rmse_val,
                "duree_s": duree,
            }
        )

        if rmse_val < meilleure_rmse:
            meilleure_rmse = rmse_val
            meilleur_epoch = epoch
            meilleur_etat = {
                key: value.detach().clone()
                for key, value in modele.state_dict().items()
            }
            patience_actuelle = 0
        else:
            patience_actuelle += 1

        if patience_actuelle >= patience:
            break

    if meilleur_etat is not None:
        modele.load_state_dict(meilleur_etat)

    return modele, historique, meilleur_epoch
