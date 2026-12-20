"""Métriques d'évaluation des prévisions.

Le RMSE est la métrique principale ; le MAE est secondaire.
Les deux sont en mètres.
"""

import numpy as np


def _as_vecteurs(pred, cible):
    pred_np = pred.detach().cpu().flatten().numpy()
    cible_np = cible.detach().cpu().flatten().numpy()
    return pred_np, cible_np


def rmse(pred, cible):
    pred_np, cible_np = _as_vecteurs(pred, cible)
    erreur = pred_np - cible_np
    return float(np.sqrt(np.mean(erreur**2)))


def mae(pred, cible):
    pred_np, cible_np = _as_vecteurs(pred, cible)
    return float(np.mean(np.abs(pred_np - cible_np)))


def metriques(pred, cible):
    return {"rmse": rmse(pred, cible), "mae": mae(pred, cible)}
