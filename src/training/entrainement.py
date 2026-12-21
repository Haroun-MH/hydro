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


def _memoire_rss_mb():
    """Mémoire RSS du processus, en Mo."""
    try:
        import psutil

        return float(psutil.Process().memory_info().rss / (1024 * 1024))
    except Exception:
        return 0.0


def _optimiseur(modele, parametres):
    """Adam avec un taux plus faible pour les paramètres d'encodeur."""
    lr = float(parametres["learning_rate"])
    lr_encodeur = float(parametres.get("learning_rate_encodeur", lr))
    encodeur, reste = [], []
    for nom, poids in modele.named_parameters():
        if "encodeur" in nom:
            encodeur.append(poids)
        else:
            reste.append(poids)
    groupes = []
    if reste:
        groupes.append({"params": reste, "lr": lr})
    if encodeur:
        groupes.append({"params": encodeur, "lr": lr_encodeur})
    return (
        torch.optim.Adam(groupes, weight_decay=float(parametres["weight_decay"])),
        encodeur,
    )


def entrainer(modele, dtrain, dval, parametres, callback_epoch=None):
    """Entraîne le modèle sur dtrain et early-stops sur dval.

    dtrain et dval sont des tuples (X, y), avec y de forme (N, 1).
    Renvoie le modèle restauré au meilleur point de contrôle, l'historique
    des époques et l'époche du meilleur point. Si callback_epoch est fourni,
    il est appelé après chaque validation avec (epoch, rmse_val).
    """
    taille_lot = int(parametres["taille_lot"])
    _fixer_graine(parametres["graine"])
    if parametres.get("perte", "mse") != "mse":
        raise ValueError("Seule la perte 'mse' est supportée par cette boucle.")

    optimiseur, poids_encodeur = _optimiseur(modele, parametres)
    planificateur = None
    if parametres.get("planificateur_lr", False):
        planificateur = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiseur, mode="min", factor=0.5, patience=max(1, int(parametres["patience"]) // 2)
        )
    precision_mixte = bool(parametres.get("precision_mixte", False)) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=precision_mixte) if precision_mixte else None
    clip = float(parametres.get("gradient_clip", 1.0))
    patience = int(parametres["patience"])
    epochs_max = int(parametres["epoques"])
    gel = int(parametres.get("epoques_gel_encodeurs", 0))
    poids_aux = float(parametres.get("poids_perte_auxiliaire", 0.0))

    meilleure_rmse = float("inf")
    meilleur_epoch = None
    meilleur_etat = None
    historique = []
    patience_actuelle = 0

    for epoch in range(1, epochs_max + 1):
        debut = time.perf_counter()
        gele = epoch <= gel
        for poids in poids_encodeur:
            poids.requires_grad_(not gele)
        modele.train()
        total_perte = 0.0
        nb_exemples = 0

        for x_batch, y_batch in _iter_batches(dtrain[0], dtrain[1], taille_lot):
            optimiseur.zero_grad()
            if precision_mixte:
                with torch.amp.autocast("cuda", enabled=True):
                    prediction = modele(x_batch)
                    perte = F.mse_loss(prediction, y_batch)
                    if poids_aux > 0 and hasattr(modele, "perte_auxiliaire"):
                        perte = perte + modele.perte_auxiliaire(y_batch, poids_aux)
                scaler.scale(perte).backward()
                scaler.unscale_(optimiseur)
                torch.nn.utils.clip_grad_norm_(modele.parameters(), clip)
                scaler.step(optimiseur)
                scaler.update()
            else:
                prediction = modele(x_batch)
                perte = F.mse_loss(prediction, y_batch)
                if poids_aux > 0 and hasattr(modele, "perte_auxiliaire"):
                    perte = perte + modele.perte_auxiliaire(y_batch, poids_aux)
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
        if planificateur is not None:
            planificateur.step(rmse_val)
        if callback_epoch is not None:
            callback_epoch(epoch, rmse_val)

        duree = time.perf_counter() - debut
        historique.append(
            {
                "epoch": epoch,
                "perte": perte_epoch,
                "rmse": rmse_val,
                "duree_s": duree,
                "memoire_rss_mb": _memoire_rss_mb(),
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
