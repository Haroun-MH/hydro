"""Boucle d'entraînement avec early stopping.

La boucle utilise les paramètres de configs/model.yaml : graine, nombre
d'époques, taille de lot, learning rate, weight decay, patience et gradient
clip. Elle évalue sur la validation à chaque époque et garde le meilleur
point de contrôle.

Données acceptées pour dtrain / dval (interface historique conservée) :
- un tuple (X, y) de tenseurs : les lots sont tirés par un DataLoader avec
  mélange (shuffle) seedé, et l'augmentation (bruit gaussien sur les
  premières colonnes de A, ``bruit_normalise``) est re-tirée à chaque époque
  sauf si ``augmentation_par_epoque: false`` est passé dans les paramètres ;
- un Dataset multimodal (échantillons dict) : DataLoader avec mélange et
  ``collate_multimodal`` ; si le dataset expose ``definir_epoque``, il est
  appelé à chaque époque pour re-tirer le bruit d'augmentation de façon
  seedée (la validation reste propre, sans bruit) ;
- un DataLoader déjà construit : utilisé tel quel.

Pour un Dataset, ``adapter_lot`` convertit un lot collaté en
``(entrees_modele, cible)`` ; par défaut ``lot_vers_multimodal`` convient
aux modèles de ``construire_modele`` (forward(x_a, s, a)). Les enveloppes
unimodale A et fusion simple peuvent passer ``lot_vers_a`` ou
``lot_vers_concatene``.
"""

import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

from src.evaluation.evaluation import rmse


def lot_vers_multimodal(lot):
    """Lot collaté -> entrées du modèle multimodal (A, s, masque B), cible."""
    return (
        lot["modalites"]["A"],
        lot["modalites"]["B"],
        lot["masque"]["B"],
    ), lot["cible"]


def lot_vers_a(lot):
    """Lot collaté -> entrée du modèle unimodal A, cible."""
    return (lot["modalites"]["A"],), lot["cible"]


def lot_vers_concatene(lot):
    """Lot collaté -> tenseur (N, 5) [A ; s ; a] de la fusion simple, cible."""
    entree = torch.cat(
        [lot["modalites"]["A"], lot["modalites"]["B"], lot["masque"]["B"]], dim=1
    )
    return (entree,), lot["cible"]


def appliquer_bruit_a(x, bruit, generateur, colonnes=3):
    """Ajoute un bruit gaussien seedé aux premières colonnes (modalité A)."""
    if bruit <= 0:
        return x
    nb_colonnes = min(int(colonnes), x.shape[1])
    bruite = x.clone()
    bruite[:, :nb_colonnes] = bruite[:, :nb_colonnes] + (
        torch.randn(x.shape[0], nb_colonnes, generator=generateur, dtype=x.dtype)
        * float(bruit)
    )
    return bruite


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


def _preparer_chargeur(donnees, taille_lot, melanger, graine):
    """Construit le DataLoader adapté au format de données reçu.

    Renvoie (chargeur, dataset_ou_none, est_tenseurs). Le générateur du
    mélange est seedé une fois : chaque époque tire un ordre différent,
    mais la suite complète reste reproductible à graine égale.
    """
    if isinstance(donnees, DataLoader):
        return donnees, getattr(donnees, "dataset", None), False
    if isinstance(donnees, Dataset):
        # Import paresseux : dataset.py tire l'alignement (rasterio).
        from src.data.dataset import collate_multimodal

        generateur = torch.Generator().manual_seed(int(graine))
        chargeur = DataLoader(
            donnees,
            batch_size=taille_lot,
            shuffle=melanger,
            collate_fn=collate_multimodal,
            generator=generateur if melanger else None,
        )
        return chargeur, donnees, False
    x, y = donnees
    generateur = torch.Generator().manual_seed(int(graine))
    chargeur = DataLoader(
        TensorDataset(x, y),
        batch_size=taille_lot,
        shuffle=melanger,
        generator=generateur if melanger else None,
    )
    return chargeur, None, True


def entrainer(modele, dtrain, dval, parametres, callback_epoch=None, adapter_lot=None):
    """Entraîne le modèle sur dtrain et early-stops sur dval.

    dtrain et dval sont des tuples (X, y) avec y de forme (N, 1), des
    Dataset multimodaux ou des DataLoader (voir l'en-tête du module).
    Renvoie le modèle restauré au meilleur point de contrôle, l'historique
    des époques et l'époche du meilleur point. Si callback_epoch est fourni,
    il est appelé après chaque validation avec (epoch, rmse_val).
    """
    taille_lot = int(parametres["taille_lot"])
    graine = int(parametres["graine"])
    _fixer_graine(graine)
    if parametres.get("perte", "mse") != "mse":
        raise ValueError("Seule la perte 'mse' est supportée par cette boucle.")
    if adapter_lot is None:
        adapter_lot = lot_vers_multimodal
    bruit = float(parametres.get("bruit_normalise", 0.0))
    if bruit < 0:
        raise ValueError("bruit_normalise doit être positif ou nul.")
    augmentation = bool(parametres.get("augmentation_par_epoque", True))
    colonnes_bruit = int(parametres.get("colonnes_bruit", 3))

    chargeur_train, dataset_train, train_tenseurs = _preparer_chargeur(
        dtrain, taille_lot, melanger=True, graine=graine
    )
    chargeur_val, dataset_val, val_tenseurs = _preparer_chargeur(
        dval, taille_lot, melanger=False, graine=graine
    )
    # La validation ne reçoit jamais de bruit d'augmentation.
    if dataset_val is not None and hasattr(dataset_val, "definir_epoque"):
        dataset_val.definir_epoque(None)

    optimiseur, poids_encodeur = _optimiseur(modele, parametres)
    planificateur = None
    if parametres.get("planificateur_lr", False):
        planificateur = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiseur,
            mode="min",
            factor=0.5,
            patience=max(1, int(parametres["patience"]) // 2),
        )
    precision_mixte = (
        bool(parametres.get("precision_mixte", False)) and torch.cuda.is_available()
    )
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
        # Augmentation re-tirée chaque époque, de façon seedée : soit par le
        # dataset (échantillons dict), soit ici sur les tenseurs (A propre
        # extrait une fois, bruit nouveau à chaque époque).
        if dataset_train is not None and hasattr(dataset_train, "definir_epoque"):
            dataset_train.definir_epoque(epoch if augmentation else None, graine)
        generateur_bruit = torch.Generator().manual_seed(graine + epoch * 10007)
        modele.train()
        total_perte = 0.0
        nb_exemples = 0

        for lot in chargeur_train:
            if train_tenseurs:
                x_batch, y_batch = lot
                if augmentation and bruit > 0:
                    x_batch = appliquer_bruit_a(
                        x_batch, bruit, generateur_bruit, colonnes_bruit
                    )
                entrees = (x_batch,)
            else:
                entrees, y_batch = adapter_lot(lot)
            optimiseur.zero_grad()
            if precision_mixte:
                with torch.amp.autocast("cuda", enabled=True):
                    prediction = modele(*entrees)
                    perte = F.mse_loss(prediction, y_batch)
                    if poids_aux > 0 and hasattr(modele, "perte_auxiliaire"):
                        perte = perte + modele.perte_auxiliaire(y_batch, poids_aux)
                scaler.scale(perte).backward()
                scaler.unscale_(optimiseur)
                torch.nn.utils.clip_grad_norm_(modele.parameters(), clip)
                scaler.step(optimiseur)
                scaler.update()
            else:
                prediction = modele(*entrees)
                perte = F.mse_loss(prediction, y_batch)
                if poids_aux > 0 and hasattr(modele, "perte_auxiliaire"):
                    perte = perte + modele.perte_auxiliaire(y_batch, poids_aux)
                perte.backward()
                torch.nn.utils.clip_grad_norm_(modele.parameters(), clip)
                optimiseur.step()
            total_perte += perte.item() * len(y_batch)
            nb_exemples += len(y_batch)

        if nb_exemples == 0:
            raise ValueError("Le jeu d'entraînement est vide.")
        perte_epoch = total_perte / nb_exemples

        modele.eval()
        predictions_val = []
        cibles_val = []
        with torch.no_grad():
            for lot in chargeur_val:
                if val_tenseurs:
                    entrees, y_batch = (lot[0],), lot[1]
                else:
                    entrees, y_batch = adapter_lot(lot)
                predictions_val.append(modele(*entrees))
                cibles_val.append(y_batch)
        if not predictions_val:
            raise ValueError("Le jeu de validation est vide.")
        prediction_val = torch.cat(predictions_val, dim=0)
        rmse_val = rmse(prediction_val, torch.cat(cibles_val, dim=0))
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
