"""Prédictions sur le test officiel pour l'évaluation rigoureuse (Tâche 5).

Chaque modèle final est rechargé depuis son point de contrôle T4 et évalué une
seule fois sur le test officiel (n = 687). Le fichier produit contient les
observations alignées par date et les prédictions par modèle et par graine.
Aucune métrique n'est calculée ici : tout sera dérivé de ces tableaux.
"""

import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

try:
    import torch
except ImportError:  # helpers purs testables sans torch installé
    torch = None

RACINE = Path(__file__).resolve().parents[2]
GRAINES = (42, 43, 44)
CLE_JETON_ABSENCE = "modele.fusion.jeton_absence"


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def _extraire_observations(dataset):
    """Extrait les entrées propres (sans bruit) d'un dataset."""
    from src.data.dataset import CIBLE, COLONNES_A

    donnees = dataset.donnees
    valeurs_a = donnees[COLONNES_A].to_numpy(dtype=np.float32)
    moyenne = dataset.moyenne.numpy()
    ecart_type = dataset.ecart_type.numpy()
    x_a = torch.tensor(
        (valeurs_a - moyenne) / ecart_type, dtype=torch.float32
    )
    y = torch.tensor(
        donnees[CIBLE].to_numpy(dtype=np.float32).reshape(-1, 1),
        dtype=torch.float32,
    )
    s = torch.tensor(
        donnees["s"].to_numpy(dtype=np.float32).reshape(-1, 1),
        dtype=torch.float32,
    )
    a = torch.tensor(
        donnees["a"].to_numpy(dtype=np.float32).reshape(-1, 1),
        dtype=torch.float32,
    )
    dates = donnees["input_date"].astype(str).tolist()
    return {
        "x_a": x_a,
        "y": y,
        "s": s,
        "a": a,
        "dates": dates,
        "annee": [int(date[:4]) for date in dates],
        "niveau_jour": donnees["ablon_level_today_m"].to_numpy(dtype=np.float32),
    }


def assigner_regimes(y, seuils, noms):
    """Attribue un régime de niveau selon des seuils croissants."""
    seuils = np.asarray(seuils, dtype=float).ravel()
    if len(noms) != len(seuils) + 1:
        raise ValueError("Il faut un nom de régime de plus que de seuils.")
    if np.any(np.diff(seuils) <= 0):
        raise ValueError("Les seuils de régime doivent être strictement croissants.")
    indices = np.digitize(np.asarray(y, dtype=float).ravel(), seuils)
    return [noms[int(indice)] for indice in indices]


def valider_payload(payload):
    """Vérifie l'alignement des tableaux et le caractère fini des valeurs."""
    n = int(payload["meta"]["n"])
    observations = payload["observations"]
    for cle in ("dates", "y_vrai", "a", "s", "regime", "annee"):
        if len(observations[cle]) != n:
            raise ValueError(f"Longueur incohérente pour observations.{cle}.")
    y_vrai = np.asarray(observations["y_vrai"], dtype=float)
    if not np.isfinite(y_vrai).all():
        raise ValueError("La cible contient des valeurs non finies.")
    for nom, modele in payload["predictions"].items():
        graines = modele.get("graines")
        if not graines:
            raise ValueError(f"Aucune prédiction pour le modèle {nom}.")
        for graine, valeurs in graines.items():
            if len(valeurs) != n:
                raise ValueError(
                    f"Longueur incohérente pour {nom} / graine {graine} : "
                    f"{len(valeurs)} au lieu de {n}."
                )
            if not np.isfinite(np.asarray(valeurs, dtype=float)).all():
                raise ValueError(f"Prédictions non finies pour {nom} / {graine}.")


def assembler_payload(observations, predictions, meta):
    """Assemble et valide le dictionnaire final des prédictions."""
    dates = [str(date) for date in observations["dates"]]
    payload = {
        "meta": {**meta, "n": len(dates)},
        "observations": {
            "dates": dates,
            "y_vrai": [float(v) for v in observations["y_vrai"]],
            "a": [int(v) for v in observations["a"]],
            "s": [float(v) for v in observations["s"]],
            "regime": [str(v) for v in observations["regime"]],
            "annee": [int(v) for v in observations["annee"]],
        },
        "predictions": predictions,
    }
    valider_payload(payload)
    return payload


def _predire_a(modele, x_a):
    with torch.no_grad():
        prediction = modele(x_a).detach().cpu().numpy().ravel()
    return [float(v) for v in prediction]


def _charger_unimodal_a(config, chemin):
    from src.training.unimodal import ModeleUnimodalA

    modele = ModeleUnimodalA(config)
    modele.load_state_dict(torch.load(chemin, map_location="cpu"))
    modele.eval()
    return modele


def _charger_fusion_simple(config, graine, chemin):
    from src.training.fusion_simple import ModeleFusionSimple

    modele = ModeleFusionSimple(config, graine)
    etat = torch.load(chemin, map_location="cpu")
    incompatible = modele.load_state_dict(etat, strict=False)
    manquantes = set(incompatible.missing_keys)
    if incompatible.unexpected_keys or manquantes - {CLE_JETON_ABSENCE}:
        raise ValueError(
            f"Chargement impossible de {chemin} : manquantes={sorted(manquantes)}, "
            f"inattendues={incompatible.unexpected_keys}."
        )
    # Le jeton d'absence a été ajouté après l'enregistrement T4 ; il reste à zéro.
    modele.eval()
    return modele


def _valeur_decalage(dictionnaire):
    """decalage_b / moyenne_cible_b d'un dict, ou None si absent."""
    if not isinstance(dictionnaire, dict):
        return None
    for cle in ("decalage_b", "moyenne_cible_b"):
        if cle in dictionnaire and dictionnaire[cle] is not None:
            return float(dictionnaire[cle])
    return None


def resoudre_decalage_b(
    decalage_explicite=None,
    metadonnees=None,
    etat=None,
    config=None,
    rapport=None,
    moyenne_derivee=None,
):
    """Résout le décalage de centrage de B et sa source, sans valeur par défaut.

    Ordre : argument explicite, métadonnées du checkpoint, buffer
    ``decalage_b`` du state_dict, config (``fusion.retenue``), rapport
    ``unimodal_b.json``, moyenne dérivée des jours image du train. Lève
    ``ValueError`` si aucune source ne le fournit : retomber sur 0
    réintroduirait le bug de centrage (y_B autour de 0 au lieu de ~4,2 m).
    Fonction pure (numpy seulement) pour être testable sans torch.
    """
    candidats = [
        ("explicite", decalage_explicite),
        ("metadonnees_checkpoint", _valeur_decalage(metadonnees)),
        (
            "checkpoint",
            float(etat["decalage_b"])
            if isinstance(etat, dict) and "decalage_b" in etat
            else None,
        ),
        (
            "config",
            _valeur_decalage(
                ((config or {}).get("fusion") or {}).get("retenue")
            ),
        ),
        ("rapport_unimodal_b", _valeur_decalage(rapport)),
        ("moyenne_jours_image_train", moyenne_derivee),
    ]
    for source, valeur in candidats:
        if valeur is None:
            continue
        valeur = float(valeur)
        if not math.isfinite(valeur):
            raise ValueError(f"decalage_b non fini (source : {source}).")
        return valeur, source
    raise ValueError(
        "decalage_b introuvable : checkpoint ancien sans décalage, ni "
        "config, ni rapport unimodal_b, ni moyenne des jours image du "
        "train. Fournir decalage_b=moyenne de la cible sur les jours "
        "image du train plutôt que de prédire B centrée autour de 0."
    )


def _rapport_unimodal_b(chemin_modele):
    """Lit reports/unimodal_b.json à côté de models/, s'il existe."""
    chemin = Path(chemin_modele).resolve().parents[1] / "reports" / "unimodal_b.json"
    if not chemin.exists():
        return None
    try:
        return json.loads(chemin.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=1)
def _moyenne_cible_b_train():
    """Moyenne de la cible sur les jours image du train (anciens checkpoints)."""
    from src.data.dataset import CIBLE, MultimodalDataset

    donnees = MultimodalDataset(split="train").donnees
    images = donnees[donnees["a"] == 1]
    if images.empty:
        raise ValueError("Aucun jour image dans le train pour dériver decalage_b.")
    return float(images[CIBLE].mean())


def _charger_fusion_retenue(config, graine, chemin, decalage_b=None):
    """Charge la fusion retenue en garantissant le décalage de centrage de B.

    Nouveaux checkpoints : ``decalage_b`` est un buffer du state_dict.
    Anciens checkpoints (sans cette clé, seule clé manquante tolérée) : le
    décalage est résolu depuis l'argument, la config, le rapport
    ``unimodal_b.json`` voisin, puis la moyenne de la cible sur les jours
    image du train ; si rien ne le fournit, erreur explicite (jamais 0
    silencieux). La source retenue est exposée via
    ``modele.source_decalage_b``.
    """
    from src.models.multimodal import construire_modele

    charge = torch.load(chemin, map_location="cpu")
    metadonnees, etat = {}, charge
    if isinstance(charge, dict) and "state_dict" in charge:
        metadonnees, etat = charge, charge["state_dict"]
    rapport = _rapport_unimodal_b(chemin)
    try:
        valeur, source = resoudre_decalage_b(
            decalage_explicite=decalage_b,
            metadonnees=metadonnees,
            etat=etat,
            config=config,
            rapport=rapport,
        )
    except ValueError:
        # Dernier recours documenté : dériver des jours image du train.
        valeur, source = resoudre_decalage_b(
            moyenne_derivee=_moyenne_cible_b_train()
        )
    modele = construire_modele(
        config, fusion="retenue", graine=graine, decalage_b=valeur
    )
    incompatible = modele.load_state_dict(etat, strict=False)
    manquantes = set(incompatible.missing_keys) - {"decalage_b"}
    if manquantes or incompatible.unexpected_keys:
        raise ValueError(
            f"Chargement impossible de {chemin} : manquantes="
            f"{sorted(manquantes)}, inattendues={incompatible.unexpected_keys}."
        )
    # load_state_dict a pu écraser le buffer avec celui du checkpoint :
    # réimposer la valeur résolue (identique si elle vient du checkpoint).
    with torch.no_grad():
        modele.decalage_b.fill_(valeur)
    modele.source_decalage_b = source
    modele.eval()
    return modele


def _predire_fusion_simple(modele, x_a, s, a):
    entree = torch.cat([x_a, s, a], dim=1)
    with torch.no_grad():
        prediction = modele(entree).detach().cpu().numpy().ravel()
    return [float(v) for v in prediction]


def _predire_fusion_retenue(modele, x_a, s, a):
    with torch.no_grad():
        prediction = modele(x_a, s, a).detach().cpu().numpy().ravel()
    return [float(v) for v in prediction]


def _predire_persistance(observations):
    return [float(v) for v in observations["niveau_jour"]]


def _predire_regression_lineaire_exacte(observations_train, observations_test):
    x_train = observations_train["x_a"].numpy()
    y_train = observations_train["y"].numpy().ravel()
    augmente_train = np.hstack([np.ones((len(x_train), 1)), x_train])
    coefficients, *_ = np.linalg.lstsq(augmente_train, y_train, rcond=None)
    x_test = observations_test["x_a"].numpy()
    augmente_test = np.hstack([np.ones((len(x_test), 1)), x_test])
    prediction = augmente_test @ coefficients
    return [float(v) for v in prediction]


def construire_predictions(params, params_path):
    """Charge les modèles finaux et calcule leurs prédictions sur le test."""
    from src.data.dataset import MultimodalDataset

    sorties = params["sorties"]
    model_config_path = Path(params_path).resolve().parent / "model.yaml"
    config = _charger_yaml(model_config_path)
    evaluation = params.get("evaluation", {})
    quantiles = [float(q) for q in evaluation.get("regimes_quantiles", [])]
    noms_regimes = list(evaluation.get("regimes_noms", []))
    if not quantiles or len(noms_regimes) != len(quantiles) + 1:
        raise ValueError("Configurer evaluation.regimes_quantiles et regimes_noms.")

    dataset_train = MultimodalDataset(
        split="train",
        params_path=params_path,
        model_config_path=model_config_path,
        normalization_path=RACINE / "configs" / "normalization.json",
        table_path=RACINE / params["validation"]["decoupage"]["chemin_table_entrainement"],
        index_path=RACINE / sorties["fusion_index"],
    )
    dataset_test = MultimodalDataset(
        split="test",
        params_path=params_path,
        model_config_path=model_config_path,
        normalization_path=RACINE / "configs" / "normalization.json",
        table_path=RACINE / params["validation"]["decoupage"]["chemin_table_entrainement"],
        index_path=RACINE / sorties["fusion_index"],
    )
    observations_train = _extraire_observations(dataset_train)
    observations_test = _extraire_observations(dataset_test)

    seuils = [
        float(v)
        for v in np.quantile(
            observations_train["y"].numpy().ravel(), quantiles
        )
    ]
    regimes = assigner_regimes(
        observations_test["y"].numpy().ravel(), seuils, noms_regimes
    )
    effectifs_regimes = {
        nom: int(regimes.count(nom)) for nom in noms_regimes
    }

    dossier_modeles = Path(params_path).resolve().parents[1] / "models"
    x_a = observations_test["x_a"]
    s = observations_test["s"]
    a = observations_test["a"]

    predictions = {
        "unimodal_a": {
            "protocole": "test officiel (3 graines, checkpoints T4)",
            "graines": {},
        },
        "fusion_simple": {
            "protocole": "test officiel (3 graines, checkpoints T4)",
            "graines": {},
        },
        "fusion_retenue": {
            "protocole": "test officiel (3 graines, checkpoints T4)",
            "graines": {},
            "beta_par_graine": {},
            "decalage_b_par_graine": {},
            "source_decalage_b_par_graine": {},
        },
    }
    for graine in GRAINES:
        chemin_a = dossier_modeles / f"unimodal_a_seed{graine}.pt"
        modele_a = _charger_unimodal_a(config, chemin_a)
        predictions["unimodal_a"]["graines"][str(graine)] = _predire_a(
            modele_a, x_a
        )

        chemin_simple = dossier_modeles / f"fusion_simple_seed{graine}.pt"
        modele_simple = _charger_fusion_simple(config, graine, chemin_simple)
        predictions["fusion_simple"]["graines"][str(graine)] = (
            _predire_fusion_simple(modele_simple, x_a, s, a)
        )

        chemin_retenue = dossier_modeles / f"fusion_retenue_seed{graine}.pt"
        modele_retenue = _charger_fusion_retenue(
            config, graine, chemin_retenue
        )
        predictions["fusion_retenue"]["graines"][str(graine)] = (
            _predire_fusion_retenue(modele_retenue, x_a, s, a)
        )
        predictions["fusion_retenue"]["beta_par_graine"][str(graine)] = float(
            modele_retenue.fusion.beta
        )
        predictions["fusion_retenue"]["decalage_b_par_graine"][str(graine)] = float(
            modele_retenue.decalage_b
        )
        predictions["fusion_retenue"]["source_decalage_b_par_graine"][
            str(graine)
        ] = getattr(modele_retenue, "source_decalage_b", "inconnue")

    predictions["persistance"] = {
        "protocole": "test officiel (aucun apprentissage)",
        "graines": {"unique": _predire_persistance(observations_test)},
    }
    predictions["regression_lineaire_exacte"] = {
        "protocole": "moindres carrés sur le train seul",
        "graines": {
            "unique": _predire_regression_lineaire_exacte(
                observations_train, observations_test
            )
        },
    }

    nb_images_test = int(observations_test["a"].sum().item())
    meta = {
        "split": "test",
        "protocole": (
            "prédictions gelées sur le test officiel (2023-2024) ; aucune "
            "décision de modèle n'utilise ces prédictions"
        ),
        "graines": list(GRAINES),
        "date_debut": observations_test["dates"][0],
        "date_fin": observations_test["dates"][-1],
        "images": {"a_present_test": nb_images_test},
        "regimes": {
            "source_seuils": "quantiles de la cible sur le train uniquement",
            "quantiles": quantiles,
            "seuils_m": seuils,
            "noms": noms_regimes,
            "effectifs_test": effectifs_regimes,
        },
        "modeles_inclus": list(predictions.keys()),
        "modeles_non_inclus": {
            "unimodal_b": (
                f"{nb_images_test} jour(s) avec image (a=1) dans le test officiel ; "
                "évaluation leave-one-out sur les jours image du train uniquement "
                "(voir reports/unimodal_b.json)."
            ),
            "regression_lineaire": (
                "poids du modèle T4 non sauvegardés et initialisation non fixée ; "
                "score non reproductible à l'identique (voir "
                "reports/baselines_simples.json)."
            ),
        },
    }
    observations = {
        "dates": observations_test["dates"],
        "y_vrai": observations_test["y"].numpy().ravel(),
        "a": observations_test["a"].numpy().ravel(),
        "s": observations_test["s"].numpy().ravel(),
        "regime": regimes,
        "annee": observations_test["annee"],
    }
    return assembler_payload(observations, predictions, meta)


def run(chemin_config):
    params = _charger_yaml(chemin_config)
    payload = construire_predictions(params, chemin_config)
    sortie = Path(params["sorties"]["predictions_test"])
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return sortie


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.evaluation.predictions <chemin_config>")
    print("Ecrit :", run(sys.argv[1]))
