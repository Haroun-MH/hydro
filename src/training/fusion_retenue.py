"""Partie C/E : fusion retenue y = y_A + a * beta * (y_B - y_A), 3 graines.

Calibre beta sur les 15 jours image du TRAIN seulement, à partir des
prédictions leave-one-out de B (aucune fuite de validation ni de test).
Évalue ensuite train, validation et test une seule fois par graine, ainsi que
l'effet du masquage d'une modalité au test et sur les jours image du train.
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from src import suivi
from src.data.dataset import CIBLE, MultimodalDataset
from src.evaluation.evaluation import metriques
from src.models.multimodal import compter_parametres, construire_modele
from src.training.entrainement import entrainer
from src.training.unimodal import ModeleUnimodalA
from src.training.unimodal_b import ModeleUnimodalB, _leave_one_out

SPLITS = ("train", "validation", "test")
GRAINES = (42, 43, 44)


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def _extraire_multimodal(dataset):
    n = len(dataset)
    x_a = torch.stack([dataset[i]["modalites"]["A"] for i in range(n)])
    s = torch.tensor(dataset.donnees["s"].to_numpy(dtype=np.float32)).reshape(-1, 1)
    a = torch.tensor(dataset.donnees["a"].to_numpy(dtype=np.float32)).reshape(-1, 1)
    y = torch.stack([dataset[i]["cible"] for i in range(n)])
    return x_a, s, a, y


def _stats(valeurs):
    return {
        "moyenne": float(np.mean(valeurs)),
        "ecart_type": float(np.std(valeurs, ddof=0)),
    }


def calibrer_beta(y_vrai, y_a, y_b):
    """Moindres carrés pour y = y_a + beta * (y_b - y_a), borné dans [0, 1]."""
    y_vrai = np.asarray(y_vrai, dtype=float).ravel()
    y_a = np.asarray(y_a, dtype=float).ravel()
    y_b = np.asarray(y_b, dtype=float).ravel()
    delta = y_b - y_a
    denominateur = float(np.dot(delta, delta))
    if denominateur <= 1e-12:
        return 0.0, 0.0
    beta_libre = float(np.dot(y_vrai - y_a, delta) / denominateur)
    beta_borne = float(np.clip(beta_libre, 0.0, 1.0))
    return beta_borne, beta_libre


def _entrainer_b_sur_train_image(x_s, y_img, graine, config):
    """Entraîne la tête B sur les jours image du train uniquement.

    La cible d'entraînement est centrée sur ``moyenne(y_img)`` ; ce décalage
    est porté par ``modele_b.decalage_b`` et rajouté par son ``forward``.
    Tout assemblage qui copie les poids de B doit aussi copier ce décalage
    (sinon y_B vaut environ 0 au lieu d'environ 4,2 m sur un jour image).
    """
    entr = config["entrainement"]
    epoques = int(config["entrainement_b"]["epoques"])
    moyenne = y_img.mean()
    torch.manual_seed(graine)
    modele_b = ModeleUnimodalB(config, decalage_b=float(moyenne))
    optimiseur = torch.optim.Adam(
        modele_b.parameters(),
        lr=float(entr["learning_rate"]),
        weight_decay=float(entr["weight_decay"]),
    )
    modele_b.train()
    for _ in range(epoques):
        optimiseur.zero_grad()
        perte = F.mse_loss(modele_b(x_s), y_img)
        perte.backward()
        torch.nn.utils.clip_grad_norm_(
            modele_b.parameters(), float(entr["gradient_clip"])
        )
        optimiseur.step()
    modele_b.eval()
    return modele_b


def construire_resultats(model_config_path):
    config = _charger_yaml(model_config_path)
    suivi_config_path = Path(model_config_path).resolve().parent / "params.yaml"
    suivi_config = _charger_yaml(suivi_config_path)

    datasets = {nom: MultimodalDataset(split=nom) for nom in SPLITS}
    donnees = {nom: _extraire_multimodal(ds) for nom, ds in datasets.items()}

    images_train = datasets["train"].donnees[datasets["train"].donnees["a"] == 1]
    masque_img_train = datasets["train"].donnees["a"].to_numpy() == 1
    x_s_img = torch.tensor(images_train["s"].to_numpy(dtype=np.float32)).reshape(-1, 1)
    y_img = torch.tensor(images_train[CIBLE].to_numpy(dtype=np.float32)).reshape(-1, 1)
    nb_jours_image = {
        nom: int((datasets[nom].donnees["a"] == 1).sum()) for nom in SPLITS
    }
    # Décalage de centrage de B : moyenne de la cible sur les jours image.
    moyenne_cible_b = float(y_img.mean()) if len(y_img) else 0.0

    dossier_modeles = Path(model_config_path).resolve().parents[1] / "models"
    dossier_modeles.mkdir(exist_ok=True)

    par_graine = []
    for graine in GRAINES:
        parametres = dict(config["entrainement"])
        parametres["graine"] = graine

        # 1) Modèle A entraîné sur train, early stopping sur validation uniquement.
        torch.manual_seed(graine)
        modele_a = ModeleUnimodalA(config)
        modele_a, historique_a, meilleur_epoch = entrainer(
            modele_a,
            (donnees["train"][0], donnees["train"][3]),
            (donnees["validation"][0], donnees["validation"][3]),
            parametres,
        )
        modele_a.eval()

        # 2) Prédictions leave-one-out de B sur les 15 jours image du train.
        y_b_loo = _leave_one_out(x_s_img, y_img, graine, config)
        with torch.no_grad():
            y_a_img = modele_a(donnees["train"][0][masque_img_train]).numpy().ravel()
        beta_calibre, beta_libre = calibrer_beta(
            y_img.numpy().ravel(), y_a_img, y_b_loo
        )

        # 3) Assemblage du modèle multimodal retenu avec beta calibré.
        config_graine = copy.deepcopy(config)
        config_graine["fusion"]["retenue"]["beta"] = beta_calibre
        config_graine["fusion"]["retenue"]["decalage_b"] = moyenne_cible_b
        config_graine["fusion"]["retenue"]["moyenne_cible_b"] = moyenne_cible_b
        modele_b = _entrainer_b_sur_train_image(x_s_img, y_img, graine, config)
        modele = construire_modele(
            config_graine,
            fusion="retenue",
            graine=graine,
            decalage_b=float(modele_b.decalage_b),
        )
        modele.encodeur_a.load_state_dict(modele_a.encodeur.state_dict())
        modele.tete_a.load_state_dict(modele_a.tete.state_dict())
        modele.encodeur_b.load_state_dict(modele_b.encodeur.state_dict())
        modele.tete_b.load_state_dict(modele_b.tete.state_dict())
        # Source de vérité : le décalage porté par le modèle B entraîné.
        with torch.no_grad():
            modele.decalage_b.copy_(modele_b.decalage_b)
        modele.eval()

        # 4) Évaluation unique par split à la fin.
        scores = {}
        for nom in SPLITS:
            x_a, s, a, y = donnees[nom]
            with torch.no_grad():
                m = metriques(modele(x_a, s, a), y)
            scores[nom] = {"rmse": float(m["rmse"]), "mae": float(m["mae"])}

        # 5) Étude de masquage de modalité (Partie E).
        x_a_t, s_t, a_t, y_t = donnees["test"]
        with torch.no_grad():
            pred_test_normal = modele(x_a_t, s_t, a_t)
            pred_test_sans_b = modele(x_a_t, torch.zeros_like(s_t), torch.zeros_like(a_t))
            pred_test_sans_a = modele(torch.zeros_like(x_a_t), s_t, a_t)
            ecart_sans_b = float((pred_test_normal - pred_test_sans_b).abs().max().item())
            m_sans_a = metriques(pred_test_sans_a, y_t)

            x_a_i = donnees["train"][0][masque_img_train]
            s_i = donnees["train"][1][masque_img_train]
            a_i = donnees["train"][2][masque_img_train]
            y_i = donnees["train"][3][masque_img_train]
            y_fus_img = y_a_img + beta_calibre * (y_b_loo - y_a_img)
            m_img_a = metriques(
                torch.tensor(y_a_img, dtype=torch.float32).reshape(-1, 1), y_i
            )
            m_img_fus = metriques(
                torch.tensor(y_fus_img, dtype=torch.float32).reshape(-1, 1), y_i
            )
            m_img_sans_b = metriques(modele(x_a_i, s_i, torch.zeros_like(a_i)), y_i)
            # Modèle assemblé tel quel sur les jours image (B y a été
            # entraîné : lecture en échantillon, pas une évaluation LOO).
            m_img_assemble = metriques(modele(x_a_i, s_i, a_i), y_i)

        chemin_modele = dossier_modeles / f"fusion_retenue_seed{graine}.pt"
        torch.save(modele.state_dict(), chemin_modele)
        parametres_mlflow = {
            **parametres,
            "decalage_b": float(modele.decalage_b),
            "moyenne_cible_b": moyenne_cible_b,
            "beta_calibre": beta_calibre,
            "beta_libre": beta_libre,
            "jours_image_train": nb_jours_image["train"],
            "nombre_parametres": compter_parametres(modele),
        }
        suivi.enregistrer_entrainement(
            suivi_config,
            "fusion-retenue",
            graine,
            parametres_mlflow,
            historique_a,
            scores,
            artefacts=[chemin_modele, model_config_path],
        )

        par_graine.append(
            {
                "graine": graine,
                "meilleur_epoch_a": meilleur_epoch,
                "epoques_a": len(historique_a),
                "temps_par_epoque_s": float(
                    np.mean([h["duree_s"] for h in historique_a])
                ),
                "beta_calibre": beta_calibre,
                "beta_libre": beta_libre,
                "decalage_b": float(modele.decalage_b),
                "moyenne_cible_b": moyenne_cible_b,
                "scores": scores,
                "jours_image_train_loo": {
                    "unimodal_a": m_img_a,
                    "fusion_retenue": m_img_fus,
                    "fusion_retenue_assemblee_en_echantillon": m_img_assemble,
                    "sans_b": m_img_sans_b,
                },
                "masquage_test": {
                    "max_ecart_sans_b_m": ecart_sans_b,
                    "sans_a": m_sans_a,
                },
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
        "modele": "fusion-retenue",
        "formule": "y = y_A + a * beta * (y_B - y_A)",
        "calibration_beta": "moindres carrés bornés [0, 1] sur les 15 jours image du train (LOO)",
        "jours_image": nb_jours_image,
        "decalage_b": moyenne_cible_b,
        "moyenne_cible_b": moyenne_cible_b,
        "centrage_cible_b": (
            "y_B inclut decalage_b (= moyenne de la cible sur les jours "
            "image du train), persisté dans chaque checkpoint ; sans lui la "
            "correction a * beta * (y_B - y_A) serait fausse d'environ "
            "beta * moyenne_cible_b sur un jour image."
        ),
        "nombre_parametres": compter_parametres(
            construire_modele(config, fusion="retenue", graine=42)
        ),
        "graines": list(GRAINES),
        "beta": _stats([g["beta_calibre"] for g in par_graine]),
        "beta_libre": _stats([g["beta_libre"] for g in par_graine]),
        "resume": resume,
        "etude_masquage": {
            "test_max_ecart_sans_b_m": float(
                max(g["masquage_test"]["max_ecart_sans_b_m"] for g in par_graine)
            ),
            "test_sans_a_rmse": _stats(
                [g["masquage_test"]["sans_a"]["rmse"] for g in par_graine]
            ),
            "test_sans_a_mae": _stats(
                [g["masquage_test"]["sans_a"]["mae"] for g in par_graine]
            ),
            "train_15j_a_rmse": _stats(
                [g["jours_image_train_loo"]["unimodal_a"]["rmse"] for g in par_graine]
            ),
            "train_15j_fusion_rmse": _stats(
                [
                    g["jours_image_train_loo"]["fusion_retenue"]["rmse"]
                    for g in par_graine
                ]
            ),
        },
        "par_graine": par_graine,
    }


def run(chemin_config):
    params = _charger_yaml(chemin_config)
    model_config_path = Path(chemin_config).resolve().parent / "model.yaml"
    resultat = construire_resultats(model_config_path)
    sortie = Path(params["sorties"]["fusion_retenue"])
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(
        json.dumps(resultat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return sortie


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.training.fusion_retenue <chemin_config>")
    print("Ecrit :", run(sys.argv[1]))
