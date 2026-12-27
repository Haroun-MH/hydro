# ruff: noqa: E501
"""Études de robustesse de la Tâche 5, Partie D.

Bruit et masquage de A sur le test, masquage de B (test + jours image du
train), corruption du scalaire s et incohérence entre modalités (échange de
s entre les 15 jours image du train, seul endroit où a = 1). Les helpers
purs (numpy) sont testables sans torch.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

try:
    import torch
except ImportError:  # helpers purs testables sans torch installé
    torch = None

TYPES_CORRUPTION_B = ("gaussien", "saturation", "valeurs_aberrantes")


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def bruit_gaussien_a(x_a, intensite, graine):
    rng = np.random.default_rng(graine)
    bruit = rng.normal(0.0, float(intensite), size=x_a.shape)
    return x_a + torch.from_numpy(bruit.astype(np.float32))


def masquer_lignes(tensor, taux, graine):
    rng = np.random.default_rng(graine)
    masque = rng.random(tensor.shape[0]) >= float(taux)
    sortie = tensor.clone()
    sortie[~masque] = 0
    return sortie


def corrompre_s(s, type_corruption, intensite, graine):
    """Corrompt le scalaire image s (numpy), toujours borné dans [0, 1].

    - ``gaussien`` : bruit N(0, intensite) ajouté à s ;
    - ``saturation`` : amplification déterministe autour de 0,5,
      ``0,5 + (s - 0,5) * (1 + intensite)``, écrêtée (scènes saturées) ;
    - ``valeurs_aberrantes`` : une fraction ``intensite`` des jours (graine
      fixée) voit s remplacé par 0 ou 1 au hasard (scènes aberrantes,
      type s >= 0,99 suspect).
    Intensité 0 = identité pour les trois types.
    """
    s = np.asarray(s, dtype=float).copy()
    intensite = float(intensite)
    if intensite < 0:
        raise ValueError("L'intensité de corruption doit être >= 0.")
    if type_corruption == "gaussien":
        rng = np.random.default_rng(graine)
        s = s + rng.normal(0.0, intensite, size=s.shape)
    elif type_corruption == "saturation":
        s = 0.5 + (s - 0.5) * (1.0 + intensite)
    elif type_corruption == "valeurs_aberrantes":
        if intensite > 1:
            raise ValueError("La fraction de valeurs aberrantes doit être <= 1.")
        rng = np.random.default_rng(graine)
        touche = rng.random(s.shape) < intensite
        s[touche] = rng.integers(0, 2, size=int(touche.sum())).astype(float)
    else:
        raise ValueError(f"Type de corruption B inconnu : {type_corruption}")
    return np.clip(s, 0.0, 1.0)


def permuter_s(s, graine):
    """Permutation graine-fixée de s sans point fixe (si possible).

    Sert au test d'incohérence : chaque jour image reçoit le s d'un autre
    jour, donc une image incohérente avec sa modalité A.
    """
    s = np.asarray(s, dtype=float).ravel()
    n = len(s)
    if n < 2:
        return s.copy()
    rng = np.random.default_rng(graine)
    for _ in range(100):
        ordre = rng.permutation(n)
        if np.all(ordre != np.arange(n)):
            return s[ordre]
    return np.roll(s, 1)


def rmse_numpy(y, prediction):
    erreur = np.asarray(prediction, dtype=float).ravel() - np.asarray(y, dtype=float).ravel()
    return float(np.sqrt(np.mean(erreur**2)))


def _resume_lignes(lignes):
    """Moyenne ± écart-type du RMSE par groupe (tout sauf graine/rmse)."""
    resume = {}
    for ligne in lignes:
        cle_groupe = tuple(
            (k, ligne[k]) for k in ligne if k not in ("graine", "rmse")
        )
        texte = repr(cle_groupe)
        resume.setdefault(texte, {"valeurs": [], "ligne": ligne})
        resume[texte]["valeurs"].append(ligne["rmse"])
    return [
        {
            **dict(bloc["ligne"]),
            "rmse_moyenne": float(np.mean(bloc["valeurs"])),
            "rmse_ecart_type": float(np.std(bloc["valeurs"], ddof=0)),
        }
        for bloc in resume.values()
    ]


def _masquer_modalite_b(s, a, taux, graine):
    """Masque B sur une fraction de lignes : s et a mis à 0 ensemble."""
    rng = np.random.default_rng(graine)
    garder = torch.from_numpy(rng.random(s.shape[0]) >= float(taux))
    s_masque = s.clone()
    a_masque = a.clone()
    s_masque[~garder] = 0
    a_masque[~garder] = 0
    return s_masque, a_masque


def evaluer_courbe(params, params_path):
    from src.data.dataset import MultimodalDataset
    from src.evaluation.evaluation import metriques
    from src.evaluation.predictions import (
        _charger_fusion_retenue,
        _charger_fusion_simple,
        _charger_unimodal_a,
        _extraire_observations,
    )

    racine = Path(params_path).resolve().parents[1]
    model_config_path = racine / "configs" / "model.yaml"
    config = _charger_yaml(model_config_path)
    sorties = params["sorties"]

    def charger_dataset(split):
        return MultimodalDataset(
            split=split,
            params_path=params_path,
            model_config_path=model_config_path,
            normalization_path=racine / "configs" / "normalization.json",
            table_path=racine / params["validation"]["decoupage"]["chemin_table_entrainement"],
            index_path=racine / sorties["fusion_index"],
        )

    dataset_test = charger_dataset("test")
    observations = _extraire_observations(dataset_test)
    y = observations["y"]
    x_a = observations["x_a"]
    s = observations["s"]
    a = observations["a"]

    # Jours image du train : seul endroit où B peut être corrompue/masquée/
    # rendue incohérente de façon mesurable (a = 1). Protocole en échantillon
    # pour B (elle y a été entraînée) : on mesure la dégradation relative,
    # pas une performance de généralisation.
    observations_train = _extraire_observations(charger_dataset("train"))
    masque_image = observations_train["a"].numpy().ravel() > 0.5
    indice_image = torch.from_numpy(masque_image)
    x_a_img = observations_train["x_a"][indice_image]
    s_img = observations_train["s"][indice_image]
    a_img = observations_train["a"][indice_image]
    y_img = observations_train["y"][indice_image]
    nb_jours_image = int(masque_image.sum())

    dossiers_modeles = racine / "models"
    intensites = [0.0, 0.10, 0.25, 0.50, 1.0]
    taux_absence = [0.0, 0.25, 0.50, 1.0]
    resultats = {
        "bruit_modalite_a": [],
        "modalite_a_absente": [],
        "modalite_b_absente": [],
        "modalite_b_absente_jours_image": [],
        "corruption_modalite_b": [],
        "incoherence_modalites": [],
        "incoherence_jours_image_train": [],
        "decalage_distribution": [],
        "protocole_jours_image": (
            f"{nb_jours_image} jours image du train (a=1) ; B y a été "
            "entraînée, donc dégradations relatives uniquement, pas une "
            "performance hors échantillon. Sur le test a=0 partout."
        ),
    }

    for graine in (42, 43, 44):
        modele_a = _charger_unimodal_a(
            config, dossiers_modeles / f"unimodal_a_seed{graine}.pt"
        )
        modele_simple = _charger_fusion_simple(
            config, graine, dossiers_modeles / f"fusion_simple_seed{graine}.pt"
        )
        modele_retenue = _charger_fusion_retenue(
            config, graine, dossiers_modeles / f"fusion_retenue_seed{graine}.pt"
        )

        for intensite in intensites:
            x_bruite = bruit_gaussien_a(x_a, intensite, graine)
            predictions = {
                "unimodal_a": modele_a(x_bruite),
                "fusion_simple": modele_simple(torch.cat([x_bruite, s, a], dim=1)),
                "fusion_retenue": modele_retenue(x_bruite, s, a),
            }
            for nom, prediction in predictions.items():
                score = metriques(prediction, y)
                resultats["bruit_modalite_a"].append(
                    {"graine": graine, "intensite": intensite, "modele": nom, "rmse": float(score["rmse"])}
                )

        for taux in taux_absence:
            x_masque = masquer_lignes(x_a, taux, graine)
            predictions = {
                "unimodal_a": modele_a(x_masque),
                "fusion_simple": modele_simple(torch.cat([x_masque, s, a], dim=1)),
                "fusion_retenue": modele_retenue(x_masque, s, a),
            }
            for nom, prediction in predictions.items():
                score = metriques(prediction, y)
                resultats["modalite_a_absente"].append(
                    {"graine": graine, "taux_absence": taux, "modele": nom, "rmse": float(score["rmse"])}
                )

            # Masquage de B sur le test (a = 0 partout : courbe attendue
            # plate, désormais tracée et rapportée comme telle).
            s_masque, a_masque = _masquer_modalite_b(s, a, taux, graine)
            predictions_b = {
                "fusion_simple": modele_simple(torch.cat([x_a, s_masque, a_masque], dim=1)),
                "fusion_retenue": modele_retenue(x_a, s_masque, a_masque),
            }
            for nom, prediction in predictions_b.items():
                score = metriques(prediction, y)
                resultats["modalite_b_absente"].append(
                    {"graine": graine, "taux_absence": taux, "modele": nom, "rmse": float(score["rmse"])}
                )

            # Même masquage sur les jours image du train, où B compte.
            if nb_jours_image:
                s_img_masque, a_img_masque = _masquer_modalite_b(
                    s_img, a_img, taux, graine
                )
                with torch.no_grad():
                    prediction = modele_retenue(x_a_img, s_img_masque, a_img_masque)
                resultats["modalite_b_absente_jours_image"].append(
                    {
                        "graine": graine,
                        "taux_absence": taux,
                        "modele": "fusion_retenue",
                        "n_jours_image": nb_jours_image,
                        "rmse": float(metriques(prediction, y_img)["rmse"]),
                    }
                )

        # Corruption de s sur les jours image (a = 1), fusion retenue.
        if nb_jours_image:
            s_img_numpy = s_img.numpy().ravel()
            for type_corruption in TYPES_CORRUPTION_B:
                for intensite in intensites:
                    s_corrompu = torch.tensor(
                        corrompre_s(s_img_numpy, type_corruption, intensite, graine),
                        dtype=torch.float32,
                    ).reshape(-1, 1)
                    with torch.no_grad():
                        prediction = modele_retenue(x_a_img, s_corrompu, a_img)
                        prediction_b = modele_retenue.predire_b(s_corrompu)
                    resultats["corruption_modalite_b"].append(
                        {
                            "graine": graine,
                            "type_corruption": type_corruption,
                            "intensite": intensite,
                            "modele": "fusion_retenue",
                            "n_jours_image": nb_jours_image,
                            "rmse": float(metriques(prediction, y_img)["rmse"]),
                            "rmse_b_seule": float(
                                metriques(prediction_b, y_img)["rmse"]
                            ),
                        }
                    )

            # Incohérence : s échangé entre jours image (permutation graine
            # fixée, sans point fixe) vs s apparié au bon jour.
            s_echange = torch.tensor(
                permuter_s(s_img_numpy, graine), dtype=torch.float32
            ).reshape(-1, 1)
            with torch.no_grad():
                pred_appariee = modele_retenue(x_a_img, s_img, a_img)
                pred_echangee = modele_retenue(x_a_img, s_echange, a_img)
                pred_b_appariee = modele_retenue.predire_b(s_img)
                pred_b_echangee = modele_retenue.predire_b(s_echange)
            rmse_apparie = float(metriques(pred_appariee, y_img)["rmse"])
            rmse_echange = float(metriques(pred_echangee, y_img)["rmse"])
            resultats["incoherence_jours_image_train"].append(
                {
                    "graine": graine,
                    "modele": "fusion_retenue",
                    "n_jours_image": nb_jours_image,
                    "permutation": "sans point fixe, graine = graine du modèle",
                    "rmse_s_apparie": rmse_apparie,
                    "rmse_s_echange": rmse_echange,
                    "delta_rmse_echange_moins_apparie": rmse_echange - rmse_apparie,
                    "rmse_b_seule_s_apparie": float(
                        metriques(pred_b_appariee, y_img)["rmse"]
                    ),
                    "rmse_b_seule_s_echange": float(
                        metriques(pred_b_echangee, y_img)["rmse"]
                    ),
                }
            )

        # Dans le test officiel, a == 0 partout : l'incohérence B y reste
        # non mesurable ; elle est mesurée ci-dessus sur les jours image.
        if int(a.sum().item()) == 0:
            resultats["incoherence_modalites"].append(
                {
                    "statut": "non mesurable",
                    "motif": "aucune image presente dans le test officiel",
                    "graines": [42, 43, 44],
                    "mesure_alternative": "incoherence_jours_image_train",
                }
            )

    # Décalage annuel disponible directement dans le test 2023/2024.
    annees = np.asarray(observations["annee"])
    for annee in sorted(set(annees.tolist())):
        indice = torch.from_numpy(annees == annee)
        for graine in (42, 43, 44):
            modele_a = _charger_unimodal_a(
                config, dossiers_modeles / f"unimodal_a_seed{graine}.pt"
            )
            modele_simple = _charger_fusion_simple(
                config, graine, dossiers_modeles / f"fusion_simple_seed{graine}.pt"
            )
            modele_retenue = _charger_fusion_retenue(
                config, graine, dossiers_modeles / f"fusion_retenue_seed{graine}.pt"
            )
            predictions = {
                "unimodal_a": modele_a(x_a[indice]),
                "fusion_simple": modele_simple(torch.cat([x_a[indice], s[indice], a[indice]], dim=1)),
                "fusion_retenue": modele_retenue(x_a[indice], s[indice], a[indice]),
            }
            for nom, prediction in predictions.items():
                score = metriques(prediction, y[indice])
                resultats["decalage_distribution"].append(
                    {"graine": graine, "annee": int(annee), "modele": nom, "rmse": float(score["rmse"])}
                )

    for cle in (
        "bruit_modalite_a",
        "modalite_a_absente",
        "modalite_b_absente",
        "modalite_b_absente_jours_image",
        "corruption_modalite_b",
        "decalage_distribution",
    ):
        # rmse_b_seule ne doit pas définir les groupes du résumé principal.
        lignes = [
            {k: v for k, v in ligne.items() if k != "rmse_b_seule"}
            for ligne in resultats[cle]
        ]
        resultats[f"{cle}_resume"] = _resume_lignes(lignes)

    lignes_incoherence = resultats["incoherence_jours_image_train"]
    if lignes_incoherence:
        resultats["incoherence_jours_image_train_resume"] = {
            cle: {
                "moyenne": float(np.mean([ligne[cle] for ligne in lignes_incoherence])),
                "ecart_type": float(np.std([ligne[cle] for ligne in lignes_incoherence], ddof=0)),
            }
            for cle in (
                "rmse_s_apparie",
                "rmse_s_echange",
                "delta_rmse_echange_moins_apparie",
                "rmse_b_seule_s_apparie",
                "rmse_b_seule_s_echange",
            )
        }
    else:
        resultats["incoherence_jours_image_train_resume"] = {}

    dossier_plots = Path(sorties["dossier_plots_robustesse"])
    dossier_plots.mkdir(parents=True, exist_ok=True)
    plots = []

    def tracer_courbes(cle, axe, series):
        """series : liste de (libellé, lignes du résumé)."""
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for libelle, lignes in series:
            if not lignes:
                continue
            lignes = sorted(lignes, key=lambda ligne: ligne[axe])
            ax.plot(
                [ligne[axe] for ligne in lignes],
                [ligne["rmse_moyenne"] for ligne in lignes],
                marker="o",
                label=libelle,
            )
        ax.set_xlabel(axe)
        ax.set_ylabel("RMSE (m)")
        ax.set_title(f"Robustesse — {cle}")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
        fig.tight_layout()
        chemin = dossier_plots / f"{cle}.png"
        fig.savefig(chemin, dpi=150)
        plt.close(fig)
        plots.append(chemin.as_posix())

    for cle, axe in (
        ("bruit_modalite_a", "intensite"),
        ("modalite_a_absente", "taux_absence"),
        ("modalite_b_absente", "taux_absence"),
    ):
        resume = resultats[f"{cle}_resume"]
        tracer_courbes(
            cle,
            axe,
            [
                (modele, [ligne for ligne in resume if ligne["modele"] == modele])
                for modele in ("unimodal_a", "fusion_simple", "fusion_retenue")
            ],
        )

    resume_b_image = resultats["modalite_b_absente_jours_image_resume"]
    if resume_b_image:
        tracer_courbes(
            "modalite_b_absente_jours_image",
            "taux_absence",
            [("fusion_retenue (jours image train)", resume_b_image)],
        )

    resume_corruption = resultats["corruption_modalite_b_resume"]
    if resume_corruption:
        tracer_courbes(
            "corruption_modalite_b",
            "intensite",
            [
                (
                    type_corruption,
                    [
                        ligne
                        for ligne in resume_corruption
                        if ligne["type_corruption"] == type_corruption
                    ],
                )
                for type_corruption in TYPES_CORRUPTION_B
            ],
        )

    if lignes_incoherence:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        graines = [str(ligne["graine"]) for ligne in lignes_incoherence]
        positions = np.arange(len(graines))
        largeur = 0.35
        ax.bar(
            positions - largeur / 2,
            [ligne["rmse_s_apparie"] for ligne in lignes_incoherence],
            largeur,
            label="s apparié",
        )
        ax.bar(
            positions + largeur / 2,
            [ligne["rmse_s_echange"] for ligne in lignes_incoherence],
            largeur,
            label="s échangé (incohérent)",
        )
        ax.set_xticks(positions, graines)
        ax.set_xlabel("Graine")
        ax.set_ylabel("RMSE (m)")
        ax.set_title("Incohérence B — jours image du train")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
        fig.tight_layout()
        chemin = dossier_plots / "incoherence_jours_image_train.png"
        fig.savefig(chemin, dpi=150)
        plt.close(fig)
        plots.append(chemin.as_posix())

    resultats["plots"] = plots

    sortie_json = Path(sorties["robustesse_json"])
    sortie_json.parent.mkdir(parents=True, exist_ok=True)
    sortie_json.write_text(json.dumps(resultats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lignes_md = [
        "# Robustesse — Tâche 5 (Partie D)",
        "",
        "- Bruit gaussien sur la modalité A normalisée : 0 %, 10 %, 25 %, 50 %, 100 %.",
        "- Modalités masquées aux taux 0 %, 25 %, 50 %, 100 %.",
        "- Décalage disponible : comparaison entre les années 2023 et 2024 du test.",
        "- Incohérence entre modalités : non mesurable sur le test officiel (aucune image), mesurée sur les jours image du train par échange de s.",
        f"- Protocole jours image : {resultats['protocole_jours_image']}",
        "",
        "## Résumés",
        "",
    ]
    for cle in (
        "bruit_modalite_a_resume",
        "modalite_a_absente_resume",
        "modalite_b_absente_resume",
        "modalite_b_absente_jours_image_resume",
        "corruption_modalite_b_resume",
        "decalage_distribution_resume",
    ):
        lignes_md.append(f"### {cle}")
        if cle == "modalite_b_absente_resume":
            lignes_md.append(
                "Sur le test a = 0 partout : courbe attendue plate, tracée "
                "dans `modalite_b_absente.png`."
            )
        if cle == "corruption_modalite_b_resume":
            lignes_md.append(
                "Corruption de s sur les jours image du train (a = 1), "
                "s borné dans [0, 1] : gaussien (écart-type = intensité), "
                "saturation (amplification autour de 0,5), valeurs "
                "aberrantes (fraction remplacée par 0/1)."
            )
        for ligne in resultats[cle]:
            lignes_md.append(
                f"- {ligne}: RMSE {ligne['rmse_moyenne']:.4f} ± {ligne['rmse_ecart_type']:.4f}"
            )
        lignes_md.append("")

    lignes_md.extend([
        "### incoherence_jours_image_train",
        "",
        "s échangé entre jours image (permutation sans point fixe, graine "
        "fixée) contre s apparié au bon jour, fusion retenue :",
        "",
    ])
    for ligne in lignes_incoherence:
        lignes_md.append(
            f"- graine {ligne['graine']} : RMSE apparié {ligne['rmse_s_apparie']:.4f} m, "
            f"échangé {ligne['rmse_s_echange']:.4f} m, "
            f"Δ {ligne['delta_rmse_echange_moins_apparie']:+.4f} m "
            f"(B seule : {ligne['rmse_b_seule_s_apparie']:.4f} → {ligne['rmse_b_seule_s_echange']:.4f} m)."
        )
    resume_incoherence = resultats["incoherence_jours_image_train_resume"]
    if resume_incoherence:
        lignes_md.append(
            f"- Moyenne : apparié {resume_incoherence['rmse_s_apparie']['moyenne']:.4f} ± {resume_incoherence['rmse_s_apparie']['ecart_type']:.4f} m, "
            f"échangé {resume_incoherence['rmse_s_echange']['moyenne']:.4f} ± {resume_incoherence['rmse_s_echange']['ecart_type']:.4f} m, "
            f"Δ {resume_incoherence['delta_rmse_echange_moins_apparie']['moyenne']:+.4f} m."
        )
    lignes_md.append("")
    lignes_md.extend([f"- `{plot}`" for plot in plots])

    sortie_md = Path(sorties["robustesse_md"])
    sortie_md.write_text("\n".join(lignes_md) + "\n", encoding="utf-8")
    return sortie_json, sortie_md


def run(chemin_config):
    params = _charger_yaml(chemin_config)
    return evaluer_courbe(params, chemin_config)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.evaluation.robustesse <chemin_config>")
    json_path, md_path = run(sys.argv[1])
    print("Ecrit :", json_path, md_path)
