"""Évaluation rigoureuse du test officiel (Tâche 5, Partie A).

Lit uniquement reports/predictions_test.json (prédictions gelées, n = 687) et
produit :
- reports/evaluation_rigoureuse.json : métriques, IC 95 % bootstrap, tests de
  Wilcoxon appariés et résultats par régime / par année ;
- reports/evaluation_rigoureuse.md : synthèse lisible ;
- reports/analyse_erreurs_t5.md : analyse d'erreurs et limites ;
- reports/plots_t5/*.png : figures associées.

Tous les chiffres sont calculés à partir des fichiers d'entrée ; aucun résultat
n'est écrit en dur. La cible étant continue (niveau d'eau en mètres), les
métriques de classification (matrice de confusion, ROC, ECE) ne s'appliquent
pas et sont remplacées par le biais, le R², les sous-groupes de niveau et
l'analyse des résidus.
"""

import json
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.stats import wilcoxon

NOMS_AFFICHAGE = {
    "unimodal_a": "Unimodal A",
    "unimodal_b": "Unimodal B",
    "fusion_simple": "Fusion simple",
    "fusion_retenue": "Fusion retenue",
    "persistance": "Persistance",
    "regression_lineaire_exacte": "Régression linéaire exacte",
}

_SENS_AFFICHAGE = {
    "reference_moins_d_erreurs": "modèle de référence plus précis",
    "comparaison_moins_d_erreurs": "modèle comparé plus précis",
    "erreurs_moyennes_identiques": "erreurs moyennes identiques",
}

COULEURS = {
    "unimodal_a": "#2563eb",
    "fusion_simple": "#7c3aed",
    "fusion_retenue": "#b45309",
    "persistance": "#64748b",
    "regression_lineaire_exacte": "#0f766e",
}


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def _charger_json(chemin):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def _nom_modele(nom):
    return NOMS_AFFICHAGE.get(nom, nom)


def _moyenne_graines(modele):
    """Moyenne les prédictions des graines, journée par journée."""
    graines = modele.get("graines") or {}
    if not graines:
        raise ValueError("Le modèle ne contient aucune prédiction.")
    matrices = [np.asarray(valeurs, dtype=float) for valeurs in graines.values()]
    longueurs = {len(matrice) for matrice in matrices}
    if len(longueurs) != 1:
        raise ValueError("Les graines n'ont pas toutes la même longueur.")
    return np.mean(np.vstack(matrices), axis=0)


def calculer_metriques(y_vrai, prediction):
    """Calcule RMSE, MAE, biais (prédiction - vérité) et R²."""
    y = np.asarray(y_vrai, dtype=float).ravel()
    pred = np.asarray(prediction, dtype=float).ravel()
    if len(y) != len(pred):
        raise ValueError("La cible et la prédiction n'ont pas la même longueur.")
    if len(y) == 0:
        raise ValueError("Impossible de calculer des métriques sur un tableau vide.")
    if not (np.isfinite(y).all() and np.isfinite(pred).all()):
        raise ValueError("Les valeurs doivent être finies.")
    erreur = pred - y
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(erreur**2)) / sst if sst > 0 else None
    return {
        "rmse": float(np.sqrt(np.mean(erreur**2))),
        "mae": float(np.mean(np.abs(erreur))),
        "biais": float(np.mean(erreur)),
        "r2": float(r2) if r2 is not None else None,
    }


def _quantiles_bootstrap(valeurs, niveau_confiance):
    alpha = (1.0 - niveau_confiance) / 2.0
    bas, haut = np.quantile(valeurs, [alpha, 1.0 - alpha])
    return {
        "ic_bas": float(bas),
        "ic_haut": float(haut),
        "moyenne_bootstrap": float(np.mean(valeurs)),
    }


METHODES_BOOTSTRAP = ("blocs_mobiles", "iid")
LONGUEUR_BLOC_DEFAUT = 14


def _indices_bootstrap(rng, n, repetitions, methode, longueur_bloc):
    """Indices de rééchantillonnage (repetitions, n).

    ``iid`` tire chaque jour indépendamment (ancien comportement, conservé
    pour comparaison) ; ``blocs_mobiles`` tire des blocs contigus de
    ``longueur_bloc`` jours (moving block bootstrap), ce qui préserve
    l'autocorrélation temporelle locale des erreurs quotidiennes. Les blocs
    sont concaténés puis tronqués à n jours.
    """
    if methode == "iid":
        return rng.integers(0, n, size=(int(repetitions), n))
    if methode != "blocs_mobiles":
        raise ValueError(
            f"Méthode bootstrap inconnue : {methode!r} "
            f"(attendu : {', '.join(METHODES_BOOTSTRAP)})."
        )
    longueur = int(longueur_bloc)
    if longueur < 1:
        raise ValueError("La longueur de bloc bootstrap doit être >= 1.")
    if longueur > n:
        raise ValueError(
            "La longueur de bloc bootstrap ne peut pas dépasser le nombre "
            f"de jours ({longueur} > {n})."
        )
    nb_blocs = -(-n // longueur)  # ceil(n / longueur)
    departs = rng.integers(
        0, n - longueur + 1, size=(int(repetitions), nb_blocs)
    )
    indices = departs[:, :, None] + np.arange(longueur)[None, None, :]
    return indices.reshape(int(repetitions), nb_blocs * longueur)[:, :n]


def intervalle_bootstrap(
    y_vrai,
    prediction,
    repetitions,
    graine,
    niveau_confiance,
    methode="blocs_mobiles",
    longueur_bloc=LONGUEUR_BLOC_DEFAUT,
):
    """IC percentile bootstrap sur les jours de test pour RMSE et MAE.

    Par défaut, bootstrap par blocs mobiles (longueur de bloc configurable,
    14 jours par défaut) : les jours de test sont autocorrélés, un tirage
    i.i.d. sous-estimerait la largeur de l'intervalle. Passer
    ``methode="iid"`` reproduit l'ancien tirage jour par jour.
    """
    y = np.asarray(y_vrai, dtype=float).ravel()
    pred = np.asarray(prediction, dtype=float).ravel()
    if len(y) != len(pred):
        raise ValueError("La cible et la prédiction n'ont pas la même longueur.")
    if len(y) == 0:
        raise ValueError("Impossible de rééchantillonner un tableau vide.")
    if repetitions < 1:
        raise ValueError("Le nombre de répétitions bootstrap doit être positif.")
    if not 0.0 < niveau_confiance < 1.0:
        raise ValueError("Le niveau de confiance doit être dans ]0 ; 1[.")
    rng = np.random.default_rng(int(graine))
    indices = _indices_bootstrap(
        rng, len(y), repetitions, methode, longueur_bloc
    )
    erreurs = pred - y
    carres = erreurs**2
    absolues = np.abs(erreurs)
    rmse_boot = np.sqrt(np.mean(carres[indices], axis=1))
    mae_boot = np.mean(absolues[indices], axis=1)
    if methode == "blocs_mobiles":
        description = (
            "percentiles par bootstrap par blocs mobiles de "
            f"{int(longueur_bloc)} jours de test consécutifs"
        )
    else:
        description = "percentiles par rééchantillonnage i.i.d. des jours de test"
    return {
        "niveau_confiance": float(niveau_confiance),
        "repetitions": int(repetitions),
        "graine": int(graine),
        "methode": description,
        "methode_bootstrap": methode,
        "longueur_bloc": (
            int(longueur_bloc) if methode == "blocs_mobiles" else None
        ),
        "rmse": _quantiles_bootstrap(rmse_boot, niveau_confiance),
        "mae": _quantiles_bootstrap(mae_boot, niveau_confiance),
    }


def correction_holm(p_values):
    """P-values ajustées par la procédure de Holm (step-down), même ordre.

    Contrôle le taux d'erreur familial sans supposer l'indépendance des
    tests. Les p-values brutes restent reportées à côté des ajustées.
    """
    valeurs = [float(p) for p in p_values]
    for p in valeurs:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"P-value hors de [0 ; 1] : {p}.")
    m = len(valeurs)
    ordre = sorted(range(m), key=lambda i: valeurs[i])
    ajustees = [0.0] * m
    maximum_courant = 0.0
    for rang, indice in enumerate(ordre):
        # Rang 0 = plus petite p-value : facteur (m - rang).
        candidat = min(1.0, (m - rang) * valeurs[indice])
        maximum_courant = max(maximum_courant, candidat)
        ajustees[indice] = maximum_courant
    return ajustees


def comparer_wilcoxon_apparie(
    y_vrai,
    prediction_reference,
    prediction_comparee,
    seuil_significativite,
):
    """Test de Wilcoxon bilatéral sur les erreurs absolues appariées par jour."""
    y = np.asarray(y_vrai, dtype=float).ravel()
    ref = np.asarray(prediction_reference, dtype=float).ravel()
    comp = np.asarray(prediction_comparee, dtype=float).ravel()
    if not (len(y) == len(ref) == len(comp)):
        raise ValueError("Les tableaux appariés n'ont pas la même longueur.")
    erreurs_ref = np.abs(ref - y)
    erreurs_comp = np.abs(comp - y)
    differences = erreurs_ref - erreurs_comp
    non_nulles = differences[differences != 0]
    if len(non_nulles) == 0:
        statistique, p_value = 0.0, 1.0
    else:
        resultat = wilcoxon(
            non_nulles,
            zero_method="wilcox",
            alternative="two-sided",
        )
        statistique = float(resultat.statistic)
        p_value = float(resultat.pvalue)
    mae_ref = float(np.mean(erreurs_ref))
    mae_comp = float(np.mean(erreurs_comp))
    gain = mae_comp - mae_ref
    if abs(differences.mean()) < 1e-15:
        sens = "erreurs_moyennes_identiques"
    elif differences.mean() < 0:
        sens = "reference_moins_d_erreurs"
    else:
        sens = "comparaison_moins_d_erreurs"
    return {
        "n_paires": int(len(y)),
        "n_differences_non_nulles": int(len(non_nulles)),
        "statistique_wilcoxon": statistique,
        "p_value": p_value,
        "seuil_significativite": float(seuil_significativite),
        "significatif": bool(p_value < float(seuil_significativite)),
        "difference_moyenne_erreurs_absolues_m": float(np.mean(differences)),
        "difference_mediane_erreurs_absolues_m": float(np.median(differences)),
        "mae_reference_m": mae_ref,
        "mae_comparee_m": mae_comp,
        "gain_mae_m": float(gain),
        "gain_relatif_pct": (
            float(100.0 * gain / mae_comp) if mae_comp > 0 else None
        ),
        "sens": sens,
    }


def _metriques_par_groupe(y, pred, groupes, noms=None):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    groupes = np.asarray(groupes)
    if noms is None:
        noms = sorted(set(groupes.tolist()))
    resultat = {}
    n_total = len(y)
    for nom in noms:
        masque = groupes == nom
        effectif = int(masque.sum())
        if effectif == 0:
            resultat[str(nom)] = {"n": 0, "part_pct": 0.0}
            continue
        metriques_groupe = calculer_metriques(y[masque], pred[masque])
        metriques_groupe.pop("r2", None)
        entree = {
            "n": effectif,
            "part_pct": float(100.0 * effectif / n_total),
            **metriques_groupe,
            "y_moyen_m": float(np.mean(y[masque])),
            "prediction_moyenne_m": float(np.mean(pred[masque])),
        }
        resultat[str(nom)] = entree
    return resultat


def _contexte_modalite_b(payload, params):
    """Rassemble les éléments factuels justifiant les limites de B."""
    observations = payload["observations"]
    a = np.asarray(observations["a"], dtype=float)
    s = np.asarray(observations["s"], dtype=float)
    meta = payload["meta"]
    contexte = {
        "jours_image_test": int(np.sum(a == 1)),
        "jours_s_non_nul_test": int(np.sum(s != 0)),
        "raison_non_evaluation_unimodal_b_test": meta.get(
            "modeles_non_inclus", {}
        ).get("unimodal_b"),
        "encodage": (
            "La modalité B est résumée par un scalaire s par jour ; les "
            "prédictions sur le test ne disposent d'aucune image."
        ),
    }
    chemin = (params.get("sorties") or {}).get("unimodal_b")
    if chemin and Path(chemin).exists():
        rapport_b = _charger_json(chemin)
        contexte["jours_image_train_loo"] = int(rapport_b["jours_image"])
        contexte["dates_s_suspectes_train"] = len(
            rapport_b.get("valeurs_s_suspectes", [])
        )
        contexte["protocole_unimodal_b"] = rapport_b.get("evaluation")
        contexte["source_unimodal_b"] = str(chemin)
    return contexte


def _paires_graines(graines_reference, graines_comparees):
    """Apparie les graines de deux modèles pour un Wilcoxon par graine.

    Graines communes si les deux modèles en ont plusieurs ; si un modèle est
    déterministe (une seule graine, p. ex. « unique »), chaque graine de
    l'autre modèle lui est appariée.
    """
    ref = [str(g) for g in graines_reference]
    comp = [str(g) for g in graines_comparees]
    communes = [g for g in ref if g in comp]
    if len(ref) > 1 and len(comp) > 1 and communes:
        return [(g, g) for g in communes]
    if len(comp) == 1:
        return [(g, comp[0]) for g in ref]
    if len(ref) == 1:
        return [(ref[0], g) for g in comp]
    return list(zip(ref, comp, strict=False))


def _comparaisons_par_graine(y, modele_reference, modele_compare, seuil):
    """Wilcoxon par graine, en plus du test sur prédiction moyennée.

    Le test principal porte sur la prédiction moyennée sur les graines
    (ensembling) ; ces tests par graine montrent si la conclusion tient
    graine par graine. Correction de Holm au sein de cette famille.
    """
    graines_ref = modele_reference.get("graines") or {}
    graines_comp = modele_compare.get("graines") or {}
    lignes = []
    for graine_ref, graine_comp in _paires_graines(
        graines_ref.keys(), graines_comp.keys()
    ):
        resultat = comparer_wilcoxon_apparie(
            y,
            graines_ref[graine_ref],
            graines_comp[graine_comp],
            seuil,
        )
        lignes.append(
            {
                "graine_reference": graine_ref,
                "graine_comparee": graine_comp,
                **resultat,
            }
        )
    for ligne, p_holm in zip(
        lignes,
        correction_holm([ligne["p_value"] for ligne in lignes]),
        strict=True,
    ):
        ligne["p_value_holm"] = float(p_holm)
        ligne["significatif_holm"] = bool(p_holm < float(seuil))
    return lignes


def construire_evaluation(payload, params):
    """Calcule toutes les métriques T5 Partie A sans écrire de fichiers."""
    meta_source = payload["meta"]
    observations = payload["observations"]
    n = int(meta_source["n"])
    y = np.asarray(observations["y_vrai"], dtype=float)
    if len(y) != n:
        raise ValueError("La cible n'a pas la longueur annoncée dans meta.n.")
    dates = [str(v) for v in observations["dates"]]
    if len(dates) != n:
        raise ValueError("Les dates n'ont pas la longueur annoncée dans meta.n.")
    regimes_observes = [str(v) for v in observations["regime"]]
    annees = [int(v) for v in observations["annee"]]
    conf = params.get("evaluation") or {}
    repetitions = int(conf.get("bootstrap_repetitions", 2000))
    graine_bootstrap = int(conf.get("bootstrap_graine", 0))
    methode_bootstrap = str(conf.get("bootstrap_methode", "blocs_mobiles"))
    longueur_bloc = int(
        conf.get("bootstrap_longueur_bloc", LONGUEUR_BLOC_DEFAUT)
    )
    niveau_confiance = float(conf.get("niveau_confiance", 0.95))
    seuil = float(conf.get("seuil_significativite", 0.05))
    noms_regimes = [str(v) for v in meta_source["regimes"]["noms"]]
    if not set(regimes_observes) <= set(noms_regimes):
        raise ValueError("Régime inconnu dans les observations du test.")

    predictions = payload["predictions"]
    if not predictions:
        raise ValueError("Aucune prédiction à évaluer.")
    predictions_moyennes = {}
    resultats_modeles = {}
    for nom, modele in predictions.items():
        graines = modele.get("graines") or {}
        if not graines:
            raise ValueError(f"Aucune graine pour le modèle {nom}.")
        scores_par_graine = {}
        for graine, valeurs in graines.items():
            scores_par_graine[str(graine)] = calculer_metriques(y, valeurs)
        valeurs_rmse = [
            score["rmse"] for score in scores_par_graine.values()
        ]
        valeurs_mae = [score["mae"] for score in scores_par_graine.values()]
        prediction_moyenne = _moyenne_graines(modele)
        if len(prediction_moyenne) != n:
            raise ValueError(f"Longueur incohérente pour les prédictions {nom}.")
        predictions_moyennes[nom] = prediction_moyenne
        metriques_moyennes = calculer_metriques(y, prediction_moyenne)
        bootstrap = intervalle_bootstrap(
            y,
            prediction_moyenne,
            repetitions,
            graine_bootstrap,
            niveau_confiance,
            methode=methode_bootstrap,
            longueur_bloc=longueur_bloc,
        )
        resultats_modeles[nom] = {
            "protocole": modele.get("protocole"),
            "graines": list(graines.keys()),
            "scores_par_graine": scores_par_graine,
            "resume_graines": {
                "rmse": {
                    "moyenne": float(np.mean(valeurs_rmse)),
                    "ecart_type": float(np.std(valeurs_rmse, ddof=0)),
                },
                "mae": {
                    "moyenne": float(np.mean(valeurs_mae)),
                    "ecart_type": float(np.std(valeurs_mae, ddof=0)),
                },
            },
            "prediction_agregee": {
                "definition": (
                    "moyenne arithmétique des prédictions des graines "
                    "(la graine unique pour un modèle déterministe)"
                ),
                "n": n,
                "metriques": metriques_moyennes,
                "bootstrap": bootstrap,
            },
            "par_regime": _metriques_par_groupe(
                y, prediction_moyenne, regimes_observes, noms_regimes
            ),
            "par_annee": _metriques_par_groupe(
                y, prediction_moyenne, annees
            ),
        }

    comparaisons = []
    for comparaison in conf.get("comparaisons_wilcoxon", []):
        nom_ref = comparaison["modele_reference"]
        nom_comp = comparaison["modele_compare"]
        if nom_ref not in predictions_moyennes or nom_comp not in predictions_moyennes:
            raise ValueError(
                f"Modèle absent des prédictions pour {comparaison.get('nom')}."
            )
        resultat = comparer_wilcoxon_apparie(
            y,
            predictions_moyennes[nom_ref],
            predictions_moyennes[nom_comp],
            seuil,
        )
        comparaisons.append(
            {
                "nom": comparaison.get(
                    "nom", f"{_nom_modele(nom_ref)} vs {_nom_modele(nom_comp)}"
                ),
                "modele_reference": nom_ref,
                "modele_compare": nom_comp,
                **resultat,
                "par_graine": _comparaisons_par_graine(
                    y, predictions[nom_ref], predictions[nom_comp], seuil
                ),
            }
        )
    # Correction de Holm sur la famille des comparaisons principales ;
    # p_value / significatif (bruts) sont conservés tels quels.
    for comparaison, p_holm in zip(
        comparaisons,
        correction_holm([c["p_value"] for c in comparaisons]),
        strict=True,
    ):
        comparaison["p_value_holm"] = float(p_holm)
        comparaison["significatif_holm"] = bool(p_holm < seuil)

    nom_analyse = conf.get("modele_analyse_erreurs", "fusion_retenue")
    if nom_analyse not in predictions_moyennes:
        raise ValueError("Modèle d'analyse d'erreurs absent des prédictions.")
    nb_pires = int(conf.get("nb_pires_erreurs", 20))
    prediction_analyse = predictions_moyennes[nom_analyse]
    erreurs = prediction_analyse - y
    erreurs_absolues = np.abs(erreurs)
    indices_pires = np.argsort(-erreurs_absolues, kind="stable")[:nb_pires]
    pires_erreurs = [
        {
            "rang": rang,
            "date": dates[int(indice)],
            "y_vrai_m": float(y[int(indice)]),
            "prediction_m": float(prediction_analyse[int(indice)]),
            "erreur_m": float(erreurs[int(indice)]),
            "erreur_absolue_m": float(erreurs_absolues[int(indice)]),
            "regime": regimes_observes[int(indice)],
            "annee": annees[int(indice)],
        }
        for rang, indice in enumerate(indices_pires, start=1)
    ]
    comptes_pires_regimes = {
        nom: int(sum(1 for ligne in pires_erreurs if ligne["regime"] == nom))
        for nom in noms_regimes
    }
    annees_triees = sorted(set(annees))
    analyse_erreurs = {
        "modele": nom_analyse,
        "definition_prediction": (
            "prédictions moyennées sur les graines, comparées à la cible "
            "observée jour par jour"
        ),
        "metriques_globales": resultats_modeles[nom_analyse][
            "prediction_agregee"
        ]["metriques"],
        "quantiles_erreur_absolue_m": {
            f"p{int(q)}": float(np.quantile(erreurs_absolues, q / 100.0))
            for q in (50, 90, 95, 99)
        },
        "par_regime": resultats_modeles[nom_analyse]["par_regime"],
        "par_annee": resultats_modeles[nom_analyse]["par_annee"],
        "nb_pires_erreurs": len(pires_erreurs),
        "pires_erreurs": pires_erreurs,
        "repartition_pires_erreurs_par_regime": comptes_pires_regimes,
        "pires_erreurs_surestimation": int(
            sum(1 for ligne in pires_erreurs if ligne["erreur_m"] > 0)
        ),
        "pires_erreurs_sous_estimation": int(
            sum(1 for ligne in pires_erreurs if ligne["erreur_m"] < 0)
        ),
        "annees_couvertes": annees_triees,
        "limites_modalite_b": _contexte_modalite_b(payload, params),
    }

    return {
        "meta": {
            "split": meta_source.get("split", "test"),
            "n": n,
            "date_debut": meta_source.get("date_debut"),
            "date_fin": meta_source.get("date_fin"),
            "protocole": meta_source.get("protocole"),
            "regimes": meta_source.get("regimes"),
            "images": meta_source.get("images"),
            "modeles_inclus": list(predictions.keys()),
            "modeles_non_inclus": meta_source.get("modeles_non_inclus", {}),
            "agregation_graines": (
                "Les scores par graine sont résumés par moyenne ± écart-type "
                "(ddof=0, comme en Tâche 4). Les IC 95 % bootstrap, les "
                "métriques par sous-groupe et les tests de Wilcoxon portent "
                "sur la prédiction moyennée sur les graines, jour par jour."
            ),
            "bootstrap": {
                "repetitions": repetitions,
                "graine": graine_bootstrap,
                "niveau_confiance": niveau_confiance,
                "unite": "jour de test",
                "methode": methode_bootstrap,
                "longueur_bloc": (
                    longueur_bloc
                    if methode_bootstrap == "blocs_mobiles"
                    else None
                ),
                "meme_reechantillonnage_pour_tous_les_modeles": True,
                "limite": (
                    "Les jours de test sont autocorrélés : le bootstrap par "
                    "blocs mobiles préserve cette dépendance locale, "
                    "contrairement au tirage i.i.d. (disponible via "
                    "evaluation.bootstrap_methode = 'iid'), dont les "
                    "intervalles sont optimistes."
                    if methode_bootstrap == "blocs_mobiles"
                    else "Tirage i.i.d. des jours : intervalles optimistes "
                    "car les jours de test sont autocorrélés ; préférer "
                    "evaluation.bootstrap_methode = 'blocs_mobiles'."
                ),
            },
            "test_statistique": {
                "methode": (
                    "test de Wilcoxon bilatéral sur les erreurs absolues "
                    "appariées par jour de test"
                ),
                "seuil_significativite": seuil,
                "correction_comparaisons_multiples": (
                    "p-values brutes (p_value) et ajustées par Holm "
                    "(p_value_holm) sur la famille des comparaisons "
                    "principales ; significatif_holm au même seuil."
                ),
                "par_graine": (
                    "Chaque comparaison principale (prédiction moyennée sur "
                    "les graines) est doublée de tests de Wilcoxon par "
                    "graine (champ par_graine), avec correction de Holm au "
                    "sein de cette famille par comparaison."
                ),
                "adaptation_regression": (
                    "La cible est continue : le test de McNemar n'est pas "
                    "adapté, d'où un test de Wilcoxon sur les erreurs "
                    "absolues appariées. Les prédictions sont moyennées sur "
                    "les graines avant le test principal."
                ),
            },
            "metriques_complementaires": (
                "Biais, R², résultats par régime de niveau et par année. "
                "Matrice de confusion, ROC et ECE non applicables à une "
                "régression continue sans probabilités."
            ),
        },
        "modeles": resultats_modeles,
        "comparaisons_wilcoxon": comparaisons,
        "analyse_erreurs": analyse_erreurs,
    }


def _fmt(valeur, decimales=4):
    if valeur is None:
        return "n/a"
    return f"{float(valeur):.{decimales}f}"


def _pm(bloc, decimales=4):
    return (
        f"{_fmt(bloc['moyenne'], decimales)} ± "
        f"{_fmt(bloc['ecart_type'], decimales)}"
    )


def _ic(bloc, decimales=4):
    return f"[{_fmt(bloc['ic_bas'], decimales)} ; {_fmt(bloc['ic_haut'], decimales)}]"


def _rediger_evaluation_md(evaluation):
    meta = evaluation["meta"]
    lignes = [
        "# Évaluation rigoureuse — Tâche 5 (Partie A)",
        "",
        "## Protocole",
        "",
        f"- Jeu d'évaluation : {meta['split']} officiel, "
        f"{meta['date_debut']} → {meta['date_fin']}, n = {meta['n']} jours.",
        f"- {meta['agregation_graines']}",
        f"- Bootstrap : {meta['bootstrap']['repetitions']} rééchantillonnages "
        + (
            f"par blocs mobiles de {meta['bootstrap'].get('longueur_bloc')} "
            "jours consécutifs "
            if meta["bootstrap"].get("methode") == "blocs_mobiles"
            else "i.i.d. des jours de test "
        )
        + f"(graine {meta['bootstrap']['graine']}, "
        f"IC {100.0 * meta['bootstrap']['niveau_confiance']:.0f} % par percentiles, "
        "même tirage pour tous les modèles). "
        f"{meta['bootstrap'].get('limite', '')}",
        f"- Test statistique : {meta['test_statistique']['methode']} "
        f"(seuil {meta['test_statistique']['seuil_significativite']}). "
        f"{meta['test_statistique'].get('correction_comparaisons_multiples', '')} "
        f"{meta['test_statistique'].get('par_graine', '')}",
        f"- Métriques complémentaires : {meta['metriques_complementaires']}",
        "",
        "## Métriques globales sur le test",
        "",
        "| Modèle | RMSE par graine (moy. ± é.-t.) | MAE par graine (moy. ± é.-t.) "
        "| RMSE prédiction moyennée | IC 95 % RMSE | MAE prédiction moyennée "
        "| IC 95 % MAE | Biais (m) | R² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nom, modele in evaluation["modeles"].items():
        resume = modele["resume_graines"]
        agrege = modele["prediction_agregee"]
        metriques = agrege["metriques"]
        boot = agrege["bootstrap"]
        lignes.append(
            f"| {_nom_modele(nom)} | {_pm(resume['rmse'])} | {_pm(resume['mae'])} "
            f"| {_fmt(metriques['rmse'])} | {_ic(boot['rmse'])} "
            f"| {_fmt(metriques['mae'])} | {_ic(boot['mae'])} "
            f"| {_fmt(metriques['biais'])} | {_fmt(metriques['r2'])} |"
        )

    lignes.extend(
        [
            "",
            "## Comparaisons appariées (Wilcoxon)",
            "",
            "| Comparaison | Paires | Paires non nulles | W | p-value brute | "
            "p-value Holm | Significatif (brut / Holm) | "
            "Diff. moyenne erreurs absolues (m) | Gain MAE (m) | "
            "Gain relatif (%) | Sens |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
        ]
    )
    for comparaison in evaluation["comparaisons_wilcoxon"]:
        lignes.append(
            f"| {comparaison['nom']} | {comparaison['n_paires']} "
            f"| {comparaison['n_differences_non_nulles']} "
            f"| {_fmt(comparaison['statistique_wilcoxon'])} "
            f"| {_fmt(comparaison['p_value'])} "
            f"| {_fmt(comparaison.get('p_value_holm'))} "
            f"| {'oui' if comparaison['significatif'] else 'non'} / "
            f"{'oui' if comparaison.get('significatif_holm') else 'non'} "
            f"| {_fmt(comparaison['difference_moyenne_erreurs_absolues_m'])} "
            f"| {_fmt(comparaison['gain_mae_m'])} "
            f"| {_fmt(comparaison['gain_relatif_pct'], 2)} "
            f"| {_SENS_AFFICHAGE.get(comparaison['sens'], comparaison['sens'])} |"
        )
    lignes.extend(
        [
            "",
            "### Wilcoxon par graine (sensibilité)",
            "",
            "Le tableau ci-dessus porte sur la prédiction moyennée sur les "
            "graines ; celui-ci répète le test graine par graine (correction "
            "de Holm au sein de chaque comparaison).",
            "",
            "| Comparaison | Graine réf. | Graine comparée | p-value brute | "
            "p-value Holm | Significatif (brut / Holm) | Gain MAE (m) | Sens |",
            "|---|---|---|---:|---:|---|---:|---|",
        ]
    )
    for comparaison in evaluation["comparaisons_wilcoxon"]:
        for ligne_graine in comparaison.get("par_graine", []):
            lignes.append(
                f"| {comparaison['nom']} "
                f"| {ligne_graine['graine_reference']} "
                f"| {ligne_graine['graine_comparee']} "
                f"| {_fmt(ligne_graine['p_value'])} "
                f"| {_fmt(ligne_graine.get('p_value_holm'))} "
                f"| {'oui' if ligne_graine['significatif'] else 'non'} / "
                f"{'oui' if ligne_graine.get('significatif_holm') else 'non'} "
                f"| {_fmt(ligne_graine['gain_mae_m'])} "
                f"| {_SENS_AFFICHAGE.get(ligne_graine['sens'], ligne_graine['sens'])} |"
            )

    lignes.extend(
        [
            "",
            "Lecture : une différence moyenne négative signifie que le modèle "
            "de référence a des erreurs absolues plus faibles que le modèle "
            "comparé ; un gain MAE positif va dans le même sens.",
            "",
            "## Métriques par régime de niveau",
            "",
            "| Modèle | Régime | n | Part (%) | RMSE | MAE | Biais |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for nom, modele in evaluation["modeles"].items():
        for regime, bloc in modele["par_regime"].items():
            if bloc.get("n", 0) == 0:
                continue
            lignes.append(
                f"| {_nom_modele(nom)} | {regime} | {bloc['n']} "
                f"| {_fmt(bloc['part_pct'], 1)} | {_fmt(bloc['rmse'])} "
                f"| {_fmt(bloc['mae'])} | {_fmt(bloc['biais'])} |"
            )

    lignes.extend(
        [
            "",
            "## Métriques par année",
            "",
            "| Modèle | Année | n | Part (%) | RMSE | MAE | Biais |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for nom, modele in evaluation["modeles"].items():
        for annee, bloc in modele["par_annee"].items():
            lignes.append(
                f"| {_nom_modele(nom)} | {annee} | {bloc['n']} "
                f"| {_fmt(bloc['part_pct'], 1)} | {_fmt(bloc['rmse'])} "
                f"| {_fmt(bloc['mae'])} | {_fmt(bloc['biais'])} |"
            )

    lignes.extend(
        [
            "",
            "## Limites de l'évaluation",
            "",
            "- La cible est continue : pas de matrice de confusion, de courbes "
            "ROC / précision-rappel ni d'ECE ; les sous-groupes de niveau et "
            "l'analyse des résidus remplacent les résultats par classe.",
            "- Les prédictions du test sont gelées et aucune décision de modèle "
            "ne les utilise ; elles servent uniquement à cette évaluation.",
            "- Voir `reports/analyse_erreurs_t5.md` pour l'analyse des pires "
            "erreurs et les limites de la modalité B.",
            "",
        ]
    )
    return "\n".join(lignes)


def _rediger_analyse_erreurs_md(evaluation):
    analyse = evaluation["analyse_erreurs"]
    nom = analyse["modele"]
    globales = analyse["metriques_globales"]
    quantiles = analyse["quantiles_erreur_absolue_m"]
    limites = analyse["limites_modalite_b"]
    lignes = [
        "# Analyse des erreurs — Tâche 5 (Partie A)",
        "",
        f"Modèle analysé : **{_nom_modele(nom)}** ({analyse['definition_prediction']}).",
        "",
        "## Résumé quantitatif",
        "",
        f"- RMSE globale : {_fmt(globales['rmse'])} m.",
        f"- MAE globale : {_fmt(globales['mae'])} m.",
        f"- Biais global (prédiction - vérité) : {_fmt(globales['biais'])} m.",
        f"- Erreur absolue médiane : {_fmt(quantiles['p50'])} m ; "
        f"p90 : {_fmt(quantiles['p90'])} m ; p95 : {_fmt(quantiles['p95'])} m ; "
        f"p99 : {_fmt(quantiles['p99'])} m.",
        "",
        "## Erreurs par régime de niveau",
        "",
        "| Régime | n | RMSE | MAE | Biais |",
        "|---|---:|---:|---:|---:|",
    ]
    for regime, bloc in analyse["par_regime"].items():
        if bloc.get("n", 0) == 0:
            continue
        lignes.append(
            f"| {regime} | {bloc['n']} | {_fmt(bloc['rmse'])} "
            f"| {_fmt(bloc['mae'])} | {_fmt(bloc['biais'])} |"
        )
    blocs_valides = [
        (regime, bloc)
        for regime, bloc in analyse["par_regime"].items()
        if bloc.get("n", 0) > 0
    ]
    regime_mae_max, bloc_mae_max = max(
        blocs_valides, key=lambda item: item[1]["mae"]
    )
    regime_biais_max, bloc_biais_max = max(
        blocs_valides, key=lambda item: abs(item[1]["biais"])
    )
    annees = [
        (annee, bloc)
        for annee, bloc in analyse["par_annee"].items()
        if bloc.get("n", 0) > 0
    ]
    annee_mae_max, bloc_annee_max = max(
        annees, key=lambda item: item[1]["mae"]
    )
    lignes.extend(
        [
            "",
            f"- Le régime avec la MAE la plus élevée est « {regime_mae_max} » "
            f"({_fmt(bloc_mae_max['mae'])} m sur {bloc_mae_max['n']} jours).",
            f"- Le biais absolu le plus élevé est dans le régime "
            f"« {regime_biais_max} » ({_fmt(bloc_biais_max['biais'])} m).",
            f"- L'année avec la MAE la plus élevée est {annee_mae_max} "
            f"({_fmt(bloc_annee_max['mae'])} m sur {bloc_annee_max['n']} jours).",
            "",
            "## Pires erreurs",
            "",
            f"Les {analyse['nb_pires_erreurs']} plus grandes erreurs absolues "
            f"({analyse['pires_erreurs_surestimation']} surestimations, "
            f"{analyse['pires_erreurs_sous_estimation']} sous-estimations) :",
            "",
            "| Rang | Date | Niveau observé (m) | Prédiction (m) | Erreur (m) | "
            "|Erreur| (m) | Régime | Année |",
            "|---:|---|---:|---:|---:|---:|---|---:|",
        ]
    )
    for ligne in analyse["pires_erreurs"]:
        lignes.append(
            f"| {ligne['rang']} | {ligne['date']} | {_fmt(ligne['y_vrai_m'])} "
            f"| {_fmt(ligne['prediction_m'])} | {_fmt(ligne['erreur_m'])} "
            f"| {_fmt(ligne['erreur_absolue_m'])} | {ligne['regime']} "
            f"| {ligne['annee']} |"
        )
    repartition = analyse["repartition_pires_erreurs_par_regime"]
    regime_pires_max = max(repartition, key=repartition.get)
    lignes.extend(
        [
            "",
            f"- Régime le plus fréquent parmi ces pires erreurs : "
            f"« {regime_pires_max} » ({repartition[regime_pires_max]} cas sur "
            f"{analyse['nb_pires_erreurs']}).",
            "",
            "## Limites de la modalité B",
            "",
            f"- Jours avec image dans le test officiel : "
            f"{limites['jours_image_test']} ; jours avec s non nul : "
            f"{limites['jours_s_non_nul_test']}.",
            "- La modalité B est encodée par un scalaire `s` par jour, ce qui "
            "résume fortement l'information image et ne permet pas d'analyser "
            "la qualité spatiale des scènes ni un désaccord fin entre modalités.",
        ]
    )
    if "jours_image_train_loo" in limites:
        lignes.append(
            f"- L'évaluation de Unimodal B est un leave-one-out sur "
            f"{limites['jours_image_train_loo']} jours image du train "
            f"({limites['dates_s_suspectes_train']} dates avec `s` suspect), "
            f"protocole : {limites.get('protocole_unimodal_b')} ; elle ne "
            "constitue pas une évaluation sur le test officiel."
        )
    if limites.get("raison_non_evaluation_unimodal_b_test"):
        lignes.append(
            f"- Motif d'exclusion du test : "
            f"{limites['raison_non_evaluation_unimodal_b_test']}"
        )
    lignes.extend(
        [
            "",
            "## Limites générales",
            "",
            "- L'analyse porte sur le test officiel 2023-2024 uniquement ; les "
            "conclusions sur les sous-groupes doivent tenir compte de leurs "
            "effectifs respectifs.",
            "- Les erreurs ne peuvent pas être reliées à la qualité d'une image "
            "ou à un désaccord A/B sur le test, faute d'images dans ce split ; "
            "les expériences de robustesse de la Partie D sont nécessaires pour "
            "explorer ces mécanismes.",
            "",
        ]
    )
    return "\n".join(lignes)


def run(chemin_config):
    params = _charger_yaml(chemin_config)
    sorties = params["sorties"]
    payload = _charger_json(sorties["predictions_test"])
    evaluation = construire_evaluation(payload, params)
    observations_graphiques = {
        "dates": [date.fromisoformat(str(d)) for d in payload["observations"]["dates"]],
        "y": np.asarray(payload["observations"]["y_vrai"], dtype=float),
        "predictions": {
            nom: _moyenne_graines(modele)
            for nom, modele in payload["predictions"].items()
        },
    }
    plots = _tracer_graphiques(
        evaluation, sorties["dossier_plots_t5"], observations_graphiques
    )
    evaluation["plots"] = plots

    chemin_json = Path(sorties["evaluation_rigoureuse_json"])
    chemin_json.parent.mkdir(parents=True, exist_ok=True)
    chemin_json.write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    chemin_md = Path(sorties["evaluation_rigoureuse_md"])
    chemin_md.parent.mkdir(parents=True, exist_ok=True)
    chemin_md.write_text(
        _rediger_evaluation_md(evaluation), encoding="utf-8"
    )
    chemin_erreurs = Path(sorties["analyse_erreurs_md"])
    chemin_erreurs.parent.mkdir(parents=True, exist_ok=True)
    chemin_erreurs.write_text(
        _rediger_analyse_erreurs_md(evaluation), encoding="utf-8"
    )
    return {
        "json": chemin_json,
        "markdown": chemin_md,
        "analyse_erreurs": chemin_erreurs,
        "plots": plots,
    }


def _tracer_graphiques(evaluation, dossier, observations):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    plots = []
    noms = list(evaluation["modeles"].keys())
    labels = [_nom_modele(nom) for nom in noms]
    rmse = np.array(
        [
            evaluation["modeles"][nom]["prediction_agregee"]["metriques"]["rmse"]
            for nom in noms
        ]
    )
    bas = np.array(
        [
            evaluation["modeles"][nom]["prediction_agregee"]["bootstrap"]["rmse"][
                "ic_bas"
            ]
            for nom in noms
        ]
    )
    haut = np.array(
        [
            evaluation["modeles"][nom]["prediction_agregee"]["bootstrap"]["rmse"][
                "ic_haut"
            ]
            for nom in noms
        ]
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(noms))
    couleurs = [COULEURS.get(nom, "#334155") for nom in noms]
    ax.bar(
        x,
        rmse,
        yerr=[rmse - bas, haut - rmse],
        capsize=4,
        color=couleurs,
        alpha=0.9,
        edgecolor="#1e293b",
        linewidth=0.6,
    )
    for xi, valeur, ic_haut in zip(x, rmse, haut, strict=True):
        ax.text(
            xi,
            ic_haut + max(rmse) * 0.015,
            f"{valeur:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("RMSE sur le test (m)")
    ax.set_title(
        f"RMSE et IC 95 % bootstrap — test {evaluation['meta']['date_debut']} "
        f"→ {evaluation['meta']['date_fin']} (n = {evaluation['meta']['n']})"
    )
    ax.set_ylim(0, max(rmse) * 1.35)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    chemin = dossier / "rmse_ic95_bootstrap.png"
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    plots.append(chemin.as_posix())

    nom_analyse = evaluation["analyse_erreurs"]["modele"]
    y = observations["y"]
    prediction = observations["predictions"][nom_analyse]
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.scatter(
        y,
        prediction,
        s=14,
        alpha=0.55,
        color=COULEURS.get(nom_analyse, "#b45309"),
    )
    borne_min = min(float(y.min()), float(prediction.min()))
    borne_max = max(float(y.max()), float(prediction.max()))
    ax.plot(
        [borne_min, borne_max],
        [borne_min, borne_max],
        color="#1e293b",
        linestyle="--",
    )
    ax.set_xlabel("Niveau observé (m)")
    ax.set_ylabel("Niveau prédit (m)")
    ax.set_title(f"Prédiction vs observation — {_nom_modele(nom_analyse)}")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    chemin = dossier / "prediction_vs_observation.png"
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    plots.append(chemin.as_posix())

    par_regime = evaluation["analyse_erreurs"]["par_regime"]
    regimes = [r for r, bloc in par_regime.items() if bloc.get("n", 0) > 0]
    rmse_reg = [par_regime[r]["rmse"] for r in regimes]
    mae_reg = [par_regime[r]["mae"] for r in regimes]
    x = np.arange(len(regimes))
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.bar(x - 0.18, rmse_reg, width=0.36, label="RMSE", color="#b45309", alpha=0.9)
    ax.bar(x + 0.18, mae_reg, width=0.36, label="MAE", color="#2563eb", alpha=0.9)
    for xi, valeur in zip(x - 0.18, rmse_reg, strict=True):
        ax.text(xi, valeur, f"{valeur:.4f}", ha="center", va="bottom", fontsize=8)
    for xi, valeur in zip(x + 0.18, mae_reg, strict=True):
        ax.text(xi, valeur, f"{valeur:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("Erreur (m)")
    ax.set_title(
        f"Erreurs par régime — {_nom_modele(nom_analyse)} "
        f"(n = {evaluation['meta']['n']})"
    )
    ax.set_ylim(0, max(rmse_reg + mae_reg) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    chemin = dossier / "erreurs_par_regime.png"
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    plots.append(chemin.as_posix())

    dates = observations["dates"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(
        dates,
        y - prediction,
        color=COULEURS.get(nom_analyse, "#b45309"),
        linewidth=0.8,
        alpha=0.8,
    )
    ax.axhline(0.0, color="#1e293b", linestyle="--", linewidth=0.9)
    ax.set_ylabel("Résidu (observé - prédit, m)")
    ax.set_title(f"Résidus temporels — {_nom_modele(nom_analyse)}")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    chemin = dossier / "residus_temporels.png"
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    plots.append(chemin.as_posix())
    return plots


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(
            "Usage : python -m src.evaluation.evaluation_rigoureuse "
            "<chemin_config>"
        )
    resultats = run(sys.argv[1])
    print("Ecrit :", resultats["json"])
    print("Ecrit :", resultats["markdown"])
    print("Ecrit :", resultats["analyse_erreurs"])
    for plot in resultats["plots"]:
        print("Ecrit :", plot)
