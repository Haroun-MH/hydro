"""Contrôle de cohérence entre les rapports commités (Tâches 4 et 5).

Vérifie que les mêmes grandeurs (beta de la fusion retenue, RMSE test par
graine et RMSE test de la prédiction moyennée sur les graines) portent les
mêmes valeurs dans :

- ``reports/comparaison_tache4.json`` ;
- ``reports/fusion_retenue.json`` ;
- ``reports/evaluation_rigoureuse.json`` ;
- ``reports/ablations_t5.json`` ;
- ``reports/selection_modele_t5.json``.

Un fichier absent est un avertissement (contrôles concernés ignorés), pas
une incohérence. Toute valeur divergente au-delà de la tolérance, tout
chemin absolu (p. ex. ``C:/...``) dans la sélection et tout modèle final
qui ne maximise pas le score reporté sont des incohérences : le code de
sortie est alors non nul, pour pouvoir brancher ce contrôle en CI.

Usage : ``python -m src.evaluation.coherence [configs/params.yaml]``
(sans argument, les chemins par défaut sous ``reports/`` sont utilisés ;
avec un fichier de paramètres, les chemins viennent de sa section
``sorties`` quand ils y figurent).
"""

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

CHEMINS_DEFAUT = {
    "comparaison_tache4": "reports/comparaison_tache4.json",
    "fusion_retenue": "reports/fusion_retenue.json",
    "evaluation_rigoureuse": "reports/evaluation_rigoureuse.json",
    "ablations": "reports/ablations_t5.json",
    "selection_modele": "reports/selection_modele_t5.json",
}

# Clés de la section ``sorties`` de configs/params.yaml, quand elles existent.
_CLES_SORTIES = {
    "comparaison_tache4": "comparaison_json",
    "fusion_retenue": "fusion_retenue",
    "evaluation_rigoureuse": "evaluation_rigoureuse_json",
    "ablations": "ablations_json",
    "selection_modele": "selection_json",
}

# Noms d'affichage du tableau T4 -> identifiants des rapports T5.
_MODELES_COMPARAISON = {
    "Unimodal A": "unimodal_a",
    "Fusion simple": "fusion_simple",
    "Fusion retenue": "fusion_retenue",
}

# Lignes d'ablation -> modèle de l'évaluation rigoureuse (RMSE agrégé test).
_LIGNES_ABLATIONS = {
    "Modèle complet (fusion retenue)": "fusion_retenue",
    "Sans modalité B (A seule)": "unimodal_a",
    "Fusion retenue -> concaténation": "fusion_simple",
}

_MOTIF_CHEMIN_ABSOLU = re.compile(r"^([A-Za-z]:[\\/]|/|\\\\)")

TOLERANCE_DEFAUT = 1e-6


def _charger_rapports(chemins):
    """Charge les rapports présents ; absent = avertissement, illisible = erreur."""
    rapports = {}
    avertissements = []
    incoherences = []
    for nom, chemin in chemins.items():
        chemin = Path(chemin)
        if not chemin.exists():
            avertissements.append(
                f"Fichier absent : {chemin.as_posix()} "
                "(contrôles concernés ignorés)."
            )
            rapports[nom] = None
            continue
        try:
            rapports[nom] = json.loads(chemin.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            incoherences.append(
                f"Fichier illisible : {chemin.as_posix()} ({exc})."
            )
            rapports[nom] = None
    return rapports, avertissements, incoherences


def _valeur(rapport, *cles):
    """Valeur imbriquée ou None si un niveau manque (contrôle ignoré)."""
    courant = rapport
    for cle in cles:
        if not isinstance(courant, dict) or cle not in courant:
            return None
        courant = courant[cle]
    return courant


class _Controles:
    """Accumule contrôles effectués et incohérences détectées."""

    def __init__(self, tolerance):
        self.tolerance = float(tolerance)
        self.controles = []
        self.incoherences = []

    def comparer(self, libelle, valeurs):
        """Compare {source: valeur} ; ignore les sources sans valeur."""
        presentes = {
            source: float(valeur)
            for source, valeur in valeurs.items()
            if valeur is not None
        }
        if len(presentes) < 2:
            return
        self.controles.append(libelle)
        ecart = max(presentes.values()) - min(presentes.values())
        if ecart > self.tolerance:
            detail = ", ".join(
                f"{source} = {valeur:.6f}"
                for source, valeur in presentes.items()
            )
            self.incoherences.append(
                f"Incohérence ({libelle}) : {detail} "
                f"(écart {ecart:.6f} > tolérance {self.tolerance:g})."
            )


def _rmse_graine_evaluation(evaluation, modele):
    return _valeur(
        evaluation, "modeles", modele, "resume_graines", "rmse", "moyenne"
    )


def _rmse_agrege_evaluation(evaluation, modele):
    return _valeur(
        evaluation,
        "modeles",
        modele,
        "prediction_agregee",
        "metriques",
        "rmse",
    )


def verifier_coherence(chemins=None, tolerance=TOLERANCE_DEFAUT):
    """Vérifie la cohérence des rapports ; renvoie un bilan structuré.

    ``chemins`` : {nom_rapport: chemin} (défaut : CHEMINS_DEFAUT).
    Le bilan contient ``incoherences``, ``avertissements`` et ``controles``
    (libellés des comparaisons effectivement effectuées).
    """
    chemins = {**CHEMINS_DEFAUT, **(chemins or {})}
    rapports, avertissements, incoherences = _charger_rapports(chemins)
    controles = _Controles(tolerance)
    comparaison = rapports.get("comparaison_tache4")
    fusion_retenue = rapports.get("fusion_retenue")
    evaluation = rapports.get("evaluation_rigoureuse")
    ablations = rapports.get("ablations")
    selection = rapports.get("selection_modele")

    # --- Beta de la fusion retenue -------------------------------------
    beta_par_graine = None
    par_graine = _valeur(fusion_retenue, "par_graine")
    if isinstance(par_graine, list) and par_graine:
        betas = [
            ligne["beta_calibre"]
            for ligne in par_graine
            if isinstance(ligne, dict) and ligne.get("beta_calibre") is not None
        ]
        if betas:
            beta_par_graine = sum(betas) / len(betas)
    controles.comparer(
        "beta moyen de la fusion retenue",
        {
            "comparaison_tache4.json": _valeur(
                comparaison, "fusion_retenue_beta", "moyenne"
            ),
            "fusion_retenue.json": _valeur(fusion_retenue, "beta", "moyenne"),
            "fusion_retenue.json (moyenne des beta par graine)": beta_par_graine,
        },
    )

    # --- RMSE test par graine (moyenne des RMSE de chaque graine) ------
    lignes_comparaison = {}
    tableau = _valeur(comparaison, "tableau_test_officiel")
    if isinstance(tableau, list):
        for ligne in tableau:
            if isinstance(ligne, dict):
                modele = _MODELES_COMPARAISON.get(ligne.get("modele"))
                if modele:
                    lignes_comparaison[modele] = ligne.get("test_rmse_moy")
    lignes_ablations = {}
    configurations = _valeur(ablations, "configurations")
    if isinstance(configurations, list):
        for ligne in configurations:
            if isinstance(ligne, dict) and ligne.get("configuration"):
                lignes_ablations[ligne["configuration"]] = ligne
    for modele in ("unimodal_a", "fusion_simple", "fusion_retenue"):
        valeurs = {
            "comparaison_tache4.json": lignes_comparaison.get(modele),
            "evaluation_rigoureuse.json": _rmse_graine_evaluation(
                evaluation, modele
            ),
        }
        if modele == "fusion_retenue":
            valeurs["fusion_retenue.json"] = _valeur(
                fusion_retenue, "resume", "test", "rmse", "moyenne"
            )
            ligne_complet = lignes_ablations.get(
                "Modèle complet (fusion retenue)", {}
            )
            valeurs["ablations_t5.json"] = ligne_complet.get("rmse_moyenne")
        controles.comparer(f"RMSE test par graine de {modele}", valeurs)

    # --- RMSE test agrégé (prédiction moyennée sur les graines) --------
    for libelle_ligne, modele in _LIGNES_ABLATIONS.items():
        ligne = lignes_ablations.get(libelle_ligne, {})
        controles.comparer(
            f"RMSE test agrégé de {modele}",
            {
                "evaluation_rigoureuse.json": _rmse_agrege_evaluation(
                    evaluation, modele
                ),
                "ablations_t5.json": ligne.get("rmse_agrege_test"),
                "selection_modele_t5.json": _valeur(
                    selection, "performance_rmse_test", modele
                ),
            },
        )

    # --- Écarts d'ablation vs modèle complet ---------------------------
    ligne_complet = lignes_ablations.get("Modèle complet (fusion retenue)", {})
    rmse_complet = ligne_complet.get("rmse_agrege_test")
    if rmse_complet is not None:
        for libelle_ligne, ligne in lignes_ablations.items():
            rmse = ligne.get("rmse_agrege_test")
            ecart = ligne.get("ecart_rmse")
            if rmse is None or ecart is None:
                continue
            controles.comparer(
                f"écart RMSE de l'ablation « {libelle_ligne} »",
                {
                    "ablations_t5.json (ecart_rmse)": ecart,
                    "recalculé (rmse_agrege_test - complet)": rmse
                    - rmse_complet,
                },
            )

    # --- Sélection : chemins relatifs et modèle final cohérent ---------
    if selection is not None:
        controles.controles.append("chemins de la sélection relatifs")
        chemins_selection = []
        checkpoint = selection.get("modele_final_checkpoint")
        if isinstance(checkpoint, str):
            chemins_selection.append(checkpoint)
        for entree in selection.get("modele_final_checkpoints") or []:
            if isinstance(entree, dict) and isinstance(
                entree.get("chemin"), str
            ):
                chemins_selection.append(entree["chemin"])
            elif isinstance(entree, str):
                chemins_selection.append(entree)
        for chemin in chemins_selection:
            if _MOTIF_CHEMIN_ABSOLU.match(chemin):
                incoherences.append(
                    "Incohérence (chemin absolu dans "
                    f"selection_modele_t5.json) : {chemin} — utiliser un "
                    "chemin relatif à la racine du dépôt."
                )
        scores = selection.get("scores_normalises")
        modele_final = selection.get("modele_final")
        if isinstance(scores, dict) and scores and modele_final:
            controles.controles.append("modèle final = meilleur score")
            meilleur = max(scores, key=lambda nom: scores[nom])
            if modele_final != meilleur:
                incoherences.append(
                    "Incohérence (modèle final) : selection_modele_t5.json "
                    f"désigne {modele_final} alors que le meilleur score "
                    f"reporté est celui de {meilleur}."
                )

    return {
        "incoherences": incoherences + controles.incoherences,
        "avertissements": avertissements,
        "controles": controles.controles,
        "tolerance": float(tolerance),
    }


def chemins_depuis_params(params):
    """Chemins des rapports depuis la section ``sorties`` des paramètres."""
    sorties = (params or {}).get("sorties") or {}
    chemins = dict(CHEMINS_DEFAUT)
    for nom, cle in _CLES_SORTIES.items():
        if sorties.get(cle):
            chemins[nom] = sorties[cle]
    return chemins


def main(argv=None):
    parseur = argparse.ArgumentParser(
        description=(
            "Vérifie la cohérence (beta, RMSE) entre les rapports "
            "Tâche 4 / Tâche 5 commités."
        )
    )
    parseur.add_argument(
        "config",
        nargs="?",
        help="chemin de configs/params.yaml (optionnel)",
    )
    parseur.add_argument(
        "--tolerance",
        type=float,
        default=TOLERANCE_DEFAUT,
        help="écart absolu maximal toléré (défaut : %(default)g)",
    )
    arguments = parseur.parse_args(argv)
    chemins = dict(CHEMINS_DEFAUT)
    if arguments.config:
        params = yaml.safe_load(
            Path(arguments.config).read_text(encoding="utf-8")
        )
        chemins = chemins_depuis_params(params)
    bilan = verifier_coherence(chemins, tolerance=arguments.tolerance)
    for avertissement in bilan["avertissements"]:
        print(f"Avertissement : {avertissement}")
    for incoherence in bilan["incoherences"]:
        print(incoherence)
    if bilan["incoherences"]:
        print(
            f"Échec : {len(bilan['incoherences'])} incohérence(s) détectée(s) "
            f"sur {len(bilan['controles'])} contrôle(s) effectué(s)."
        )
        return 1
    print(
        f"Cohérence OK : {len(bilan['controles'])} contrôle(s) effectué(s), "
        "aucune incohérence."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
