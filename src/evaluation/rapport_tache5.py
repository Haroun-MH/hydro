# ruff: noqa: E501
"""Génération du rapport PDF de la Tâche 5."""

import json
import sys
from pathlib import Path

import yaml
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _charger_json(chemin):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def construire_rapport(params):
    sorties = params["sorties"]
    evaluation = _charger_json(sorties["evaluation_rigoureuse_json"])
    optimisation = _charger_json(sorties["optimisation_json"])
    ablations = _charger_json(sorties["ablations_json"])
    xai = _charger_json(sorties["xai_json"])
    selection = _charger_json(sorties["selection_json"])

    sortie = Path(sorties["rapport_tache5_pdf"])
    sortie.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(sortie), pagesize=A4, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    histoire = [Paragraph("Tâche 5 — Évaluation approfondie, optimisation et explicabilité", styles["Title"])]

    sections = [
        ("1. Résumé exécutif", [
            f"Modèle final recommandé : {selection['modele_final']}.",
            f"RMSE test : {selection['performance_rmse_test'][selection['modele_final']]:.4f} m.",
            "Les analyses couvrent le protocole statistique, l'optimisation, les ablations, la robustesse, l'explicabilité et la sélection.",
        ]),
        ("2. Contexte et données", [
            "Prévision du niveau d'eau à Ablon à J+1.",
            "Découpage chronologique train/validation/test : 2007-2019 / 2020-2022 / 2023-2024.",
            "La modalité image est disponible sur 15 jours du train et absente du test.",
        ]),
        ("3. Partie A — Évaluation rigoureuse", [
            "Trois graines, moyenne ± écart-type, bootstrap 95 %, Wilcoxon apparié.",
            "Résultats par niveau d'eau et par année.",
            "La cible continue rend McNemar, ROC, matrice de confusion et ECE non applicables.",
        ]),
        ("4. Partie B — Optimisation", [
            "Optuna TPE, MedianPruner, budget fixe de 8 essais par configuration.",
            "Recherche sur train/validation uniquement.",
            "Confirmation sur 3 graines et historisation dans MLflow.",
        ]),
        ("5. Partie C — Ablations", [
            "Comparaison sans modalités, fusion concaténée, fusion tardive, dropout, pertes auxiliaires et gel/affinage.",
            "Les limitations de disponibilité de la modalité B sont explicitées dans le tableau.",
        ]),
        ("6. Partie D — Robustesse", [
            "Perturbations gaussiennes de A, masquage des modalités, comparaison 2023/2024.",
            "Incohérence des modalités non mesurable sur le test faute d'image disponible.",
        ]),
        ("7. Partie E — Explicabilité", [
            "Shapley exact au niveau des modalités sur les jours image du train.",
            "Permutation importance sur A, test de fidélité et sanity check.",
            "Galerie des exemples bien classés et mal classés.",
        ]),
        ("8. Partie F — Sélection", [
            "Critères : performance 50 %, taille 20 %, latence p95 30 %.",
            f"Modèle final : {selection['modele_final']}.",
        ]),
        ("9. Limites", [
            "Une seule station, peu d'images, aucune image au test.",
            "Dérive possible hors période 2023-2024.",
            "Le modèle doit être surveillé en production.",
        ]),
        ("10. Reproductibilité", [
            "Pipeline DVC, scripts indépendants, sorties JSON/Markdown, tests pytest et expériences MLflow.",
            "Version finale enregistrée dans le registre MLflow.",
        ]),
        ("11. Risques et gouvernance", [
            "Ne pas utiliser sans supervision opérationnelle.",
            "Surveillance des données, alertes de dérive et bascule vers le modèle unimodal A.",
        ]),
        ("12. Conclusion", [
            "Synthèse des résultats disponibles et liste des validations nécessaires avant déploiement.",
        ]),
    ]

    for titre, paragraphes in sections:
        histoire.append(PageBreak())
        histoire.append(Paragraph(titre, styles["Heading1"]))
        histoire.append(Spacer(1, 12))
        for texte in paragraphes:
            histoire.append(Paragraph(texte, styles["BodyText"]))
            histoire.append(Spacer(1, 8))

        if titre.startswith("3."):
            lignes = [["Modèle", "RMSE test", "IC 95 %"]]
            for nom, bloc in evaluation["modeles"].items():
                metriques = bloc["prediction_agregee"]["metriques"]
                boot = bloc["prediction_agregee"]["bootstrap"]["rmse"]
                lignes.append([nom, f"{metriques['rmse']:.4f}", f"[{boot['ic_bas']:.4f} ; {boot['ic_haut']:.4f}]"])
            tableau = Table(lignes)
            tableau.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d4ed8")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey)]))
            histoire.append(tableau)
        elif titre.startswith("4."):
            histoire.append(Paragraph(
                f"Configurations optimisées : {', '.join(optimisation['meta']['budget']['configurations'])}.",
                styles["BodyText"],
            ))
        elif titre.startswith("5."):
            lignes = [["Configuration", "RMSE", "Statut"]]
            for ligne in ablations["configurations"]:
                rmse = "—" if ligne["rmse_moyenne"] is None else f"{ligne['rmse_moyenne']:.4f}"
                lignes.append([ligne["configuration"], rmse, ligne["statut"]])
            histoire.append(Table(lignes, colWidths=[240, 70, 180]))
        elif titre.startswith("7."):
            shapley = xai["shapley_modalites"]
            histoire.append(Paragraph(f"Contribution Shapley moyenne absolue : A={shapley['A_moyen_absolu']:.4f}, B={shapley['B_moyen_absolu']:.4f}.", styles["BodyText"]))

    document.build(histoire)
    return sortie


def run(chemin_config):
    params = yaml.safe_load(Path(chemin_config).read_text(encoding="utf-8"))
    return construire_rapport(params)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.evaluation.rapport_tache5 <chemin_config>")
    print("Ecrit :", run(sys.argv[1]))
