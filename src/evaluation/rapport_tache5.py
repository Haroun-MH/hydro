# ruff: noqa: E501
"""Rapport PDF détaillé de la Tâche 5."""

import json
import sys
from pathlib import Path

import yaml
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _charger_json(chemin):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def _police():
    candidates = [
        (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for regular, bold in candidates:
        if Path(regular).exists() and Path(bold).exists():
            try:
                pdfmetrics.registerFont(TTFont("Rapport", regular))
                pdfmetrics.registerFont(TTFont("Rapport-Bold", bold))
                return "Rapport", "Rapport-Bold"
            except Exception:
                pass
    return "Helvetica", "Helvetica-Bold"


def _paragraphe(texte, style):
    return Paragraph(str(texte).replace("\n", "<br/>"), style)


def _tableau(lignes, largeurs=None):
    tableau = Table(lignes, colWidths=largeurs, repeatRows=1, hAlign="LEFT")
    tableau.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D4ED8")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Rapport-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Rapport"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("LEADING", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#94A3B8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EFF6FF")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tableau


def _image(chemin, largeur=16 * cm):
    chemin = Path(chemin)
    if not chemin.exists():
        return None
    try:
        return Image(str(chemin), width=largeur, height=8.5 * cm)
    except Exception:
        return None


def construire_rapport(params):
    sorties = params["sorties"]
    evaluation = _charger_json(sorties["evaluation_rigoureuse_json"])
    optimisation = _charger_json(sorties["optimisation_json"])
    ablations = _charger_json(sorties["ablations_json"])
    robustesse = _charger_json(sorties["robustesse_json"])
    xai = _charger_json(sorties["xai_json"])
    selection = _charger_json(sorties["selection_json"])

    sortie = Path(sorties["rapport_tache5_pdf"])
    sortie.parent.mkdir(parents=True, exist_ok=True)

    regular, bold = _police()
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="CorpsFR", parent=styles["BodyText"], fontName=regular,
        fontSize=9.5, leading=13, textColor=colors.HexColor("#1E293B"),
    ))
    styles.add(ParagraphStyle(
        name="TitreFR", parent=styles["Title"], fontName=bold,
        fontSize=24, leading=30, alignment=TA_CENTER,
        textColor=colors.HexColor("#1E3A8A"),
    ))
    styles.add(ParagraphStyle(
        name="TitreSection", parent=styles["Heading1"], fontName=bold,
        fontSize=16, leading=20, textColor=colors.HexColor("#1D4ED8"),
        spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        name="SousTitre", parent=styles["Heading2"], fontName=bold,
        fontSize=11.5, leading=15, textColor=colors.HexColor("#334155"),
        spaceBefore=8, spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="Legende", parent=styles["BodyText"], fontName=regular,
        fontSize=8, leading=10, textColor=colors.HexColor("#475569"),
    ))

    doc = SimpleDocTemplate(
        str(sortie), pagesize=A4,
        rightMargin=1.5 * cm, leftMargin=1.5 * cm,
        topMargin=1.4 * cm, bottomMargin=1.4 * cm,
        title="Projet multimodal - Tache 5",
        author="Hammami Haroun Malek et Toumi Meriem",
    )
    story = []

    # Couverture.
    story.extend([
        Spacer(1, 2.5 * cm),
        _paragraphe("UNIVERSITE SESAME", styles["SousTitre"]),
        Spacer(1, 0.7 * cm),
        _paragraphe("MODULE DEEP LEARNING", styles["CorpsFR"]),
        Spacer(1, 1.2 * cm),
        _paragraphe("TACHE 5", styles["TitreFR"]),
        Spacer(1, 0.4 * cm),
        _paragraphe(
            "Evaluation approfondie, optimisation et explicabilité",
            ParagraphStyle(
                name="SousTitreCouverture", parent=styles["TitreFR"],
                fontName=bold, fontSize=16, leading=22,
            ),
        ),
        Spacer(1, 1.2 * cm),
        _paragraphe(
            "Projet multimodal - Prevision du niveau d'eau à Ablon",
            styles["CorpsFR"],
        ),
        Spacer(1, 0.5 * cm),
        _paragraphe("Rapport technique et scientifique - Annee universitaire 2026-2027", styles["CorpsFR"]),
        Spacer(1, 4 * cm),
        _paragraphe("Auteurs : Hammami Haroun Malek et Toumi Meriem", styles["CorpsFR"]),
        _paragraphe("Livrable : rapport PDF, code reproductible, resultats MLflow", styles["CorpsFR"]),
        PageBreak(),
    ])

    # Sommaire.
    story.append(_paragraphe("Sommaire", styles["TitreSection"]))
    sommaire = [
        "1. Resume exécutif",
        "2. Objet, données et protocole",
        "3. Partie A - Evaluation rigoureuse",
        "4. Partie B - Optimisation des hyperparamètres",
        "5. Partie C - Etudes d'ablation",
        "6. Partie D - Robustesse",
        "7. Partie E - Explicabilité",
        "8. Partie F - Selection du modele final",
        "9. Performances de deploiement",
        "10. Model card",
        "11. Erreurs, limites et risques",
        "12. Reproducibilite, livrables et conclusion",
    ]
    for ligne in sommaire:
        story.append(_paragraphe(ligne, styles["CorpsFR"]))
        story.append(Spacer(1, 5))
    story.append(PageBreak())

    # Resume exécutif.
    final = selection["modele_final"]
    rmse_final = selection["performance_rmse_test"][final]
    story.append(_paragraphe("1. Resume executif", styles["TitreSection"]))
    story.append(_paragraphe(
        f"Le modele final retenu est <b>{final}</b>. "
        f"Sur le test officiel 2023-2024, il atteint un RMSE agrégé de "
        f"<b>{rmse_final:.4f} m</b> et obtient le meilleur score de selection "
        f"ponderee parmi les trois candidats.",
        styles["CorpsFR"],
    ))
    story.append(Spacer(1, 8))
    resume_lignes = [["Critere", "Unimodal A", "Fusion simple", "Fusion retenue"]]
    resume_lignes.append([
        "RMSE test (m)",
        f"{selection['performance_rmse_test']['unimodal_a']:.4f}",
        f"{selection['performance_rmse_test']['fusion_simple']:.4f}",
        f"{selection['performance_rmse_test']['fusion_retenue']:.4f}",
    ])
    resume_lignes.append([
        "Paramètres",
        str(selection["taille_nombre_parametres"]["unimodal_a"]),
        str(selection["taille_nombre_parametres"]["fusion_simple"]),
        str(selection["taille_nombre_parametres"]["fusion_retenue"]),
    ])
    resume_lignes.append([
        "p95 CPU (ms)",
        f"{selection['benchmarks_cpu']['unimodal_a']['p95_ms']:.4f}",
        f"{selection['benchmarks_cpu']['fusion_simple']['p95_ms']:.4f}",
        f"{selection['benchmarks_cpu']['fusion_retenue']['p95_ms']:.4f}",
    ])
    resume_lignes.append([
        "Score",
        f"{selection['scores_normalises']['unimodal_a']:.3f}",
        f"{selection['scores_normalises']['fusion_simple']:.3f}",
        f"{selection['scores_normalises']['fusion_retenue']:.3f}",
    ])
    story.append(_tableau(resume_lignes, [4 * cm, 3.5 * cm, 3.5 * cm, 3.5 * cm]))
    story.append(Spacer(1, 8))
    story.append(_paragraphe(
        "<b>Conclusion scientifique.</b> Aucune image n'étant disponible en validation "
        "ni en test, la fusion retenue y est exactement égale au modèle unimodal A "
        "(repli a=0) : le test officiel ne peut donc pas démontrer un gain multimodal. "
        "L'apport éventuel de B ne peut être jugé que sur les jours image du train, "
        "où le signal scalaire reste faible (voir parties C et E).",
        styles["CorpsFR"],
    ))
    story.append(PageBreak())

    # Objet et données.
    story.append(_paragraphe("2. Objet, données et protocole", styles["TitreSection"]))
    story.append(_paragraphe(
        "La cible est le niveau d'eau de la Seine à Ablon au lendemain de l'observation "
        "(J+1). Trois modalités sont exploitées ou comparées : les variables tabulaires "
        "A (niveau actuel, débit amont et pluie précédente), l'indicateur Sentinel "
        "scalaire B et le masque de présence de l'image.",
        styles["CorpsFR"],
    ))
    story.append(_paragraphe("Decoupage temporel", styles["SousTitre"]))
    decoupage = [
        ["Partie", "Periode", "Effet"],
        ["Train", "2007-01-01 - 2019-12-31", "jours image uniquement dans cette partie (voir artefact)"],
        ["Validation", "2020-01-01 - 2022-12-31", "aucune image"],
        ["Test officiel", "2023-01-01 - 2024-12-30", "aucune image"],
    ]
    story.append(_tableau(decoupage, [3 * cm, 6 * cm, 6 * cm]))
    story.append(_paragraphe("Repartition du test", styles["SousTitre"]))
    story.append(_paragraphe(
        "Le test est composé de 365 jours en 2023 et 322 jours en 2024. Les seuils des "
        "régimes bas, moyen et haut sont calculés sur les quantiles de la cible dans le "
        "train. Cette séparation évite une décision fondée sur le test.",
        styles["CorpsFR"],
    ))
    story.append(PageBreak())

    # Partie A.
    story.append(_paragraphe("3. Partie A - Evaluation rigoureuse", styles["TitreSection"]))
    story.append(_paragraphe(
        "Chaque configuration est évaluée sur trois graines (42, 43, 44). Les métriques "
        "par graine sont résumées par moyenne et écart-type. Pour les intervalles de "
        "confiance et les tests, les prédictions sont moyennées jour par jour entre "
        "graines, puis le test bootstrap porte sur les 687 jours.",
        styles["CorpsFR"],
    ))
    metriques_lignes = [["Modele", "RMSE graine", "MAE graine", "RMSE agrege", "IC 95% RMSE", "R2"]]
    for nom, bloc in evaluation["modeles"].items():
        score = bloc["resume_graines"]
        agrege = bloc["prediction_agregee"]
        ic = agrege["bootstrap"]["rmse"]
        metriques_lignes.append([
            nom,
            f"{score['rmse']['moyenne']:.4f} ± {score['rmse']['ecart_type']:.4f}",
            f"{score['mae']['moyenne']:.4f} ± {score['mae']['ecart_type']:.4f}",
            f"{agrege['metriques']['rmse']:.4f}",
            f"[{ic['ic_bas']:.4f}; {ic['ic_haut']:.4f}]",
            f"{agrege['metriques']['r2']:.4f}",
        ])
    story.append(_tableau(metriques_lignes, [3.2 * cm, 3.2 * cm, 3.2 * cm, 2.6 * cm, 3.4 * cm, 1.8 * cm]))
    story.append(_paragraphe("Tests statistiques apparies", styles["SousTitre"]))
    wilcoxon_lignes = [["Comparaison", "Statistique", "p-value", "Diff. MAE", "Conclusion"]]
    for ligne in evaluation["comparaisons_wilcoxon"]:
        wilcoxon_lignes.append([
            ligne["nom"],
            f"{ligne['statistique_wilcoxon']:.1f}",
            f"{ligne['p_value']:.4f}",
            f"{ligne['gain_mae_m']:+.4f}",
            "significatif" if ligne["significatif"] else "non significatif",
        ])
    story.append(_tableau(wilcoxon_lignes, [5 * cm, 2.5 * cm, 2.3 * cm, 2.7 * cm, 3.2 * cm]))
    story.append(_paragraphe(
        "Lecture : les p-values ci-dessus sont lues telles quelles (correction de Holm "
        "appliquée dans l'artefact d'évaluation) ; retenue et unimodal A étant identiques "
        "sur le test sans image, leur comparaison est triviale. La cible continue rend "
        "McNemar, ROC, matrice de confusion et ECE non adaptés.",
        styles["CorpsFR"],
    ))
    story.append(_paragraphe("Analyse par régime", styles["SousTitre"]))
    regime_lignes = [["Modele", "Bas", "Moyen", "Haut"]]
    for nom in ("unimodal_a", "fusion_simple", "fusion_retenue"):
        blocs = evaluation["modeles"][nom]["par_regime"]
        regime_lignes.append([
            nom,
            f"{blocs['bas']['rmse']:.4f}",
            f"{blocs['moyen']['rmse']:.4f}",
            f"{blocs['haut']['rmse']:.4f}",
        ])
    story.append(_tableau(regime_lignes, [5 * cm, 3.5 * cm, 3.5 * cm, 3.5 * cm]))
    image = _image("reports/plots_t5/rmse_ic95_bootstrap.png")
    if image:
        story.append(Spacer(1, 8))
        story.append(image)
        story.append(_paragraphe("Figure 1 - RMSE test avec intervalles bootstrap a 95 %.", styles["Legende"]))
    story.append(PageBreak())

    # Partie B.
    story.append(_paragraphe("4. Partie B - Optimisation des hyperparamètres", styles["TitreSection"]))
    story.append(_paragraphe(
        "L'optimisation utilise Optuna 5.1.0 avec échantillonneur TPE, deux essais "
        "d'initialisation et MedianPruner avec deux essais de démarrage et cinq époques "
        "de chauffe. Le budget est fixe : huit essais par configuration, vingt-cinq "
        "époques maximum et patience huit.",
        styles["CorpsFR"],
    ))
    budget = optimisation["meta"]["budget"]
    story.append(_tableau([
        ["Elément", "Valeur"],
        ["Configurations", "Unimodal A, fusion simple, fusion retenue"],
        ["Essais", f"{budget['n_trials_par_configuration']} par configuration, {budget['total_essais']} au total"],
        ["Graine de recherche", str(budget["graine_recherche"])],
        ["Confirmation", ", ".join(str(g) for g in budget["graines_confirmation"])],
        ["Train / validation", "voir decoupage temporel"],
        ["Images", "uniquement dans le train, 0 en validation et test"],
    ], [5 * cm, 10 * cm]))
    story.append(_paragraphe("Espace de recherche", styles["SousTitre"]))
    story.append(_tableau([
        ["Paramètre", "Domaine"],
        ["Learning rate tête/fusion", "10^-4 a 5.10^-3 (log)"],
        ["Learning rate encodeur", "10^-5 a 2.10^-3 (log)"],
        ["Taille de lot", "32, 64, 128"],
        ["Weight decay", "10^-6 a 10^-2 (log)"],
        ["Dropout A", "0.0 a 0.4"],
        ["Cache A", "16, 32, 64"],
        ["Gel des encodeurs", "0, 3, 5, 10 époques"],
        ["Modality dropout", "0.0 a 0.4"],
        ["Perte auxiliaire", "0.0, 0.1, 0.3, 1.0"],
    ], [6 * cm, 9 * cm]))
    story.append(_paragraphe("Résultats principaux", styles["SousTitre"]))
    resultats_opt = [
        ["Configuration", "Essais complets", "RMSE validation", "RMSE confirme"]
    ]
    for nom, bloc in optimisation["configurations"].items():
        resultats_opt.append([
            nom,
            str(bloc["nb_essais_completes"]),
            f"{bloc['meilleur_essai']['rmse_validation']:.4f}",
            f"{bloc['confirmation_validation']['resume']['rmse_validation']['moyenne']:.4f}",
        ])
    story.append(_tableau(resultats_opt, [4 * cm, 3 * cm, 4 * cm, 4 * cm]))
    story.append(_paragraphe(
        "Seuls trois essais sur huit sont allés au bout pour chaque configuration ; "
        "les essais restants ont été élagués. Les importances Optuna sont donc des "
        "indicateurs avec peu d'observations completes, pas une causalité définitive.",
        styles["CorpsFR"],
    ))
    image = _image("reports/optimisation_plots/fusion_simple_historique_optimisation.png")
    if image:
        story.append(image)
        story.append(_paragraphe("Figure 2 - Historique d'optimisation de la fusion simple.", styles["Legende"]))
    story.append(PageBreak())

    # Partie C.
    story.append(_paragraphe("5. Partie C - Etudes d'ablation", styles["TitreSection"]))
    story.append(_paragraphe(
        "Une ablation idéale ne modifie qu'un seul composant à la fois, toutes choses "
        "égales par ailleurs. Le tableau ci-dessous combine les résultats existants "
        "et distingue les configurations réellement mesurées des variantes encore à "
        "réentraîner.",
        styles["CorpsFR"],
    ))
    ablation_lignes = [
        ["Configuration", "RMSE test agrégé (m)", "RMSE par graine (moy. ± é.-t.)", "Écart vs complet (m)", "Statut"]
    ]
    for ligne in ablations["configurations"]:
        rmse_agrege = (
            "—"
            if ligne["rmse_agrege_test"] is None
            else f"{ligne['rmse_agrege_test']:.4f}"
        )
        rmse_graine = (
            f"{ligne['rmse_moyenne']:.4f} ± {ligne['rmse_ecart_type']:.4f}"
        )
        ecart = "—" if ligne["ecart_rmse"] is None else f"{ligne['ecart_rmse']:+.4f}"
        ablation_lignes.append(
            [ligne["configuration"], rmse_agrege, rmse_graine, ecart, ligne["statut"]]
        )
    story.append(
        _tableau(
            ablation_lignes,
            [4.2 * cm, 2.6 * cm, 3.1 * cm, 2.4 * cm, 2.7 * cm],
        )
    )
    par_configuration = {
        ligne["configuration"]: ligne for ligne in ablations["configurations"]
    }
    ecart_sans_b = par_configuration["Sans modalité B (A seule)"]["ecart_rmse"]
    ecart_concat = par_configuration["Fusion retenue -> concaténation"][
        "ecart_rmse"
    ]
    story.append(_paragraphe(
        "<b>Lecture.</b> Tous les écarts sur le test officiel utilisent le même "
        "RMSE agrégé que les Parties A et F (prédiction moyennée sur les graines "
        "jour par jour). La suppression de la modalité B coûte "
        f"{ecart_sans_b:.4f} m de RMSE agrégé et l'écart entre fusion retenue et "
        f"concaténation est de {ecart_concat:+.4f} m. L'évaluation de B seule "
        "utilise un protocole leave-one-out sur les jours image du train, donc "
        "elle n'est pas directement comparable au test. Les lignes modality "
        "dropout, perte auxiliaire et gel/affinage portent leur statut dans le "
        "tableau : mesurées si l'artefact de ré-entraînement isolé existe, "
        "sinon proxy T4 explicitement étiqueté.",
        styles["CorpsFR"],
    ))
    image = _image("reports/ablations_plots/ablations_rmse_test.png")
    if image:
        story.append(Spacer(1, 8))
        story.append(image)
    story.append(PageBreak())

    # Partie D.
    story.append(_paragraphe("6. Partie D - Robustesse", styles["TitreSection"]))
    story.append(_paragraphe(
        "Les perturbations portent sur la modalité tabulaire A, qui reste disponible "
        "dans toutes les splits. Le bruit est gaussien sur les variables normalisées "
        "avec des intensités 0, 10, 25, 50 et 100 %. Les masques sont appliqués aux "
        "taux 0, 25, 50 et 100 %.",
        styles["CorpsFR"],
    ))
    bruit = robustesse.get("bruit_modalite_a_resume", [])
    bruit_lignes = [["Modele", "0%", "10%", "25%", "50%", "100%"]]
    for nom in ("unimodal_a", "fusion_simple", "fusion_retenue"):
        valeurs = {}
        for ligne in bruit:
            if ligne["modele"] == nom:
                valeurs[ligne["intensite"]] = ligne["rmse_moyenne"]
        bruit_lignes.append([
            nom,
            f"{valeurs.get(0.0, 0):.4f}",
            f"{valeurs.get(0.1, 0):.4f}",
            f"{valeurs.get(0.25, 0):.4f}",
            f"{valeurs.get(0.5, 0):.4f}",
            f"{valeurs.get(1.0, 0):.4f}",
        ])
    story.append(_tableau(bruit_lignes, [4 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm]))
    story.append(_paragraphe(
        "Au niveau maximal du bruit, les RMSE moyens sont proches de 0.18-0.20 m. "
        "Ils augmentent nettement par rapport au niveau sans perturbation, confirmant "
        "une sensibilité réelle aux perturbations de A.",
        styles["CorpsFR"],
    ))
    for chemin, legende in (
        ("reports/robustesse_plots/bruit_modalite_a.png", "Figure 3 - RMSE selon le bruit applique a A."),
        ("reports/robustesse_plots/modalite_a_absente.png", "Figure 4 - RMSE selon le taux de masquage de A."),
    ):
        image = _image(chemin)
        if image:
            story.append(image)
            story.append(_paragraphe(legende, styles["Legende"]))
    story.append(_paragraphe(
        "<b>Limite majeure.</b> Aucune incohérence volontaire A/B ou corruption de "
        "scènes réelles n'a pu être mesurée sur le test officiel puisque l'intégralité "
        "des jours du test est sans image.",
        styles["CorpsFR"],
    ))
    story.append(PageBreak())

    # Partie E.
    story.append(_paragraphe("7. Partie E - Explicabilité", styles["TitreSection"]))
    shapley = xai["shapley_modalites"]
    story.append(_paragraphe(
        "Les valeurs de Shapley exactes sont calculées sur les quatre combinaisons "
        "des modalités A/B sur les jours image du train. La contribution absolue "
        "moyenne est "
        f"<b>{shapley['A_moyen_absolu']:.4f}</b> pour A et "
        f"<b>{shapley['B_moyen_absolu']:.4f}</b> pour B.",
        styles["CorpsFR"],
    ))
    story.append(_paragraphe("Importance intra-modalité", styles["SousTitre"]))
    importance = xai["importance_modalite_A"]["augmentation_rmse"]
    importance_lignes = [["Variable A", "Augmentation RMSE"]]
    for nom, valeur in importance.items():
        importance_lignes.append([nom, f"+{valeur:.4f}"])
    story.append(_tableau(importance_lignes, [8 * cm, 7 * cm]))
    story.append(_paragraphe(
        "Le niveau d'Ablon aujourd'hui domine nettement les deux autres variables "
        "tabulaires. La pluie précédente contribue moins fortement, ce qui est cohérent "
        "avec une prévision J+1 dominée par l'inertie hydrologique.",
        styles["CorpsFR"],
    ))
    fidelite = xai["fidelite_occlusion"]
    sanity = xai["sanity_check_randomisation"]
    story.append(_tableau([
        ["Test", "Résultat"],
        ["Fidelite - attribut important", f"{fidelite['attribut_important']} : RMSE {fidelite['rmse_sans_attribut_important']:.4f}"],
        ["Fidelite - attribut aleatoire", f"{fidelite['attribut_aleatoire']} : RMSE {fidelite['rmse_sans_attribut_aleatoire']:.4f}"],
        ["Sanity check Spearman", f"{sanity['spearman_rangs']:.3f}"],
    ], [7 * cm, 8 * cm]))
    story.append(_paragraphe(
        "Le modèle détruit/aleatoire ne doit pas conserver le même classement d'importance. "
        "La corrélation Spearman observée est fortement negative (-1.000), ce qui soutient "
        "une différence nette avec la randomisation.",
        styles["CorpsFR"],
    ))
    image = _image("reports/xai_plots/importance_modalite_a.png")
    if image:
        story.append(image)
    story.append(_paragraphe("Galerie d'exemples", styles["SousTitre"]))
    galerie = xai["galerie"]
    ex_lignes = [["Cas", "Date", "Observe", "Prediction", "Erreur absolue"]]
    for ligne in galerie["bien_classes"]:
        ex_lignes.append(["Bien classe", ligne["date"], f"{ligne['y_vrai']:.4f}", f"{ligne['prediction']:.4f}", f"{ligne['erreur_absolue']:.4f}"])
    for ligne in galerie["mal_classes"][:5]:
        ex_lignes.append(["Mal classe", ligne["date"], f"{ligne['y_vrai']:.4f}", f"{ligne['prediction']:.4f}", f"{ligne['erreur_absolue']:.4f}"])
    story.append(_tableau(ex_lignes, [2.2 * cm, 2.5 * cm, 2.7 * cm, 2.7 * cm, 3 * cm]))
    story.append(PageBreak())

    # Partie F.
    story.append(_paragraphe("8. Partie F - Selection du modele final", styles["TitreSection"]))
    story.append(_paragraphe(
        "La sélection ne repose pas uniquement sur la performance et n'utilise "
        "pas le test pour décider : RMSE validation 40 %, robustesse 25 %, "
        "complexité (paramètres) 15 %, latence CPU p95 20 %. Le RMSE test est "
        "rapporté à titre informatif. Chaque dimension est normalisée entre "
        "les candidats.",
        styles["CorpsFR"],
    ))
    selection_lignes = [["Critère", "Poids", "Interpretation"]]
    selection_lignes.extend([
        ["Performance RMSE validation", "40%", "Minimiser l'erreur de validation"],
        ["Robustesse", "25%", "Limiter la dégradation sous bruit sur A"],
        ["Nombre de paramètres", "15%", "Favoriser les modèles plus compacts"],
        ["Latence p95 CPU", "20%", "Favoriser l'inference rapide"],
    ])
    story.append(_tableau(selection_lignes, [5 * cm, 3 * cm, 7 * cm]))
    scores_lignes = [["Modele", "RMSE", "Paramètres", "p50", "p95", "Score"]]
    for nom in ("unimodal_a", "fusion_simple", "fusion_retenue"):
        benchmark = selection["benchmarks_cpu"][nom]
        scores_lignes.append([
            nom,
            f"{selection['performance_rmse_test'][nom]:.4f}",
            str(selection["taille_nombre_parametres"][nom]),
            f"{benchmark['p50_ms']:.4f}",
            f"{benchmark['p95_ms']:.4f}",
            f"{selection['scores_normalises'][nom]:.3f}",
        ])
    story.append(_tableau(scores_lignes, [3.5 * cm, 2.5 * cm, 2.5 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm]))
    story.append(_paragraphe(
        f"<b>Décision.</b> Le modèle <b>{final}</b> maximise le score normalisé "
        f"({selection['scores_normalises'][final]:.3f}). Le checkpoint final est "
        "`models/modele_final_t5.pt`; sa version MLflow est "
        f"{selection['mlflow']['model_version']} du modèle enregistré "
        f"`{selection['mlflow']['registered_model_name']}`.",
        styles["CorpsFR"],
    ))
    story.append(PageBreak())

    # Déploiement.
    story.append(_paragraphe("9. Performances de deploiement", styles["TitreSection"]))
    story.append(_paragraphe(
        "Les latences sont mesurées localement sur CPU avec un lot d'un exemple. "
        "Après 20 passages de chauffe, 100 passages sont chronométrés. Elles reflètent "
        "l'infrastructure du projet, pas une garantie de production.",
        styles["CorpsFR"],
    ))
    deploiement = [
        ["Modele", "Octets checkpoint", "Paramètres", "p50 CPU", "p95 CPU"]
    ]
    for nom in ("unimodal_a", "fusion_simple", "fusion_retenue"):
        bloc = selection["benchmarks_cpu"][nom]
        deploiement.append([
            nom,
            str(bloc["taille_octets"]),
            str(bloc["nombre_parametres"]),
            f"{bloc['p50_ms']:.4f} ms",
            f"{bloc['p95_ms']:.4f} ms",
        ])
    story.append(_tableau(deploiement, [4 * cm, 3.5 * cm, 3 * cm, 3 * cm, 3 * cm]))
    story.append(_paragraphe(
        "Aucune quantification, distillation ou élagage n'a encore été mesuré. "
        "Ces optimisations sont recommandées uniquement si les contraintes de "
        "déploiement l'exigent.",
        styles["CorpsFR"],
    ))
    story.append(PageBreak())

    # Model card.
    story.append(_paragraphe("10. Model card", styles["TitreSection"]))
    model_card_lines = [
        ["Champ", "Description"],
        ["Usage prévu", "Prévision J+1 du niveau d'eau à Ablon pour l'aide opérationnelle."],
        ["Modèle", final],
        ["Entrées", "Niveau actuel, débit amont, pluie précédente; indicateur satellite optionnel."],
        ["Données", "2007-2024, plage chronologique découpee sans fuite."],
        ["Test", "2023-2024, 687 jours."],
        ["Performance", f"RMSE {rmse_final:.4f} m; MAE agrégé voir rapport A."],
        ["Robustesse", "Testée sur bruit A, masquage A/B et années 2023/2024."],
        ["Limites", "Une station, peu d'images, aucune image test, risque de dérive."],
        ["Explicabilité", "Shapley modalité, permutation A, fidélité, sanity check."],
        ["Risques", "Décision incorrecte en crue, données manquantes, dérive saisonnière."],
        ["Recommandation", "Surveillance, alertes de dérive et bascule vers le modèle unimodal A."],
    ]
    story.append(_tableau(model_card_lines, [4 * cm, 11 * cm]))
    story.append(PageBreak())

    # Erreurs.
    story.append(_paragraphe("11. Erreurs, limites et risques", styles["TitreSection"]))
    analyse = evaluation["analyse_erreurs"]
    story.append(_paragraphe(
        f"L'analyse des erreurs porte sur les prédictions moyennes sur les graines du "
        f"modèle {analyse['modele']}. Elle met en évidence une erreur absolue médiane "
        f"de {analyse['quantiles_erreur_absolue_m']['p50']:.4f} m et un p95 à "
        f"{analyse['quantiles_erreur_absolue_m']['p95']:.4f} m.",
        styles["CorpsFR"],
    ))
    pire_lignes = [["Rang", "Date", "Observe", "Prediction", "Erreur"]]
    for ligne in analyse["pires_erreurs"][:10]:
        pire_lignes.append([
            str(ligne["rang"]),
            ligne["date"],
            f"{ligne['y_vrai_m']:.4f}",
            f"{ligne['prediction_m']:.4f}",
            f"{ligne['erreur_m']:+.4f}",
        ])
    story.append(_paragraphe("Dix plus grandes erreurs", styles["SousTitre"]))
    story.append(_tableau(pire_lignes, [1.5 * cm, 3.5 * cm, 3 * cm, 3 * cm, 3 * cm]))
    story.append(_paragraphe(
        "Les plus grandes erreurs sont concentrées en périodes de changement rapide "
        "et ne peuvent pas être reliées directement à la qualité de l'image, car aucune "
        "image n'est présente dans le test. Les conclusions opérationnelles doivent "
        "exclure toute généralisation automatique à d'autres stations ou bassins.",
        styles["CorpsFR"],
    ))
    story.append(_paragraphe("Risques principaux", styles["SousTitre"]))
    risques = [
        "Dérive hydrologique ou météorologique hors période d'entraînement.",
        "Indisponibilité de la modalité B ou qualité variable des scènes.",
        "Surconfiance liée à des intervalles trop étroits.",
        "Usage individuel sur une station différente.",
        "Absence de boucle de surveillance et d'alerte en production.",
    ]
    for risque in risques:
        story.append(_paragraphe(f"• {risque}", styles["CorpsFR"]))
    story.append(PageBreak())

    # Reproductibilité et conclusion.
    story.append(_paragraphe("12. Reproductibilite, livrables et conclusion", styles["TitreSection"]))
    story.append(_paragraphe("Livrables présents", styles["SousTitre"]))
    livrables = [
        "Dépot Git avec scripts d'évaluation, optimisation, ablation, robustesse, XAI et sélection.",
        "Etapes DVC pour les sorties T5.",
        "Rapports JSON/Markdown et graphiques reproductibles.",
        "Checkpoint du modèle final.",
        "Model card, rapport PDF et script de démonstration.",
        "Expériences MLflow locales; tag Git task5.",
    ]
    for livrable in livrables:
        story.append(_paragraphe(f"• {livrable}", styles["CorpsFR"]))
    story.append(_paragraphe("Conclusion finale", styles["SousTitre"]))
    story.append(_paragraphe(
        "La Tâche 5 fournit une base scientifique solide pour sélectionner un modèle "
        "de fusion selon performance, complexité et robustesse. Le modèle fusion retenue "
        "est retenu pour son meilleur score global, mais sa supériorité sur la fusion "
        "simple n'est pas statistiquement significative sur le test. Avant déploiement "
        "dans la Tâche 6, il faut renforcer les expériences B réelles, les ablations "
        "indépendantes, les tests de robustesse multimodale et les mesures GPU.",
        styles["CorpsFR"],
    ))

    doc.build(story)
    return sortie


def run(chemin_config):
    params = yaml.safe_load(Path(chemin_config).read_text(encoding="utf-8"))
    return construire_rapport(params)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.evaluation.rapport_tache5 <chemin_config>")
    print("Ecrit :", run(sys.argv[1]))
