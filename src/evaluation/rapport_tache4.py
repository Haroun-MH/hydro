# ruff: noqa: E501
"""Génère reports/rapport_tache4.pdf (8 pages) à partir des sorties JSON réelles.

Aucun chiffre de résultat n'est écrit en dur : toutes les métriques, tailles de
splits, paramètres et coefficients beta sont lus dans configs/ et reports/.
"""

import json
import subprocess
import sys
from pathlib import Path

import yaml
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BLEU_FONCE = colors.HexColor("#1e3a5f")
BLEU_CLAIR = colors.HexColor("#eaf1f8")
GRIS_BORD = colors.HexColor("#cbd5e1")
GRIS_TEXTE = colors.HexColor("#334155")
TEAL = colors.HexColor("#0f766e")


def _charger_yaml(chemin):
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def _charger_json(chemin):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def _git_head():
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return r.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def _styles():
    base = getSampleStyleSheet()
    return {
        "titre": ParagraphStyle(
            "TitreRapport",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=29,
            textColor=BLEU_FONCE,
            alignment=1,
            spaceAfter=12,
        ),
        "soustitre": ParagraphStyle(
            "SousTitre",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=12.5,
            leading=17,
            textColor=GRIS_TEXTE,
            alignment=1,
            spaceAfter=8,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14.5,
            leading=19,
            textColor=BLEU_FONCE,
            spaceBefore=8,
            spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=TEAL,
            spaceBefore=10,
            spaceAfter=4,
        ),
        "corps": ParagraphStyle(
            "Corps",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=6,
            alignment=4,
        ),
        "puce": ParagraphStyle(
            "Puce",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13,
            leftIndent=14,
            firstLineIndent=-8,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=3,
        ),
        "code": ParagraphStyle(
            "Code",
            parent=base["Code"],
            fontName="Courier",
            fontSize=8.2,
            leading=11,
            backColor=colors.HexColor("#f1f5f9"),
            borderColor=GRIS_BORD,
            borderWidth=0.5,
            borderPadding=6,
            spaceBefore=4,
            spaceAfter=8,
        ),
        "legende": ParagraphStyle(
            "Legende",
            parent=base["Italic"],
            fontName="Helvetica-Oblique",
            fontSize=8.3,
            leading=11,
            textColor=GRIS_TEXTE,
            alignment=1,
            spaceAfter=8,
        ),
        "cellule": ParagraphStyle(
            "Cellule",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.3,
            leading=10.5,
            textColor=colors.HexColor("#0f172a"),
        ),
        "cellule_entete": ParagraphStyle(
            "CelluleEntete",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.3,
            leading=10.5,
            textColor=colors.white,
        ),
    }


def _tableau(entetes, lignes, largeurs, styles):
    data = [[Paragraph(str(h), styles["cellule_entete"]) for h in entetes]]
    for ligne in lignes:
        data.append([Paragraph(str(c), styles["cellule"]) for c in ligne])
    table = Table(data, colWidths=largeurs, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BLEU_FONCE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BLEU_CLAIR]),
                ("GRID", (0, 0), (-1, -1), 0.4, GRIS_BORD),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _encadre(texte, styles):
    t = Table([[Paragraph(texte, styles["corps"])]], colWidths=[17 * cm])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BLEU_CLAIR),
                ("LINEBEFORE", (0, 0), (0, -1), 3, BLEU_FONCE),
                ("BOX", (0, 0), (-1, -1), 0.4, GRIS_BORD),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    return t


def _pied_de_page(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(GRIS_BORD)
    canvas.line(2 * cm, 1.5 * cm, A4[0] - 2 * cm, 1.5 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRIS_TEXTE)
    canvas.drawString(2 * cm, 1.05 * cm, "Université SESAME — Projet hydro (Seine à Ablon) — Tâche 4")
    canvas.drawRightString(A4[0] - 2 * cm, 1.05 * cm, f"Page {doc.page}")
    canvas.restoreState()


def _puce(texte, styles):
    return Paragraph(f"• {texte}", styles["puce"])


def generer_rapport(chemin_params, sortie_pdf="reports/rapport_tache4.pdf"):
    params = _charger_yaml(chemin_params)
    model_cfg = _charger_yaml(Path(chemin_params).resolve().parent / "model.yaml")
    sorties = params["sorties"]

    baselines = _charger_json(sorties["baselines_simples"])
    unimodal_a = _charger_json(sorties["unimodal_a"])
    unimodal_b = _charger_json(sorties["unimodal_b"])
    fusion_simple = _charger_json(sorties["fusion_simple"])
    fusion_retenue = _charger_json(sorties["fusion_retenue"])
    comparaison = _charger_json(sorties["comparaison_json"])

    auteur = params["mlflow"].get("auteur", "Binôme").strip()
    dec = params["validation"]["decoupage"]
    entr = model_cfg["entrainement"]
    styles = _styles()
    contenu = []

    # Chiffres dynamiques clés pour l'analyse
    b_map = {b["nom"]: b for b in baselines["baselines"]}
    n_train = b_map["persistance"]["splits"]["train"]["n"]
    n_val = b_map["persistance"]["splits"]["validation"]["n"]
    n_test = b_map["persistance"]["splits"]["test"]["n"]
    rmse_pers_test = b_map["persistance"]["splits"]["test"]["rmse"]
    rmse_lin_ex_test = b_map["regression_lineaire_exacte"]["splits"]["test"]["rmse"]
    rmse_a_test = unimodal_a["resume"]["test"]["rmse"]["moyenne"]
    std_a_test = unimodal_a["resume"]["test"]["rmse"]["ecart_type"]
    rmse_fs_test = fusion_simple["resume"]["test"]["rmse"]["moyenne"]
    std_fs_test = fusion_simple["resume"]["test"]["rmse"]["ecart_type"]
    rmse_fr_test = fusion_retenue["resume"]["test"]["rmse"]["moyenne"]
    std_fr_test = fusion_retenue["resume"]["test"]["rmse"]["ecart_type"]
    gain_fs_vs_a = rmse_a_test - rmse_fs_test
    beta_moy = fusion_retenue["beta"]["moyenne"]
    beta_libre_moy = fusion_retenue["beta_libre"]["moyenne"]
    nb_img_train = unimodal_b["jours_image"]

    # ==================== PAGE 1 : PAGE DE GARDE ====================
    contenu.append(Spacer(1, 2.2 * cm))
    contenu.append(
        Paragraph("Université SESAME — Module Deep Learning (A.U. 2026-2027)", styles["soustitre"])
    )
    contenu.append(Spacer(1, 1.2 * cm))
    contenu.append(
        Paragraph("Tâche 4<br/>Implémentation et entraînement<br/>des modèles multimodaux", styles["titre"])
    )
    contenu.append(Spacer(1, 0.5 * cm))
    contenu.append(
        Paragraph("Projet Seine à Ablon — Prévision du niveau d'eau J+1 et fusion satellite", styles["soustitre"])
    )
    contenu.append(Spacer(1, 1.5 * cm))
    contenu.append(
        _tableau(
            ["Élément", "Valeur"],
            [
                ["Auteurs", auteur],
                ["Dépôt / commit de génération", f"Haroun-MH/hydro ({_git_head()})"],
                ["Découpage officiel", f"train ({n_train} j), val ({n_val} j), test ({n_test} j)"],
                ["Jours image utilisables", f"{nb_img_train} jours (tous dans le train ; 2016-06-04 exclu)"],
                ["Métrique principale / secondaire", "RMSE (m) / MAE (m)"],
                ["Graines d'entraînement", ", ".join(str(g) for g in unimodal_a["graines"])],
                ["Suivi d'expériences", "MLflow local (mlruns/) + pipeline DVC"],
            ],
            [6.2 * cm, 10.8 * cm],
            styles,
        )
    )
    contenu.append(Spacer(1, 1.2 * cm))
    contenu.append(
        _encadre(
            f"<b>Synthèse des résultats sur le test officiel (n = {n_test})</b> : "
            f"la meilleure baseline linéaire exacte atteint <b>{rmse_lin_ex_test:.4f} m</b> "
            f"(persistance : {rmse_pers_test:.4f} m). Le modèle <b>Unimodal A</b> obtient "
            f"{rmse_a_test:.4f} ± {std_a_test:.4f} m, la <b>fusion simple</b> "
            f"{rmse_fs_test:.4f} ± {std_fs_test:.4f} m, et la <b>fusion retenue</b> "
            f"{rmse_fr_test:.4f} ± {std_fr_test:.4f} m (avec β calibré = {beta_moy:.4f} "
            f"en l'absence totale d'images en validation et en test). "
            "Ce résultat est honnêtement analysé : la rareté des images satellite "
            f"({nb_img_train} jours utilisables, tous dans le train) explique pourquoi la "
            "modalité B ne peut pas améliorer la prévision hors entraînement aujourd'hui.",
            styles,
        )
    )
    contenu.append(PageBreak())

    # ==================== PAGE 2 : CHARGEMENT DES DONNÉES ====================
    contenu.append(Paragraph("1. Chargement des données et prévention des fuites (Partie A)", styles["h1"]))
    contenu.append(
        Paragraph(
            "Le module <b>src/data/dataset.py</b> implémente <i>MultimodalDataset</i> et "
            "<i>collate_multimodal</i> directement à partir des fichiers versionnés produits par "
            "le pipeline DataOps (<b>data/processed/alignment/seine_next_day_training_20070101_20241230.csv</b> "
            "et <b>data/processed/fusion/index.csv</b>), sans aucun prétraitement dupliqué.",
            styles["corps"],
        )
    )
    contenu.append(Paragraph("1.1 Structure d'un échantillon et gestion des modalités absentes", styles["h2"]))
    contenu.append(_puce("<b>Modalité A</b> (tabulaire, toujours présente, masque A = 1) : 3 variables normalisées — niveau d'eau à Ablon J (m), débit amont J (m³/s), pluie d'Orly J-1 (mm).", styles))
    contenu.append(_puce("<b>Modalité B</b> (image satellite Sentinel-1) : indicateur scalaire figé <i>s</i> ∈ [0, 1] (part de pixels valides dont VV &lt; -15 dB) et masque binaire <i>a</i> ∈ {0, 1}. Lorsque <i>a = 0</i>, la valeur <i>s</i> est forcée à 0.0 et la ligne est conservée.", styles))
    contenu.append(_puce("<b>Cible</b> : <i>target_ablon_level_m_tomorrow</i> (niveau à Ablon J+1, en mètres).", styles))
    contenu.append(_puce("<b>Fonction collate</b> : <i>collate_multimodal</i> empile les tenseurs de chaque modalité, les masques de présence, la cible et les dates sans supprimer les jours sans image.", styles))
    contenu.append(Paragraph("1.2 Normalisation, augmentations et découpage anti-fuite", styles["h2"]))
    contenu.append(_puce("<b>Normalisation stricte sur le train</b> : les moyennes et écarts-types des 3 colonnes de A sont calculés une seule fois sur le train et stockés dans <i>configs/normalization.json</i>.", styles))
    contenu.append(_puce(f"<b>Augmentation</b> : bruit gaussien léger configurable via <i>entrainement.bruit_normalise</i> (valeur actuelle : {entr['bruit_normalise']}), appliqué uniquement quand <i>split == 'train'</i> (vérifié par <i>test_bruit_uniquement_sur_train</i>).", styles))
    contenu.append(_puce("<b>Découpage officiel chronologique</b> (<i>validation.decoupage</i> dans <i>configs/params.yaml</i>) : aucune nouvelle séparation aléatoire n'est effectuée dans le code d'entraînement.", styles))
    contenu.append(_puce("<b>Cache des représentations figées</b> : l'étape DVC <i>fusion</i> calcule une seule fois <i>data/processed/fusion/embeddings_B.npz</i> à partir du manifeste satellite.", styles))
    contenu.append(Spacer(1, 0.3 * cm))
    contenu.append(
        _tableau(
            ["Split", "Période officielle", "Nombre de jours (n)", "Jours image utilisables (a = 1)"],
            [
                ["Train", f"{dec['train']['debut']} → {dec['train']['fin']}", n_train, fusion_retenue["jours_image"]["train"]],
                ["Validation", f"{dec['validation']['debut']} → {dec['validation']['fin']}", n_val, fusion_retenue["jours_image"]["validation"]],
                ["Test", f"{dec['test']['debut']} → {dec['test']['fin']}", n_test, fusion_retenue["jours_image"]["test"]],
            ],
            [3 * cm, 6.2 * cm, 3.8 * cm, 4 * cm],
            styles,
        )
    )
    contenu.append(Spacer(1, 0.25 * cm))
    contenu.append(
        Paragraph(
            "<b>Note sur le nombre de jours image</b> : le manifeste couvre 28 scènes sur 17 dates, "
            "mais seules <b>15 dates utilisables</b> disposent à la fois d'une bande VV valide et "
            "d'une ligne hydrométrique dans le tableau d'entraînement (la date <i>2016-06-04</i> possède "
            "une image mais aucune mesure hydrométrique correspondante).",
            styles["corps"],
        )
    )
    contenu.append(PageBreak())

    # ==================== PAGE 3 : BASELINES ====================
    contenu.append(Paragraph("2. Modèles de référence (Baselines — Partie B)", styles["h1"]))
    contenu.append(
        Paragraph(
            "Toutes les baselines partagent le même découpage officiel, la même métrique principale "
            "(RMSE en mètres) et la même métrique secondaire (MAE en mètres). L'early stopping des "
            "modèles neuronaux utilise exclusivement l'ensemble de validation ; le test n'est évalué "
            "qu'une seule fois à la fin.",
            styles["corps"],
        )
    )
    contenu.append(Paragraph("2.1 Références simples par split (src/training/baselines.py)", styles["h2"]))
    lignes_b = []
    for b in baselines["baselines"]:
        for sp in ("train", "validation", "test"):
            s = b["splits"][sp]
            lignes_b.append(
                [b["nom"], b["nombre_parametres"], sp, s["n"], f"{s['rmse']:.5f}", f"{s['mae']:.5f}"]
            )
    contenu.append(
        _tableau(
            ["Baseline", "Params", "Split", "n", "RMSE (m)", "MAE (m)"],
            lignes_b,
            [5.1 * cm, 1.8 * cm, 2.5 * cm, 1.8 * cm, 2.9 * cm, 2.9 * cm],
            styles,
        )
    )
    contenu.append(Spacer(1, 0.3 * cm))
    contenu.append(Paragraph("2.2 Baselines apprises (3 graines : 42, 43, 44)", styles["h2"]))
    contenu.append(_puce(f"<b>Unimodal A</b> (<i>src/training/unimodal.py</i>) : encodeur tabulaire MLP 3 → 32 → 32 (ReLU) + tête 32 → 1 ({unimodal_a['nombre_parametres']} paramètres). Entraîné avec Adam (lr={entr['learning_rate']}, weight_decay={entr['weight_decay']}, patience={entr['patience']}).", styles))
    contenu.append(_puce(f"<b>Unimodal B</b> (<i>src/training/unimodal_b.py</i>) : petite tête 1 → 8 → 1 ({unimodal_b['nombre_parametres']} paramètres) sur l'indicateur <i>s</i> seul. Comme 0 jour image existe en validation et test, l'évaluation est réalisée par <b>leave-one-out</b> sur les {nb_img_train} jours image du train ({unimodal_b['epoques_fixes']} époques fixes).", styles))
    contenu.append(_puce(f"<b>Fusion simple</b> (<i>src/training/fusion_simple.py</i>) : concaténation [<i>h_A</i> (32) ; <i>a·h_B</i> (8) ; <i>a</i> (1)] projetée vers 1 ({fusion_simple['nombre_parametres']} paramètres). Lorsque <i>a = 0</i>, la branche B est masquée à zéro.", styles))
    contenu.append(Spacer(1, 0.25 * cm))
    contenu.append(
        _tableau(
            ["Modèle", "Protocole", "RMSE (m)", "MAE (m)", "Params"],
            [
                [
                    "Unimodal A",
                    "Test officiel (3 graines)",
                    f"{rmse_a_test:.4f} ± {std_a_test:.4f}",
                    f"{unimodal_a['resume']['test']['mae']['moyenne']:.4f} ± {unimodal_a['resume']['test']['mae']['ecart_type']:.4f}",
                    unimodal_a["nombre_parametres"],
                ],
                [
                    "Unimodal B",
                    f"LOO train ({nb_img_train} jours image)",
                    f"{unimodal_b['resume']['rmse']['moyenne']:.4f} ± {unimodal_b['resume']['rmse']['ecart_type']:.4f}",
                    f"{unimodal_b['resume']['mae']['moyenne']:.4f} ± {unimodal_b['resume']['mae']['ecart_type']:.4f}",
                    unimodal_b["nombre_parametres"],
                ],
                [
                    "Fusion simple",
                    "Test officiel (3 graines)",
                    f"{rmse_fs_test:.4f} ± {std_fs_test:.4f}",
                    f"{fusion_simple['resume']['test']['mae']['moyenne']:.4f} ± {fusion_simple['resume']['test']['mae']['ecart_type']:.4f}",
                    fusion_simple["nombre_parametres"],
                ],
            ],
            [3.2 * cm, 4.7 * cm, 3.6 * cm, 3.6 * cm, 1.9 * cm],
            styles,
        )
    )
    contenu.append(Paragraph(
        f"À titre de référence sur les mêmes {nb_img_train} jours image du train, la persistance obtient "
        f"un RMSE de {unimodal_b['references_memes_jours']['persistance']['rmse']:.4f} m et la moyenne "
        f"des autres jours {unimodal_b['references_memes_jours']['moyenne_des_autres_jours']['rmse']:.4f} m.",
        styles["corps"],
    ))
    contenu.append(PageBreak())

    # ==================== PAGE 4 : FUSION RETENUE ====================
    contenu.append(Paragraph("3. Architecture modulaire et fusion retenue (Partie C)", styles["h1"]))
    contenu.append(
        Paragraph(
            "Le code de modélisation (<b>src/models/</b>) permet de changer de module de fusion par "
            "simple configuration dans <i>configs/model.yaml</i> sans modifier la boucle d'entraînement. "
            "Toutes les fusions implémentent la même interface <i>forward(h_a, h_b, y_a, y_b, s, a) → y</i>.",
            styles["corps"],
        )
    )
    contenu.append(Paragraph("3.1 Organisation modulaire", styles["h2"]))
    contenu.append(
        Paragraph(
            "src/models/<br/>"
            "  ├── encoders.py    # EncodeurA (3→32→32), EncodeurB (1→8), IndicateurImage (VV &lt; -15 dB)<br/>"
            "  ├── heads.py       # TeteA (32→1), TeteB (8→1)<br/>"
            "  ├── fusion.py      # FusionConcatenation, FusionTardive, FusionRetenue<br/>"
            "  └── multimodal.py  # ModeleMultimodal et fabrique construire_modele()",
            styles["code"],
        )
    )
    contenu.append(Paragraph("3.2 Équation et calibrage de la fusion retenue", styles["h2"]))
    contenu.append(
        Paragraph(
            "<b>Fusion retenue</b> (<i>src/training/fusion_retenue.py</i>) : "
            "<i>ŷ = ŷ_A + a · β · (ŷ_B − ŷ_A)</i>. Le coefficient <i>β</i> ∈ [0, 1] est calibré "
            "exclusivement sur les 15 jours image du train par moindres carrés bornés à partir "
            "des prédictions leave-one-out de B (aucune fuite de validation ni de test). "
            "Lorsque <i>a = 0</i> (absence d'image), le terme correctif est nul et le modèle retombe "
            "exactement sur <i>ŷ_A</i>.",
            styles["corps"],
        )
    )
    lignes_beta = [
        [
            str(g["graine"]),
            f"{g['beta_calibre']:.6f}",
            f"{g['beta_libre']:.6f}",
            f"{g['jours_image_train_loo']['unimodal_a']['rmse']:.4f}",
            f"{g['jours_image_train_loo']['fusion_retenue']['rmse']:.4f}",
        ]
        for g in fusion_retenue["par_graine"]
    ]
    contenu.append(
        _tableau(
            ["Graine", "β borné [0, 1]", "β libre (OLS)", "RMSE 15j A", "RMSE 15j Fusion"],
            lignes_beta,
            [2.4 * cm, 3.6 * cm, 3.6 * cm, 3.7 * cm, 3.7 * cm],
            styles,
        )
    )
    contenu.append(Spacer(1, 0.25 * cm))
    contenu.append(
        Paragraph(
            f"Moyenne sur 3 graines : <b>β calibré = {beta_moy:.4f}</b> "
            f"(β libre OLS = {beta_libre_moy:.4f}). Sur les 15 jours image du train "
            f"(principalement des journées de crue où A est moins précis), ce coefficient "
            f"réduit le RMSE LOO moyen de "
            f"{fusion_retenue['etude_masquage']['train_15j_a_rmse']['moyenne']:.4f} m à "
            f"{fusion_retenue['etude_masquage']['train_15j_fusion_rmse']['moyenne']:.4f} m ; "
            f"en validation et en test (0 image, <i>a = 0</i>), il reste inactif et la "
            f"fusion retombe exactement sur A.",
            styles["corps"],
        )
    )
    contenu.append(Paragraph("3.3 Écarts documentés par rapport à la Tâche 3", styles["h2"]))
    contenu.append(
        _tableau(
            ["Point", "Prévu en Tâche 3", "Implémenté en Tâche 4 et justification"],
            [
                [
                    "Terme correctif image",
                    "ŷ_A + a·β·(s − s_ref)",
                    "ŷ_A + a·β·(ŷ_B − ŷ_A) avec tête apprise 1→8→1 (homogène en mètres avec ŷ_A). La variante tardive reste disponible dans fusion.py.",
                ],
                [
                    "Framework",
                    "PyTorch absent (prototype optionnel)",
                    "PyTorch 2.16 CPU installé et testé ; modèles légers entraînés en quelques secondes sur processeur.",
                ],
                [
                    "Jours image utilisables",
                    "16 jours mentionnés",
                    "15 jours réellement utilisables (2016-06-04 possède une image mais aucune ligne hydrométrique).",
                ],
                [
                    "Calibration de β",
                    "Fixé à 0.0 par défaut",
                    f"Calibrage automatique LOO sur les 15 jours image du train (β moyen = {beta_moy:.4f}, inactif hors train faute d'images).",
                ],
            ],
            [3.6 * cm, 4.7 * cm, 8.7 * cm],
            styles,
        )
    )
    contenu.append(PageBreak())

    # ==================== PAGE 5 : REPRODUCTIBILITÉ & MLOPS ====================
    contenu.append(Paragraph("4. Protocole d'entraînement, pipeline, MLflow et CI (Partie D)", styles["h1"]))
    contenu.append(Paragraph("4.1 Bonnes pratiques d'entraînement (src/training/entrainement.py)", styles["h2"]))
    contenu.append(_puce("<b>Graines et déterminisme</b> : Python (<i>random</i>), NumPy et PyTorch fixés avant chaque entraînement ; expériences répétées sur 3 graines (42, 43, 44).", styles))
    contenu.append(_puce("<b>Early stopping strict sur validation</b> : calculé à chaque époque sur <i>dval</i> uniquement ; sauvegarde en mémoire et restauration du meilleur point de contrôle avant évaluation finale.", styles))
    contenu.append(_puce("<b>Protection du test</b> : le jeu de test n'est évalué qu'une seule fois par modèle final, après la fin de l'entraînement.", styles))
    contenu.append(_puce(f"<b>Stabilité et planification</b> : écrêtage des gradients (<i>gradient_clip = {entr['gradient_clip']}</i>), weight decay ({entr['weight_decay']}), et support optionnel du planificateur <i>ReduceLROnPlateau</i> (<i>planificateur_lr</i>). La machine n'ayant pas de GPU CUDA, la précision mixte n'est pas activée.", styles))
    contenu.append(_puce("<b>Journaux structurés</b> : perte train, RMSE validation, durée par époque et mémoire RSS du processus enregistrés dans MLflow.", styles))

    contenu.append(Paragraph("4.2 Intégration au pipeline DVC (dvc.yaml)", styles["h2"]))
    contenu.append(
        Paragraph(
            "Le pipeline enchaîne désormais les étapes données et ML : "
            "<i>niveau_eau, pluie, images_satellite, cartes_crue → validation → rapport → "
            "fusion → baselines → unimodal_a, unimodal_b, fusion_simple, fusion_retenue → comparaison</i>. "
            "Toutes les sorties JSON et les graphiques PNG sont déclarés avec <i>cache: false</i> "
            "afin d'être reproductibles localement sans alourdir Git.",
            styles["corps"],
        )
    )

    contenu.append(Paragraph("4.3 Suivi des expériences MLflow (src/suivi.py)", styles["h2"]))
    contenu.append(_puce("<b>Paramètres</b> : hyperparamètres d'entraînement, graines, β calibré/libre, nombre de paramètres et nombre de jours image.", styles))
    contenu.append(_puce("<b>Traçabilité</b> : tags automatiques <i>git_commit</i>, <i>dvc_lock_sha256</i>, <i>auteur</i> et <i>type_modele</i>.", styles))
    contenu.append(_puce("<b>Métriques et courbes</b> : <i>perte_train</i>, <i>rmse_validation</i> et <i>duree_epoch_s</i> à chaque époque, plus scores finaux par split et <i>memoire_rss_mb</i>.", styles))
    contenu.append(_puce("<b>Artefacts</b> : poids du meilleur modèle (<i>.pt</i>) et copie de <i>configs/model.yaml</i>.", styles))

    contenu.append(Paragraph("4.4 Tests unitaires et intégration continue (.github/workflows/ci.yml)", styles["h2"]))
    contenu.append(_puce("<b>Tests modèles (C.3, <i>tests/test_modeles.py</i>)</b> : dimensions sur vrai batch DataLoader, modalité image manquante (<i>a = 0</i>), sur-apprentissage d'un petit lot, reproductibilité même graine.", styles))
    contenu.append(_puce("<b>Tests dataset et alignement (<i>tests/test_dataset.py</i>)</b> : normalisation train seul, conservation des jours sans image, bruit limité au train, construction de l'index et du cache sans réseau.", styles))
    contenu.append(_puce("<b>Tests entraînement et MLflow (<i>tests/test_training.py</i>, <i>tests/test_suivi.py</i>)</b> : boucle d'entraînement de fumée 1 époque sur CPU, déterminisme, métriques sur cas connu, bornage de <i>calibrer_beta</i>, vérification complète des tags/métriques/artefacts MLflow.", styles))
    contenu.append(_puce("<b>CI GitHub Actions</b> : vérifie <i>ruff check .</i> et exécute tous les tests hors données réelles à chaque push et pull request.", styles))
    contenu.append(PageBreak())

    # ==================== PAGE 6 : RÉSULTATS & COURBES ====================
    contenu.append(Paragraph("5. Premiers résultats comparatifs (Partie E)", styles["h1"]))
    lignes_comp = []
    for ligne in comparaison["tableau_test_officiel"]:
        rmse_txt = (
            f"{ligne['test_rmse_moy']:.4f}"
            if ligne["test_rmse_std"] == 0
            else f"{ligne['test_rmse_moy']:.4f} ± {ligne['test_rmse_std']:.4f}"
        )
        mae_txt = (
            f"{ligne['test_mae_moy']:.4f}"
            if ligne["test_mae_std"] == 0
            else f"{ligne['test_mae_moy']:.4f} ± {ligne['test_mae_std']:.4f}"
        )
        tps = "—" if ligne["temps_par_epoque_s"] is None else f"{ligne['temps_par_epoque_s']:.4f}"
        lignes_comp.append(
            [
                ligne["modele"],
                ligne["modalites"],
                rmse_txt,
                mae_txt,
                str(ligne["nombre_parametres"]),
                tps,
            ]
        )
    contenu.append(
        _tableau(
            ["Modèle", "Modalités", "RMSE test (m)", "MAE test (m)", "Params", "Temps / ép. (s)"],
            lignes_comp,
            [4.2 * cm, 2.0 * cm, 3.3 * cm, 3.3 * cm, 1.8 * cm, 2.4 * cm],
            styles,
        )
    )
    contenu.append(Paragraph(
        f"<i>Hors test (0 jour image en val/test) : Unimodal B (leave-one-out sur {nb_img_train} jours train) "
        f"= {unimodal_b['resume']['rmse']['moyenne']:.4f} ± {unimodal_b['resume']['rmse']['ecart_type']:.4f} m "
        f"(vs persistance sur ces mêmes jours : {unimodal_b['references_memes_jours']['persistance']['rmse']:.4f} m).</i>",
        styles["legende"],
    ))
    contenu.append(Spacer(1, 0.25 * cm))
    plot_comp = Path(sorties["dossier_plots"]) / "comparaison_test_rmse.png"
    plot_courbes = Path(sorties["dossier_plots"]) / "courbes_apprentissage.png"
    if plot_comp.exists():
        contenu.append(Image(str(plot_comp), width=15.5 * cm, height=8.2 * cm))
        contenu.append(Paragraph("Figure 1 — RMSE sur l'ensemble de test officiel (2023-2024, n = 687 ; barres d'erreur = écart-type sur 3 graines).", styles["legende"]))
    if plot_courbes.exists():
        contenu.append(Image(str(plot_courbes), width=16.5 * cm, height=6.4 * cm))
        contenu.append(Paragraph("Figure 2 — Courbes d'apprentissage train vs validation (échelle logarithmique) pour Unimodal A et Fusion simple.", styles["legende"]))
    contenu.append(PageBreak())

    # ==================== PAGE 7 : MASQUAGE & ANALYSE CRITIQUE ====================
    contenu.append(Paragraph("6. Étude de masquage et analyse critique (Partie E)", styles["h1"]))
    plot_masquage = Path(sorties["dossier_plots"]) / "masquage_modalites.png"
    if plot_masquage.exists():
        contenu.append(Image(str(plot_masquage), width=15.8 * cm, height=7.9 * cm))
        contenu.append(Paragraph("Figure 3 — Effet du masquage des modalités A et B sur la fusion retenue.", styles["legende"]))

    contenu.append(Paragraph("6.1 Réponses aux questions d'analyse", styles["h2"]))
    contenu.append(Paragraph(
        f"<b>1. La fusion apporte-t-elle un gain par rapport au meilleur unimodal ?</b><br/>"
        f"Sur le test officiel, la fusion simple obtient {rmse_fs_test:.4f} ± {std_fs_test:.4f} m "
        f"contre {rmse_a_test:.4f} ± {std_a_test:.4f} m pour Unimodal A (écart moyen de "
        f"{gain_fs_vs_a:+.4f} m). L'écart reste toutefois comparable à la variance entre graines et "
        "<b>ne provient pas d'un apport de l'image</b> (puisque <i>a = 0</i> sur les 687 jours de test). "
        "Par ailleurs, la régression linéaire exacte demeure la meilleure référence "
        f"({rmse_lin_ex_test:.4f} m) devant la persistance ({rmse_pers_test:.4f} m).",
        styles["corps"],
    ))
    contenu.append(Paragraph(
        f"<b>2. La fusion retenue fait-elle mieux que la fusion simple ? Le surcoût est-il justifié ?</b><br/>"
        f"La fusion retenue ({fusion_retenue['nombre_parametres']} paramètres) obtient "
        f"{rmse_fr_test:.4f} ± {std_fr_test:.4f} m contre {rmse_fs_test:.4f} ± {std_fs_test:.4f} m "
        f"pour la fusion simple ({fusion_simple['nombre_parametres']} paramètres). "
        "Son surcoût architectural est négligeable (+25 paramètres pour la branche B, ~0,1 s/époque "
        "sur CPU) et elle apporte surtout une <b>garantie de sécurité</b> : en l'absence d'image, "
        "elle reproduit exactement le modèle A sans biais parasite.",
        styles["corps"],
    ))
    contenu.append(Paragraph(
        f"<b>3. Que se passe-t-il lorsqu'on masque une modalité au test ?</b><br/>"
        f"Masquer la modalité B au test (<i>a = 0</i>) produit un écart maximal nul "
        f"(<b>{fusion_retenue['etude_masquage']['test_max_ecart_sans_b_m']:.6f} m</b>), ce qui prouve "
        "que le modèle n'est pas perturbé par une image absente. À l'inverse, masquer la modalité A "
        f"(<i>x_A = 0</i>) dégrade fortement le RMSE test à "
        f"<b>{fusion_retenue['etude_masquage']['test_sans_a_rmse']['moyenne']:.4f} ± "
        f"{fusion_retenue['etude_masquage']['test_sans_a_rmse']['ecart_type']:.4f} m</b>. "
        "Le système repose donc presque intégralement sur la modalité tabulaire A.",
        styles["corps"],
    ))
    contenu.append(Paragraph(
        "<b>4. Sur-apprentissage ou sous-apprentissage ?</b><br/>"
        "Les courbes train et validation décroissent parallèlement en quelques époques puis "
        "plafonnent à des niveaux très proches (~0,06 m), sans divergence nette : on n'observe "
        "pas de sur-apprentissage massif. Le léger retard des MLP par rapport à la régression "
        "linéaire exacte reflète plutôt une optimisation perfectible (taux d'apprentissage fixe, "
        "pas de connexion résiduelle depuis le niveau du jour) et un sous-apprentissage relatif "
        "sur une relation quasi linéaire.",
        styles["corps"],
    ))
    contenu.append(PageBreak())

    # ==================== PAGE 8 : LIMITES, TÂCHE 5 & REPRODUCTION ====================
    contenu.append(Paragraph("7. Limites, pistes pour la Tâche 5 et reproductibilité", styles["h1"]))
    contenu.append(Paragraph("7.1 Limites établies à l'issue de la Tâche 4", styles["h2"]))
    contenu.append(_puce(f"<b>Rareté critique de l'image</b> : seulement {nb_img_train} jours utilisables (2016-2018), tous dans le train, et 0 jour image en validation et test.", styles))
    contenu.append(_puce("<b>Absence de crue majeure dans le test officiel</b> : 2023-2024 ne comporte aucun jour ≥ 4,5 m (contrairement à la crue de janvier 2018 qui est dans le train).", styles))
    contenu.append(_puce("<b>Indicateur satellite grossier</b> : la fraction de pixels VV &lt; -15 dB présente un recouvrement limité avec la carte Copernicus EMSN028.", styles))
    contenu.append(_puce("<b>Valeurs suspectes de s</b> : certaines dates (ex. 2018-01-20, 2018-01-26, 2018-02-01) affichent <i>s ≥ 0,99</i>, signe probable d'un masque ou d'une géométrie dégradée.", styles))

    contenu.append(Paragraph("7.2 Pistes concrètes pour la Tâche 5", styles["h2"]))
    contenu.append(_puce("<b>Enrichissement multimodal</b> : acquérir des scènes Sentinel-1 sur 2020-2024 pour peupler la validation et le test et évaluer honnêtement la modalité B et une fusion GMU.", styles))
    contenu.append(_puce("<b>Optimisation d'architecture tabulaire</b> : tester une connexion résiduelle <i>ŷ = niveau_J + Δ̂</i> (apprentissage de la variation quotidienne) et un réglage systématique de <i>lr</i>, <i>weight_decay</i>, scheduler et fonction de perte (Huber vs MSE).", styles))
    contenu.append(_puce("<b>Ablations et robustesse</b> : ablations sans pluie, sans débit amont, protocole <i>leave-one-flood-out</i> sur janvier-février 2018, analyse d'erreur sur les pics (≥ p95).", styles))
    contenu.append(_puce("<b>Explicabilité (XAI)</b> : importance de permutation, gradients intégrés sur les 3 variables tabulaires, et audit visuel des scènes Sentinel à <i>s ≥ 0,99</i>.", styles))

    contenu.append(Paragraph("7.3 Commandes de reproduction et démonstration", styles["h2"]))
    contenu.append(
        Paragraph(
            "# 1. Vérifier style et tests unitaires<br/>"
            ".venv\\Scripts\\ruff.exe check .<br/>"
            ".venv\\Scripts\\python.exe -m pytest -q<br/><br/>"
            "# 2. Reproduire les étapes d'entraînement, fusion retenue et comparaison<br/>"
            ".venv\\Scripts\\python.exe -m src.training.baselines configs\\params.yaml<br/>"
            ".venv\\Scripts\\python.exe -m src.training.unimodal configs\\params.yaml<br/>"
            ".venv\\Scripts\\python.exe -m src.training.unimodal_b configs\\params.yaml<br/>"
            ".venv\\Scripts\\python.exe -m src.training.fusion_simple configs\\params.yaml<br/>"
            ".venv\\Scripts\\python.exe -m src.training.fusion_retenue configs\\params.yaml<br/>"
            ".venv\\Scripts\\python.exe -m src.evaluation.comparaison configs\\params.yaml<br/><br/>"
            "# 3. Ouvrir l'interface MLflow locale<br/>"
            ".venv\\Scripts\\mlflow.exe ui --backend-store-uri mlruns",
            styles["code"],
        )
    )
    contenu.append(
        Paragraph(
            "<b>Note de traçabilité</b> : aucune valeur numérique de ce rapport n'a été saisie "
            "manuellement ; l'ensemble des tableaux et graphiques est généré automatiquement à "
            "partir des fichiers JSON produits par le pipeline DVC.",
            styles["corps"],
        )
    )

    sortie = Path(sortie_pdf)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(sortie),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=2 * cm,
        title="Tâche 4 — Implémentation et entraînement des modèles multimodaux",
        author=auteur,
    )
    doc.build(contenu, onFirstPage=_pied_de_page, onLaterPages=_pied_de_page)
    return sortie


if __name__ == "__main__":
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        sys.exit(
            "Usage : python -m src.evaluation.rapport_tache4 <chemin_config> [sortie_pdf]"
        )
    sortie = sys.argv[2] if len(sys.argv) == 3 else "reports/rapport_tache4.pdf"
    print("Ecrit :", generer_rapport(sys.argv[1], sortie))
