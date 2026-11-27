"""Génère le rapport PDF final de la Tâche 3."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "rapport_complet_tache3.pdf"


def main() -> None:
    quality_path = ROOT / "data" / "processed" / "quality_report.json"
    quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}
    timeseries = quality.get("timeseries", {})

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="TitleCentered",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=21,
        leading=26,
        spaceAfter=20,
    ))
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 12

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="Projet multimodal — Tâche 3",
    )
    story = []

    story += [
        Spacer(1, 3 * cm),
        Paragraph("Projet 3 — Prévision de crues", styles["TitleCentered"]),
        Paragraph("Tâche 3 : automatisation DataOps et fusion multimodale", styles["Heading2"]),
        Spacer(1, 1 * cm),
        Paragraph("Modalités : séries hydrométriques Hub'Eau et images Sentinel-1/2", styles["BodyText"]),
        Paragraph("Date de génération : 27 novembre 2026", styles["BodyText"]),
        PageBreak(),
    ]

    story += [
        Paragraph("1. Introduction et rappel du projet", styles["Heading1"]),
        Paragraph(
            "Le projet vise à prévoir les crues à partir de deux familles de données "
            "complémentaires : une série temporelle structurée contenant la hauteur "
            "d'eau H et le débit Q, et des images radar/optiques Sentinel. La station "
            "retenue est La Seine à Paris - Austerlitz (F700000103).",
            styles["BodyText"],
        ),
        Paragraph(
            "La Tâche 3 transforme les scripts de collecte en pipeline reproductible, "
            "étudie les approches de fusion et prépare une architecture implémentable.",
            styles["BodyText"],
        ),
        PageBreak(),
        Paragraph("2. Sources de données et caractéristiques", styles["Heading1"]),
        Table([
            ["Modalité", "Source", "Granularité", "Format"],
            ["H/Q", "Hub'Eau", "10 min après préparation", "CSV"],
            ["Sentinel-2", "Copernicus Data Space", "visites approchées à 5 jours", "produits SAFE/archives"],
            ["Sentinel-1", "Copernicus Data Space", "visites approchées à 6 jours", "produits SAFE/archives"],
        ], colWidths=[2.2 * cm, 4 * cm, 4.2 * cm, 5 * cm], style=[
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
        ]),
        PageBreak(),
        Paragraph("3. Architecture DataOps", styles["Heading1"]),
        Paragraph(
            "Le dépôt sépare l'ingestion, la préparation, la validation, l'alignement "
            "et la fusion. Les paramètres sont externalisés dans configs/params.yaml.",
            styles["BodyText"],
        ),
        Paragraph(
            "Une commande Python ou DVC reconstruit les données ; dvc.yaml déclare "
            "les dépendances et sorties. Git suit le code, les configurations et le "
            "lock DVC. Les données volumineuses sont conservées hors du dépôt.",
            styles["BodyText"],
        ),
        PageBreak(),
        Paragraph("4. Prétraitement hydrométrique", styles["Heading1"]),
        Paragraph(
            "Les observations Hub'Eau sont paginées avec reprises sur erreurs "
            "transitoires, dédoublonnées sur station/date/grandeur, converties "
            "(H en mètres, Q en m³/s), puis rééchantillonnées à 10 minutes.",
            styles["BodyText"],
        ),
        Paragraph(
            f"Exécution récente : {timeseries.get('rows', 'N/A')} lignes ; "
            f"période {timeseries.get('start', 'N/A')} à {timeseries.get('end', 'N/A')}.",
            styles["BodyText"],
        ),
        PageBreak(),
        Paragraph("5. Qualité, alignement et traçabilité", styles["Heading1"]),
        Paragraph(
            "Les tests couvrent les colonnes, timestamps dupliqués, fréquence régulière, "
            "valeurs négatives, clés inter-modales et découpage chronologique.",
            styles["BodyText"],
        ),
        Paragraph(
            "Le rapport quality_report.json contient les volumes, bornes temporelles "
            "et taux de valeurs manquantes. La fiche DATA_CARD.md décrit sources, "
            "licences, volumes, biais et prétraitements.",
            styles["BodyText"],
        ),
        PageBreak(),
        Paragraph("6. Versionnement des données", styles["Heading1"]),
        Paragraph(
            "DVC est initialisé dans le dépôt et utilise un remote local par défaut "
            "sous data/dvc-storage. Ce remote peut être remplacé par Google Drive, "
            "S3 ou un dossier partagé. dvc pull/dvc push reproduisent les données.",
            styles["BodyText"],
        ),
        PageBreak(),
        Paragraph("7. État de l'art de la fusion", styles["Heading1"]),
        Table([
            ["Approche", "Principe", "Avantages", "Limites"],
            ["Précoce", "concatène les données/bruits", "simple, captures interactions", "synchronisation stricte"],
            ["Tardive", "modèles séparés puis vote", "robuste aux absences", "peu d'interactions"],
            ["Intermédiaire", "encodeurs + représentation latente", "interactions riches", "plus complexe"],
            ["Attention croisée", "requête modalité/mémoire", "alignement flexible", "calcul et volume élevés"],
        ], colWidths=[2.6 * cm, 4.5 * cm, 4.8 * cm, 3.8 * cm], style=[
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
        ]),
        PageBreak(),
        Paragraph("8. Choix argumenté", styles["Heading1"]),
        Paragraph(
            "Une concaténation intermédiaire est retenue pour la phase initiale : "
            "les données hydrométriques sont régulières, les visites satellite sont "
            "plus rares et les modalités peuvent manquer. Elle utilise des encodeurs "
            "séparés, une représentation commune de dimension 64 et un token appris "
            "pour chaque image absente.",
            styles["BodyText"],
        ),
        PageBreak(),
        Paragraph("9. Architecture proposée", styles["Heading1"]),
        Paragraph(
            "Entrée temporelle : fenêtre de 36 pas × 2. Encodeur : GRU bidirectionnel "
            "64 sorties puis projection 64. Encodeur image : ResNet-18 pré-entraîné "
            "gelé puis projection 64. Fusion : concaténation [h_t, h_i_masqué, "
            "delta_t/360]. Tête MLP 129 -> 64 -> sortie.",
            styles["BodyText"],
        ),
        Paragraph(
            "Perte principale MAE, auxiliaire temporelle λ=0.2, modality dropout à "
            "20 % et AdamW. Baselines : persistance, GRU seul, image seule, fusion tardive.",
            styles["BodyText"],
        ),
        PageBreak(),
        Paragraph("10. Intégration et pipeline futur", styles["Heading1"]),
        Paragraph(
            "Étapes ajoutées : recherche Copernicus, téléchargement, prétraitement "
            "128×128, index horaire, cache des représentations image, fenêtres "
            "temporelles, découpage chronologique, entraînement, métriques et ablations.",
            styles["BodyText"],
        ),
        Paragraph(
            "Le code Copernicus prend CDSE_CLIENT_ID/CDSE_CLIENT_SECRET depuis .env "
            "sans les écrire dans Git. Sans identifiants, il ajoute une absence "
            "explicite et laisse le pipeline hydrométrique opérationnel.",
            styles["BodyText"],
        ),
        PageBreak(),
        Paragraph("11. Résultats actuels et limites", styles["Heading1"]),
        Paragraph(
            "Six tests unitaires passent : qualité temporelle, alignement inter-modal, "
            "dimension de fusion, masquage et séparation des ensembles.",
            styles["BodyText"],
        ),
        Paragraph(
            "Le pipeline a été exécuté avec succès par DVC sur un échantillon d'un jour. "
            "La collecte réelle Sentinel reste dépendante d'identifiants Copernicus "
            "valides. Ce verrou externe est documenté et géré par échec contrôlé.",
            styles["BodyText"],
        ),
        PageBreak(),
        Paragraph("12. Conclusion et prochaines étapes", styles["Heading1"]),
        Paragraph(
            "La Tâche 3 fournit une base DataOps complète : données reproductibles, "
            "tests automatiques, CI, configuration, traçabilité, DVC, index multimodal "
            "et architecture de fusion précise. Il reste à collecter les images réelles, "
            "entraîner les baselines et réaliser les ablations.",
            styles["BodyText"],
        ),
        Paragraph("Références", styles["Heading2"]),
        Paragraph(
            "Baltrušaitis et al., IEEE TPAMI 2019 ; Zadeh et al., EMNLP 2017 ; "
            "Liu et al., ACL 2018 ; Perez et al., AAAI 2018 ; Radford et al., "
            "ICML 2021 ; Kreuzberger et al., IEEE Access 2023 ; documentation DVC.",
            styles["BodyText"],
        ),
    ]

    doc.build(story)
    print(OUTPUT)


if __name__ == "__main__":
    main()
