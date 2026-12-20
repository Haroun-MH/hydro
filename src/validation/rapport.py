"""Rapport de statistiques des données du pipeline (HTML + JSON).

Lit les sorties du pipeline (CSV d'eau et de pluie, images satellite,
cartes de crue) et les réglages de configs/params.yaml (sections sorties,
validation, rapport). Écrit un rapport lisible (HTML) et un résumé
structuré (JSON). Aucun chemin, seuil ou valeur mesurée n'est codé en dur
ici ; aucun appel réseau.
"""

import html
import json
from pathlib import Path

import pandas as pd
import rasterio
import yaml

from src.journal import Journal
from src.validation.qualite import problemes_valeurs_pluie


def charger_config(chemin_config):
    """Lit le fichier YAML de configuration et renvoie un dictionnaire."""
    with Path(chemin_config).open("r", encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def _pourcent(partie, total, decimales):
    """Pourcentage arrondi ; renvoie 0.0 si le total est vide."""
    if total == 0:
        return 0.0
    return round(100.0 * partie / total, decimales)


def _stats_tableau(tableau, colonne_date, colonne_valeur, decimales):
    """Volumes, période couverte et valeurs manquantes d'un tableau."""
    dates = pd.to_datetime(tableau[colonne_date], errors="coerce")
    cellules_manquantes = int(tableau.isna().sum().sum())
    valeurs_manquantes = int(tableau[colonne_valeur].isna().sum())
    debut = dates.min().date().isoformat() if dates.notna().any() else None
    fin = dates.max().date().isoformat() if dates.notna().any() else None
    return {
        "lignes": int(len(tableau)),
        "colonnes": int(len(tableau.columns)),
        "periode": {"debut": debut, "fin": fin},
        "cellules_manquantes": cellules_manquantes,
        "pct_cellules_manquantes": _pourcent(
            cellules_manquantes, int(tableau.size), decimales
        ),
        "valeurs_manquantes": valeurs_manquantes,
        "pct_valeurs_manquantes": _pourcent(
            valeurs_manquantes, int(len(tableau)), decimales
        ),
    }


def _stats_satellite(dossier, chemin_manifeste, reglages, decimales):
    """Volume, période, taux de nodata par image et avertissements satellite."""
    manifeste = pd.read_csv(chemin_manifeste)
    colonne_fichier = reglages["colonne_fichier"]
    colonne_serie = reglages["colonne_serie"]
    colonne_date = reglages["colonne_date"]

    dates = pd.to_datetime(manifeste[colonne_date], utc=True, errors="coerce")
    taux_bruts = {}
    for nom in manifeste[colonne_fichier]:
        with rasterio.open(dossier / nom) as image:
            valeurs = image.read()
            taux_bruts[str(nom)] = float((valeurs == image.nodata).sum()) / valeurs.size

    nodata_pct = {
        nom: round(100.0 * taux, decimales) for nom, taux in taux_bruts.items()
    }
    seuil = float(reglages["max_ratio_nodata"])
    exceptions = reglages.get("exceptions_connues") or {}
    au_dessus = sorted(nom for nom, taux in taux_bruts.items() if taux > seuil)

    avertissements = []
    for nom in au_dessus:
        if nom in exceptions:
            avertissements.append(
                f"image très vide tolérée (exception connue) : "
                f"{nom} ({nodata_pct[nom]} % de nodata)"
            )
        else:
            avertissements.append(
                f"image au-dessus du seuil de nodata ({round(100.0 * seuil, decimales)} %) : "
                f"{nom} ({nodata_pct[nom]} % de nodata)"
            )
    presents = set(manifeste[colonne_fichier].astype(str))
    for nom in exceptions:
        if nom not in presents:
            avertissements.append(f"exception connue absente du manifeste : {nom}")

    par_serie = manifeste[colonne_serie].value_counts().sort_index()
    stats = {
        "nb_images": int(len(manifeste)),
        "par_serie": {str(serie): int(nombre) for serie, nombre in par_serie.items()},
        "periode": {
            "debut": dates.min().isoformat() if dates.notna().any() else None,
            "fin": dates.max().isoformat() if dates.notna().any() else None,
        },
        "seuil_nodata_pct": round(100.0 * seuil, decimales),
        "nodata_par_image": nodata_pct,
        "images_au_dessus_seuil": au_dessus,
    }
    return stats, avertissements


def _stats_cartes(chemin_manifeste, reglages, coherence):
    """Volume des cartes de crue (fichiers, octets) et périodes des événements."""
    manifeste = pd.read_csv(chemin_manifeste)
    colonne_activation = reglages["colonne_activation"]
    colonne_taille = reglages["colonne_taille"]

    par_activation = {}
    for activation, groupe in manifeste.groupby(colonne_activation, sort=True):
        par_activation[str(activation)] = {
            "fichiers": int(len(groupe)),
            "octets": int(groupe[colonne_taille].sum()),
        }
    evenements = {
        str(nom): {"debut": str(periode["debut"]), "fin": str(periode["fin"])}
        for nom, periode in coherence["evenements_crues"].items()
    }
    return {
        "nb_fichiers": int(len(manifeste)),
        "octets_total": int(manifeste[colonne_taille].sum()),
        "par_activation": par_activation,
        "evenements_crue": evenements,
    }


def construire_rapport(config):
    """Calcule toutes les statistiques du rapport depuis les sorties du pipeline."""
    decimales = int(config["rapport"]["decimales_pourcent"])
    sorties = config["sorties"]
    validation = config["validation"]

    tableau_eau = pd.read_csv(sorties["ablon_niveau_brut_csv"])
    reglages_eau = validation["eau"]
    eau = _stats_tableau(
        tableau_eau,
        reglages_eau["colonne_date"],
        reglages_eau["colonne_valeur"],
        decimales,
    )

    tableau_pluie = pd.read_csv(sorties["pluie_orly_csv"])
    reglages_pluie = validation["pluie"]
    pluie = _stats_tableau(
        tableau_pluie,
        reglages_pluie["colonne_date"],
        reglages_pluie["colonne_valeur"],
        decimales,
    )
    _, avertissements_pluie = problemes_valeurs_pluie(tableau_pluie, reglages_pluie)

    satellite, avertissements_satellite = _stats_satellite(
        Path(sorties["images_satellite_pipeline"]),
        sorties["manifeste_satellite_pipeline"],
        validation["satellite"],
        decimales,
    )
    cartes = _stats_cartes(
        sorties["manifeste_cartes_crue_pipeline"],
        validation["cartes_crue"],
        validation["coherence"],
    )

    return {
        "titre": config["rapport"]["titre"],
        "eau": eau,
        "pluie": pluie,
        "images_satellite": satellite,
        "cartes_crue": cartes,
        "avertissements": list(avertissements_pluie) + avertissements_satellite,
    }


def _texte(valeur):
    """Échappe une valeur pour insertion dans du HTML."""
    return html.escape(str(valeur))


def _tableau(entetes, lignes):
    """Construit un tableau HTML simple à partir d'en-têtes et de lignes."""
    morceaux = ["<table>", "<tr>"]
    morceaux.extend(f"<th>{_texte(entete)}</th>" for entete in entetes)
    morceaux.append("</tr>")
    for ligne in lignes:
        morceaux.append("<tr>")
        morceaux.extend(f"<td>{_texte(cellule)}</td>" for cellule in ligne)
        morceaux.append("</tr>")
    morceaux.append("</table>")
    return "\n".join(morceaux)


def _tableau_cles(valeurs):
    """Tableau HTML à deux colonnes (libellé, valeur)."""
    return _tableau(["Indicateur", "Valeur"], list(valeurs.items()))


def construire_html(rapport):
    """Met en forme le rapport en une page HTML autonome."""
    eau = rapport["eau"]
    pluie = rapport["pluie"]
    satellite = rapport["images_satellite"]
    cartes = rapport["cartes_crue"]
    avertissements = rapport["avertissements"]

    if avertissements:
        liste_avertissements = "<ul>\n" + "\n".join(
            f"<li>{_texte(message)}</li>" for message in avertissements
        ) + "\n</ul>"
    else:
        liste_avertissements = "<p>Aucun avertissement.</p>"

    lignes_eau = {
        "Lignes": eau["lignes"],
        "Colonnes": eau["colonnes"],
        "Période": f"{eau['periode']['debut']} → {eau['periode']['fin']}",
        "Cellules manquantes": (
            f"{eau['cellules_manquantes']} ({eau['pct_cellules_manquantes']} %)"
        ),
        "Valeurs manquantes (colonne valeur)": (
            f"{eau['valeurs_manquantes']} ({eau['pct_valeurs_manquantes']} %)"
        ),
    }
    lignes_pluie = {
        "Lignes": pluie["lignes"],
        "Colonnes": pluie["colonnes"],
        "Période": f"{pluie['periode']['debut']} → {pluie['periode']['fin']}",
        "Cellules manquantes": (
            f"{pluie['cellules_manquantes']} ({pluie['pct_cellules_manquantes']} %)"
        ),
        "Valeurs manquantes (colonne valeur)": (
            f"{pluie['valeurs_manquantes']} ({pluie['pct_valeurs_manquantes']} %)"
        ),
    }
    lignes_satellite = {
        "Nombre d'images": satellite["nb_images"],
        "Par série": ", ".join(
            f"{serie} : {nombre}" for serie, nombre in satellite["par_serie"].items()
        ),
        "Période": f"{satellite['periode']['debut']} → {satellite['periode']['fin']}",
        "Seuil d'alerte nodata (%)": satellite["seuil_nodata_pct"],
    }
    lignes_cartes = {
        "Nombre de fichiers": cartes["nb_fichiers"],
        "Octets au total": cartes["octets_total"],
    }

    table_nodata = _tableau(
        ["Image", "% pixels nodata"],
        [
            (nom, satellite["nodata_par_image"][nom])
            for nom in sorted(satellite["nodata_par_image"])
        ],
    )
    table_activations = _tableau(
        ["Activation", "Fichiers", "Octets"],
        [
            (activation, infos["fichiers"], infos["octets"])
            for activation, infos in cartes["par_activation"].items()
        ],
    )
    table_evenements = _tableau(
        ["Événement", "Début", "Fin"],
        [
            (nom, periode["debut"], periode["fin"])
            for nom, periode in cartes["evenements_crue"].items()
        ],
    )

    titre = _texte(rapport["titre"])
    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>{titre}</title>
<style>
body {{ font-family: sans-serif; margin: 2rem auto; max-width: 900px; line-height: 1.4; }}
table {{ border-collapse: collapse; margin: 0.5rem 0 1.5rem; width: 100%; }}
th, td {{ border: 1px solid #999; padding: 0.3rem 0.5rem; text-align: left; }}
th {{ background: #eee; }}
</style>
</head>
<body>
<h1>{titre}</h1>

<h2>Avertissements</h2>
{liste_avertissements}

<h2>Niveau d'eau (Ablon, Hub'Eau)</h2>
{_tableau_cles(lignes_eau)}

<h2>Pluie quotidienne (Orly, Météo-France)</h2>
{_tableau_cles(lignes_pluie)}

<h2>Images satellite (Sentinel-1 / Sentinel-2)</h2>
{_tableau_cles(lignes_satellite)}
{table_nodata}

<h2>Cartes de crue (Copernicus)</h2>
{_tableau_cles(lignes_cartes)}
{table_activations}
{table_evenements}
</body>
</html>
"""


def run(chemin_config):
    """Génère le rapport HTML et JSON, journalise l'étape, renvoie les 2 chemins."""
    config = charger_config(chemin_config)
    journal = Journal(config, "rapport")
    journal.info("debut")
    try:
        rapport = construire_rapport(config)
        for message in rapport["avertissements"]:
            journal.avertissement(message)

        chemin_html = Path(config["rapport"]["sortie_html"])
        chemin_json = Path(config["rapport"]["sortie_json"])
        chemin_html.parent.mkdir(parents=True, exist_ok=True)
        chemin_json.parent.mkdir(parents=True, exist_ok=True)

        chemin_html.write_text(
            construire_html(rapport), encoding="utf-8", newline="\n"
        )
        contenu_json = json.dumps(rapport, ensure_ascii=False, indent=2)
        chemin_json.write_text(contenu_json, encoding="utf-8", newline="\n")
        total_lignes = (
            rapport["eau"]["lignes"]
            + rapport["pluie"]["lignes"]
            + rapport["images_satellite"]["nb_images"]
            + rapport["cartes_crue"]["nb_fichiers"]
        )
        journal.fin(lignes=total_lignes, fichiers=2)
        return chemin_html, chemin_json
    finally:
        journal.fermer()


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        sys.exit("Usage : python -m src.validation.rapport <chemin_config>")
    print(*run(sys.argv[1]))
