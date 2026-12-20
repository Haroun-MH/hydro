"""Contrôles de qualité des données, réutilisables (données réelles et échantillon).

Fonctions sans appel réseau : elles reçoivent un tableau pandas déjà lu et les
réglages de configs/params.yaml (section validation). Chacune renvoie la liste
des problèmes trouvés (liste vide = tout va bien) ; pour la pluie, les codes
qualité "signalés" sont renvoyés à part en avertissements.
Aucune valeur n'est codée en dur ici.
"""

import pandas as pd


def _problemes_schema_et_types(tableau, reglages):
    """Colonnes exactes, dates lisibles, colonne de valeurs numérique."""
    problemes = []
    attendues = set(reglages["colonnes_attendues"])
    manquantes = sorted(attendues - set(tableau.columns))
    inattendues = sorted(set(tableau.columns) - attendues)
    if manquantes:
        problemes.append(f"colonnes manquantes : {manquantes}")
    if inattendues:
        problemes.append(f"colonnes inattendues : {inattendues}")
    if problemes:
        return problemes

    colonne_date = reglages["colonne_date"]
    dates = pd.to_datetime(tableau[colonne_date], errors="coerce")
    if not dates.notna().all():
        mauvaises = tableau.loc[dates.isna(), colonne_date].astype(str).unique().tolist()
        problemes.append(f"colonne {colonne_date} : dates illisibles : {mauvaises[:5]}")

    colonne_valeur = reglages["colonne_valeur"]
    if not pd.api.types.is_numeric_dtype(tableau[colonne_valeur]):
        problemes.append(
            f"colonne {colonne_valeur} : type non numérique ({tableau[colonne_valeur].dtype})"
        )
    return problemes


def _problemes_valeurs(tableau, reglages):
    """Doublons, valeurs manquantes et plage autorisée d'une colonne."""
    problemes = []
    colonne_date = reglages["colonne_date"]
    colonne_valeur = reglages["colonne_valeur"]

    doublons = int(tableau[colonne_date].duplicated().sum())
    if doublons > reglages["doublons_max"]:
        problemes.append(f"{doublons} dates en double (seuil {reglages['doublons_max']})")

    manquants = int(tableau[colonne_valeur].isna().sum())
    if manquants > reglages["manquants_max"]:
        problemes.append(f"{manquants} valeurs manquantes (seuil {reglages['manquants_max']})")

    valeurs = tableau[colonne_valeur].dropna()
    if valeurs.empty:
        problemes.append(f"colonne {colonne_valeur} : aucune valeur")
        return problemes
    if valeurs.min() < reglages["valeur_min_mm"]:
        problemes.append(
            f"valeur trop basse : {valeurs.min()} mm"
            f" (minimum attendu {reglages['valeur_min_mm']})"
        )
    if valeurs.max() > reglages["valeur_max_mm"]:
        problemes.append(
            f"valeur trop haute : {valeurs.max()} mm"
            f" (maximum attendu {reglages['valeur_max_mm']})"
        )
    return problemes


def problemes_schema(tableau, reglages):
    """Schéma et types d'un tableau (eau ou pluie) selon les réglages."""
    return _problemes_schema_et_types(tableau, reglages)


def problemes_valeurs_eau(tableau, reglages):
    """Valeurs du tableau d'eau : doublons, manquants, plage réaliste."""
    return _problemes_valeurs(tableau, reglages)


def problemes_valeurs_pluie(tableau, reglages):
    """Valeurs de pluie : doublons, manquants, plage, codes qualité.

    Renvoie (problemes, avertissements). Les codes "signalés" (ex. 2 = douteuse)
    ne bloquent pas : ils sont listés en avertissement avec leurs dates.
    """
    problemes = _problemes_valeurs(tableau, reglages)
    avertissements = []
    colonne_qualite = reglages["colonne_qualite"]
    if colonne_qualite in tableau.columns:
        qualites = tableau[colonne_qualite].dropna().unique()
        inconnues = sorted(q for q in qualites if q not in reglages["qualites_autorisees"])
        if inconnues:
            problemes.append(f"codes qualité inconnus : {inconnues}")
        for code in reglages.get("qualites_signalees") or []:
            jours = tableau.loc[
                tableau[colonne_qualite] == code, reglages["colonne_date"]
            ].astype(str).tolist()
            if jours:
                avertissements.append(
                    f"{len(jours)} jour(s) avec code qualité {code} (valeur douteuse) : "
                    + ", ".join(jours[:5])
                    + (" ..." if len(jours) > 5 else "")
                )
    return problemes, avertissements
