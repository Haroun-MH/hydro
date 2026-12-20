"""Tests de qualité des données (étape A5) — sans appel internet.

Ces tests ne téléchargent rien : ils lisent uniquement les sorties locales
du pipeline (dossiers pipeline/, manifestes et tableau d'entraînement traité).
Tous les seuils, colonnes attendues et dates de découpage viennent de
configs/params.yaml (section "validation") : aucune valeur en dur ici.
Ils sont lancés automatiquement par l'étape "validation" de dvc.yaml :
si un contrôle échoue, dvc repro s'arrête.
"""

import warnings
from pathlib import Path

import pandas as pd
import pytest
import rasterio

from src.ingestion.water_level_hubeau import charger_config

# Dossier du dépôt (ce fichier vit dans tests/).
DEPOT = Path(__file__).resolve().parents[1]
CHEMIN_CONFIG = DEPOT / "configs" / "params.yaml"


@pytest.fixture(scope="module")
def config():
    """Lit la configuration complète une seule fois pour tous les tests."""
    return charger_config(CHEMIN_CONFIG)


def chemin_depot(chemin_relatif):
    """Renvoie le chemin absolu d'un chemin relatif écrit dans la config."""
    return DEPOT / chemin_relatif


def lit_csv(chemin_relatif):
    """Lit un CSV du dépôt (chemin relatif venant de la config)."""
    return pd.read_csv(chemin_depot(chemin_relatif))


def dates_lisibles(tableau, colonne):
    """Renvoie la colonne en dates ; échoue si une valeur n'est pas une date."""
    dates = pd.to_datetime(tableau[colonne], errors="coerce")
    assert dates.notna().all(), f"colonne {colonne} : valeurs non lisibles comme date"
    return dates


# ---------------------------------------------------------------------------
# 1. Schéma et types
# ---------------------------------------------------------------------------


def test_eau_schema_et_types(config):
    """Le CSV d'eau a les colonnes attendues, des dates et des nombres."""
    reglages = config["validation"]["eau"]
    tableau = lit_csv(config["sorties"]["ablon_niveau_brut_csv"])

    assert set(tableau.columns) == set(reglages["colonnes_attendues"]), (
        f"colonnes inattendues : {set(tableau.columns) ^ set(reglages['colonnes_attendues'])}"
    )
    dates_lisibles(tableau, reglages["colonne_date"])
    valeurs = pd.to_numeric(tableau[reglages["colonne_valeur"]], errors="coerce")
    assert valeurs.notna().sum() > 0, "aucune valeur de niveau lisible"
    assert pd.api.types.is_numeric_dtype(tableau[reglages["colonne_valeur"]]), (
        "la colonne de niveau n'est pas numérique"
    )


def test_pluie_schema_et_types(config):
    """Le CSV de pluie a les colonnes attendues, des dates et des nombres."""
    reglages = config["validation"]["pluie"]
    tableau = lit_csv(config["sorties"]["pluie_orly_csv"])

    assert set(tableau.columns) == set(reglages["colonnes_attendues"]), (
        f"colonnes inattendues : {set(tableau.columns) ^ set(reglages['colonnes_attendues'])}"
    )
    dates_lisibles(tableau, reglages["colonne_date"])
    assert pd.api.types.is_numeric_dtype(tableau[reglages["colonne_valeur"]]), (
        "la colonne de pluie n'est pas numérique"
    )


# ---------------------------------------------------------------------------
# 2. Valeurs manquantes, doublons, valeurs aberrantes
# ---------------------------------------------------------------------------


def test_eau_manquants_doublons_plage(config):
    """Eau : pas de doublon, peu de manquants, valeurs dans la plage réaliste."""
    reglages = config["validation"]["eau"]
    tableau = lit_csv(config["sorties"]["ablon_niveau_brut_csv"])
    colonne_date = reglages["colonne_date"]
    colonne_valeur = reglages["colonne_valeur"]

    doublons = int(tableau[colonne_date].duplicated().sum())
    assert doublons <= reglages["doublons_max"], f"{doublons} dates en double"

    manquants = int(tableau[colonne_valeur].isna().sum())
    assert manquants <= reglages["manquants_max"], (
        f"{manquants} valeurs manquantes (seuil {reglages['manquants_max']})"
    )

    valeurs = tableau[colonne_valeur].dropna()
    assert valeurs.min() >= reglages["valeur_min_mm"], (
        f"niveau trop bas : {valeurs.min()} mm (minimum attendu {reglages['valeur_min_mm']})"
    )
    assert valeurs.max() <= reglages["valeur_max_mm"], (
        f"niveau aberrant : {valeurs.max()} mm (maximum attendu {reglages['valeur_max_mm']})"
    )


def test_pluie_manquants_doublons_plage_et_qualite(config):
    """Pluie : pas de doublon, peu de manquants, jamais négative, qualité connue."""
    reglages = config["validation"]["pluie"]
    tableau = lit_csv(config["sorties"]["pluie_orly_csv"])
    colonne_date = reglages["colonne_date"]
    colonne_valeur = reglages["colonne_valeur"]

    doublons = int(tableau[colonne_date].duplicated().sum())
    assert doublons <= reglages["doublons_max"], f"{doublons} dates en double"

    manquants = int(tableau[colonne_valeur].isna().sum())
    assert manquants <= reglages["manquants_max"], (
        f"{manquants} valeurs manquantes (seuil {reglages['manquants_max']})"
    )

    valeurs = tableau[colonne_valeur].dropna()
    assert valeurs.min() >= reglages["valeur_min_mm"], (
        f"pluie négative trouvée : {valeurs.min()} mm"
    )
    assert valeurs.max() <= reglages["valeur_max_mm"], (
        f"pluie aberrante : {valeurs.max()} mm (maximum attendu {reglages['valeur_max_mm']})"
    )

    col_qualite = config["meteofrance"]["colonnes_sortie"]["quality"]
    qualites = tableau[col_qualite].dropna().unique()
    inconnues = [q for q in qualites if q not in reglages["qualites_autorisees"]]
    assert not inconnues, f"codes qualité inconnus : {inconnues}"

    # Les codes "signalés" (ex. 2 = douteuse) ne bloquent pas mais sont listés.
    signales = reglages.get("qualites_signalees") or []
    for code in signales:
        jours = tableau.loc[tableau[col_qualite] == code, colonne_date].astype(str).tolist()
        if jours:
            warnings.warn(
                f"{len(jours)} jour(s) avec code qualité {code} (valeur douteuse) : "
                + ", ".join(jours[:5])
                + (" ..." if len(jours) > 5 else "")
            )


# ---------------------------------------------------------------------------
# 3. Images satellite : présence, structure, images quasi vides
# ---------------------------------------------------------------------------


def test_satellite_manifeste_et_fichiers_presents(config):
    """Le manifeste a le bon nombre d'images, sans doublon, fichiers présents."""
    reglages = config["validation"]["satellite"]
    dossier = chemin_depot(config["sorties"]["images_satellite_pipeline"])
    manifeste = pd.read_csv(dossier / "manifest.csv")

    assert len(manifeste) == reglages["nb_images_attendu"], (
        f"{len(manifeste)} images dans le manifeste (attendu {reglages['nb_images_attendu']})"
    )
    # Chaque fichier image est unique. Une même scène Sentinel-1 peut servir
    # deux séries (Paris et Draveil) : seul le couple (scène, série) doit être
    # unique, pas le scene_id tout seul.
    doublons_fichiers = int(manifeste[reglages["colonne_fichier"]].duplicated().sum())
    assert doublons_fichiers == 0, f"{doublons_fichiers} fichiers image en double"
    paires = manifeste[[reglages["colonne_scene"], reglages["colonne_serie"]]]
    doublons_paires = int(paires.duplicated().sum())
    assert doublons_paires == 0, f"{doublons_paires} couples (scène, série) en double"

    manquants = [
        nom
        for nom in manifeste[reglages["colonne_fichier"]]
        if not (dossier / nom).is_file()
    ]
    assert not manquants, f"fichiers listés mais absents : {manquants}"


def test_satellite_dimensions_bandes_types(config):
    """Chaque image a les dimensions, bandes, type et nodata attendus."""
    reglages = config["validation"]["satellite"]
    satellite = config["satellite"]
    dossier = chemin_depot(config["sorties"]["images_satellite_pipeline"])
    manifeste = pd.read_csv(dossier / "manifest.csv")

    for _, ligne in manifeste.iterrows():
        serie = ligne[reglages["colonne_serie"]]
        assert serie in reglages["attentes_par_serie"], (
            f"série inconnue dans la validation : {serie}"
        )
        attente = reglages["attentes_par_serie"][serie]
        with rasterio.open(dossier / ligne[reglages["colonne_fichier"]]) as image:
            dims = (image.width, image.height)
            assert dims == tuple(attente["pixels"]), (
                f"{ligne[reglages['colonne_fichier']]} : dimensions {dims}"
                f" (attendu {tuple(attente['pixels'])})"
            )
            assert image.count == attente["nb_bandes"], (
                f"{ligne[reglages['colonne_fichier']]} : {image.count} bandes"
                f" (attendu {attente['nb_bandes']})"
            )
            assert set(image.dtypes) == {attente["dtype"]}, (
                f"{ligne[reglages['colonne_fichier']]} : types {set(image.dtypes)}"
                f" (attendu {attente['dtype']})"
            )
            assert image.nodata == attente["valeur_nodata"], (
                f"{ligne[reglages['colonne_fichier']]} : nodata {image.nodata}"
                f" (attendu {attente['valeur_nodata']})"
            )
            assert image.crs.to_string() == satellite["crs_sortie"], (
                f"{ligne[reglages['colonne_fichier']]} : CRS {image.crs}"
                f" (attendu {satellite['crs_sortie']})"
            )


def test_satellite_images_vides_seuil_nodata(config):
    """Aucune image quasi vide, sauf si listée dans exceptions_connues."""
    reglages = config["validation"]["satellite"]
    dossier = chemin_depot(config["sorties"]["images_satellite_pipeline"])
    manifeste = pd.read_csv(dossier / "manifest.csv")
    seuil = reglages["max_ratio_nodata"]
    exceptions = reglages.get("exceptions_connues") or {}

    ratios = {}
    for _, ligne in manifeste.iterrows():
        nom = ligne[reglages["colonne_fichier"]]
        with rasterio.open(dossier / nom) as image:
            valeurs = image.read()
            ratios[nom] = float((valeurs == image.nodata).sum()) / valeurs.size

    # Une exception déclarée mais absente du manifeste est une entrée à nettoyer.
    fichiers_manifeste = set(manifeste[reglages["colonne_fichier"]])
    for nom in exceptions:
        if nom not in fichiers_manifeste:
            warnings.warn(
                f"exception_connues : '{nom}' n'existe plus dans le manifeste "
                "(entrée à retirer de la config)"
            )

    trop_vides = {nom: r for nom, r in ratios.items() if r > seuil}
    non_autorisees = {
        nom: r for nom, r in trop_vides.items() if nom not in exceptions
    }
    assert not non_autorisees, (
        f"images quasi vides au-dessus du seuil {seuil} : "
        + ", ".join(f"{nom} ({r:.2%})" for nom, r in sorted(non_autorisees.items()))
        + " — ajouter à exceptions_connues seulement si c'est justifié"
    )
    for nom, r in trop_vides.items():
        warnings.warn(
            f"image très vide tolérée (exception_connues) : {nom} ({r:.2%} de nodata)"
        )


# ---------------------------------------------------------------------------
# 4. Cartes de crue : présence et intégrité
# ---------------------------------------------------------------------------


def test_cartes_crue_manifeste_et_fichiers_presents(config):
    """Le manifeste a le bon nombre de cartes, sans doublon, fichiers non vides."""
    reglages = config["validation"]["cartes_crue"]
    manifeste = pd.read_csv(chemin_depot(config["sorties"]["manifeste_cartes_crue_pipeline"]))

    assert len(manifeste) == reglages["nb_fichiers_attendu"], (
        f"{len(manifeste)} fichiers dans le manifeste"
        f" (attendu {reglages['nb_fichiers_attendu']})"
    )
    doublons = int(manifeste[reglages["colonne_fichier"]].duplicated().sum())
    assert doublons == 0, f"{doublons} fichiers en double dans le manifeste"

    # Les fichiers sont dans des sous-dossiers (EMSR265/, EMSN028/) : on passe
    # par le chemin relatif complet écrit par l'ingestion.
    for chemin_relatif in manifeste[reglages["colonne_chemin"]]:
        chemin = chemin_depot(chemin_relatif)
        assert chemin.is_file(), f"fichier listé mais absent : {chemin_relatif}"
        assert chemin.stat().st_size >= reglages["taille_min_octets"], (
            f"fichier vide (téléchargement cassé ?) : {chemin_relatif}"
        )


# ---------------------------------------------------------------------------
# 5. Cohérence entre les sources (clés, géographie, dates)
# ---------------------------------------------------------------------------


def test_coherence_cles_et_geographie(config):
    """Stations, grandeur hydro et coordonnées : les clés attendues, rien d'autre."""
    coherence = config["validation"]["coherence"]
    bbox = coherence["bbox_attendue"]  # [ouest, sud, est, nord]
    ouest, sud, est, nord = bbox

    eau = lit_csv(config["sorties"]["ablon_niveau_brut_csv"])
    attendu_station = config["stations"]["ablon"]["code_station"]
    stations_trouvees = {str(s) for s in eau["code_station"].dropna().unique()}
    assert stations_trouvees == {str(attendu_station)}, (
        f"stations d'eau inattendues : {stations_trouvees} (attendu {attendu_station})"
    )
    attendu_grandeur = config["stations"]["ablon"]["grandeur"]
    grandeurs = set(eau["grandeur_hydro_elab"].dropna().unique())
    assert grandeurs == {attendu_grandeur}, (
        f"grandeurs inattendues : {grandeurs} (attendu {attendu_grandeur})"
    )
    assert eau["latitude"].between(sud, nord).all() and eau["longitude"].between(
        ouest, est
    ).all(), "coordonnées de la station d'eau hors zone étudiée"

    pluie = lit_csv(config["sorties"]["pluie_orly_csv"])
    attendu_orly = config["meteofrance"]["station_orly"]
    stations_pluie = {str(s) for s in pluie["station_id"].dropna().unique()}
    assert stations_pluie == {str(attendu_orly)}, (
        f"stations de pluie inattendues : {stations_pluie} (attendu {attendu_orly})"
    )
    assert pluie["latitude"].between(sud, nord).all() and pluie["longitude"].between(
        ouest, est
    ).all(), "coordonnées de la station de pluie hors zone étudiée"


def test_coherence_dates_entre_modalites(config):
    """Images et cartes de crue tombent dans les plages eau/pluie ; trous marqués."""
    reglages = config["validation"]["satellite"]
    coherence = config["validation"]["coherence"]

    eau = lit_csv(config["sorties"]["ablon_niveau_brut_csv"])
    eau_debut, eau_fin = dates_lisibles(
        eau, config["validation"]["eau"]["colonne_date"]
    ).agg(["min", "max"])

    pluie = lit_csv(config["sorties"]["pluie_orly_csv"])
    pluie_debut, pluie_fin = dates_lisibles(
        pluie, config["validation"]["pluie"]["colonne_date"]
    ).agg(["min", "max"])

    # 1. Chaque date d'image doit être couverte par les périodes eau et pluie.
    dossier = chemin_depot(config["sorties"]["images_satellite_pipeline"])
    manifeste = pd.read_csv(dossier / "manifest.csv")
    dates_images = pd.to_datetime(
        manifeste[reglages["colonne_date"]], utc=True
    ).dt.tz_convert(None)
    hors_eau = dates_images[(dates_images < eau_debut) | (dates_images > eau_fin)]
    hors_pluie = dates_images[(dates_images < pluie_debut) | (dates_images > pluie_fin)]
    assert hors_eau.empty, f"images hors période d'eau : {sorted(hors_eau.dt.date.unique())}"
    assert hors_pluie.empty, f"images hors période de pluie : {sorted(hors_pluie.dt.date.unique())}"

    # 2. Chaque événement de crue doit tomber dans les périodes eau et pluie.
    for nom, periode in coherence["evenements_crues"].items():
        debut = pd.Timestamp(periode["debut"])
        fin = pd.Timestamp(periode["fin"])
        assert debut <= eau_fin and fin >= eau_debut, (
            f"crue {nom} hors période d'eau disponible"
        )
        assert debut <= pluie_fin and fin >= pluie_debut, (
            f"crue {nom} hors période de pluie disponible"
        )

    # 3. Absence explicitement marquée : on liste les jours d'image sans mesure
    #    ce jour-là (avertissement, pas une erreur — les sources ne coïncident
    #    pas toujours au jour près).
    dates_eau = set(dates_lisibles(eau, config["validation"]["eau"]["colonne_date"]).dt.date)
    dates_pluie = set(
        dates_lisibles(pluie, config["validation"]["pluie"]["colonne_date"]).dt.date
    )
    sans_eau = [d.date() for d in dates_images if d.date() not in dates_eau]
    sans_pluie = [d.date() for d in dates_images if d.date() not in dates_pluie]
    if sans_eau or sans_pluie:
        warnings.warn(
            f"jours d'image sans mesure d'eau ce jour-là : {sorted(set(sans_eau))} ; "
            f"jours d'image sans pluie ce jour-là : {sorted(set(sans_pluie))}"
        )


# ---------------------------------------------------------------------------
# 6. Anti-fuite : découpage train / validation / test par date
# ---------------------------------------------------------------------------


def test_anti_fuite_decoupage_par_date(config):
    """Découpage par date sans chevauchement ; table d'entraînement propre."""
    reglages = config["validation"]["decoupage"]
    chemin_table = chemin_depot(reglages["chemin_table_entrainement"])
    table = pd.read_csv(chemin_table)

    # 1. La table a les colonnes attendues.
    assert set(reglages["colonnes_attendues"]).issubset(table.columns), (
        f"colonnes manquantes : {set(reglages['colonnes_attendues']) - set(table.columns)}"
    )

    # 2. Les bornes sont chronologiques et sans chevauchement (garde anti-fuite).
    train_debut, train_fin = (pd.Timestamp(reglages[s][c]) for s in ("train",) for c in ("debut", "fin"))
    val_debut, val_fin = (pd.Timestamp(reglages["validation"][c]) for c in ("debut", "fin"))
    test_debut, test_fin = (pd.Timestamp(reglages["test"][c]) for c in ("debut", "fin"))
    assert train_debut < train_fin and val_debut < val_fin and test_debut < test_fin, (
        "chaque découpage doit avoir debut < fin"
    )
    assert train_fin < val_debut, "chevauchement train/validation (fuite possible)"
    assert val_fin < test_debut, "chevauchement validation/test (fuite possible)"

    # 3. Les dates de la table sont valides, sans doublon, et dans la période déclarée.
    dates = dates_lisibles(table, reglages["colonne_date"])
    doublons = int(table[reglages["colonne_date"]].duplicated().sum())
    assert doublons <= reglages["doublons_max"], f"{doublons} dates en double"
    assert dates.min() >= train_debut, (
        f"des dates précèdent le début du train : {dates.min().date()}"
    )
    assert dates.max() <= test_fin, f"des dates dépassent la fin du test : {dates.max().date()}"

    # 4. Chaque jour tombe dans UN SEUL découpage, et les 3 découpages ne sont pas vides.
    dans_train = int(dates.between(train_debut, train_fin).sum())
    dans_val = int(dates.between(val_debut, val_fin).sum())
    dans_test = int(dates.between(test_debut, test_fin).sum())
    assert dans_train + dans_val + dans_test == len(table), (
        "des lignes ne tombent dans aucun découpage (bornes mal réglées ?)"
    )
    assert min(dans_train, dans_val, dans_test) > 0, (
        f"découpage vide : train={dans_train}, validation={dans_val}, test={dans_test}"
    )

    # 5. Les trous de dates restent sous les seuils (et sont donc explicites).
    tous_les_jours = pd.date_range(dates.min(), dates.max(), freq="D")
    manquants = len(tous_les_jours) - dates.nunique()
    assert manquants <= reglages["manquants_max"], (
        f"{manquants} jours sans ligne (seuil {reglages['manquants_max']})"
    )
    ecart_max = int(dates.sort_values().diff().dt.days.max())
    assert ecart_max <= reglages["trou_consecutif_max_jours"], (
        f"trou consécutif de {ecart_max} jours (seuil {reglages['trou_consecutif_max_jours']})"
    )

    # 6. La logique du problème reste correcte : cible = J+1, pluie = J-1.
    cible = dates_lisibles(table, reglages["colonne_date_cible"])
    assert (cible - dates).dt.days.eq(1).all(), "target_date n'est pas toujours input_date + 1"
    jour_pluie = dates_lisibles(table, reglages["colonne_date_pluie"])
    assert (dates - jour_pluie).dt.days.eq(1).all(), (
        "rain_measurement_date n'est pas toujours input_date - 1"
    )
