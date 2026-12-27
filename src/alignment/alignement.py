"""Alignement quotidien : tableau de prévision J+1 et index Sentinel.

Deux productions, deux sous-commandes :
- ``tableau`` : construit le tableau d'entraînement aligné par date
  (niveau Ablon J, débit amont J, pluie Orly de la période précédente,
  cible niveau J+1) depuis les CSV sources ;
- ``index`` (défaut historique) : aligne les scènes Sentinel sur ce
  tableau et produit l'index quotidien + le cache des indicateurs.

Les chemins et conversions du tableau viennent de la section optionnelle
``alignement`` de configs/params.yaml ; à défaut, les valeurs ci-dessous
reprennent les fichiers déjà présents dans le dépôt (sorties du pipeline
et fichier brut Sainte-Assise suivi par DVC). Le facteur de conversion du
débit suppose une source Hub'Eau en l/s (QMNJ) : à confirmer dans
params.yaml (``alignement.facteur_debit_m3s``) avant de régénérer le
tableau officiel.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import yaml

from src.models.encoders import IndicateurImage


def charger_config(chemin_config: str | Path) -> dict:
    """Lit le fichier YAML de paramètres."""
    with Path(chemin_config).open("r", encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def attribuer_split(dates: pd.Series, decoupage: dict) -> pd.Series:
    """Attribue train, validation ou test selon les bornes officielles."""
    dates_lues = pd.to_datetime(dates, errors="raise").dt.normalize()
    splits = pd.Series(index=dates.index, dtype="object")
    for nom in ("train", "validation", "test"):
        bornes = decoupage[nom]
        debut = pd.Timestamp(bornes["debut"])
        fin = pd.Timestamp(bornes["fin"])
        masque = dates_lues.between(debut, fin, inclusive="both")
        splits.loc[masque] = nom
    if splits.isna().any():
        dates_hors_plage = dates.loc[splits.isna()].astype(str).head(5).tolist()
        raise ValueError(f"Dates hors du découpage validation.decoupage : {dates_hors_plage}")
    return splits


COLONNES_TABLEAU = [
    "input_date",
    "rain_measurement_date",
    "target_date",
    "ablon_level_today_m",
    "upstream_flow_today_m3s",
    "orly_rain_previous_period_mm",
    "target_ablon_level_m_tomorrow",
]

# Défauts si la section alignement de params.yaml est absente : fichiers
# déjà présents (pipeline niveau/pluie, brut Sainte-Assise suivi par DVC).
DEFAUTS_ALIGNEMENT = {
    "debit_amont_csv": "data/raw/hydrometry/sainte_assise_qmnj_20070101_20261217_raw.csv",
    "colonne_date_hubeau": "date_obs_elab",
    "colonne_valeur_hubeau": "resultat_obs_elab",
    "colonne_date_pluie": "date",
    "colonne_pluie_mm": "precipitation_mm",
    # Niveau Hub'Eau en mm -> m ; débit supposé en l/s -> m3/s (à confirmer).
    "facteur_niveau_m": 0.001,
    "facteur_debit_m3s": 0.001,
    "decalage_pluie_jours": 1,
}


def _lire_serie_quotidienne(chemin, colonne_date, colonne_valeur, nom):
    """Lit un CSV source en série quotidienne indexée par date normalisée."""
    tableau = pd.read_csv(chemin)
    manquantes = {colonne_date, colonne_valeur} - set(tableau.columns)
    if manquantes:
        raise ValueError(f"Colonnes manquantes dans {chemin} ({nom}) : {sorted(manquantes)}")
    brut = tableau[colonne_date].astype(str).str.strip()
    if brut.str.fullmatch(r"\d{8}").all():
        dates = pd.to_datetime(brut, format="%Y%m%d", errors="raise")
    else:
        dates = pd.to_datetime(brut, errors="raise", utc=True, format="mixed")
        dates = dates.dt.tz_convert("Europe/Paris").dt.tz_localize(None)
    dates = dates.dt.normalize()
    brut_valeurs = (
        tableau[colonne_valeur].astype(str).str.replace(r"[\s\u202f]", "", regex=True)
        .str.replace(",", ".", regex=False)
    )
    valeurs = pd.to_numeric(brut_valeurs, errors="coerce")
    serie = pd.Series(valeurs.to_numpy(dtype=float), index=dates, name=nom)
    if serie.index.duplicated().any():
        raise ValueError(f"Dates en double dans {chemin} ({nom}).")
    return serie.sort_index()


def _harmoniser_niveau(niveau, reglages):
    """Corrige le changement de référentiel Ablon de janvier 2019.

    La série brute monte de ~912 mm/jour pendant janvier 2019 puis se
    stabilise ~27,36 m au-dessus de l'ancien référentiel (altitude vs
    hauteur d'échelle). On exclut le mois de transition et on soustrait
    le décalage constant ensuite ; paramètres dans configs/params.yaml
    (section alignement), aucun chiffre en dur dans le code métier.
    """
    decalage = float(reglages.get("decalage_niveau_m") or 0.0)
    if not decalage:
        return niveau
    debut = pd.Timestamp(reglages["date_debut_decalage_niveau"])
    transition_debut = pd.Timestamp(reglages["transition_niveau_debut"])
    niveau = niveau.copy()
    niveau.loc[(niveau.index >= transition_debut) & (niveau.index < debut)] = float("nan")
    niveau.loc[niveau.index >= debut] -= decalage
    return niveau


def construire_tableau(
    config: dict, chemin_racine: str | Path = "."
) -> Path:
    """Produit le tableau d'entraînement aligné par date (cas complets).

    Une ligne par jour J de la plage du découpage officiel : niveau Ablon
    J, débit amont J, pluie Orly mesurée ``decalage_pluie_jours`` avant J,
    cible niveau Ablon J+1. Les jours incomplets sont écartés (aucune
    imputation), comme dans le tableau actuel sans valeur manquante.
    """
    racine = Path(chemin_racine)
    reglages = {**DEFAUTS_ALIGNEMENT, **(config.get("alignement") or {})}
    sorties = config.get("sorties") or {}
    decoupage = config["validation"]["decoupage"]

    chemin_niveau = racine / (
        reglages.get("niveau_ablon_csv") or sorties["ablon_niveau_brut_csv"]
    )
    chemin_debit = racine / reglages["debit_amont_csv"]
    chemin_pluie = racine / (
        reglages.get("pluie_orly_csv") or sorties["pluie_orly_csv"]
    )
    sortie = racine / (
        reglages.get("tableau_entrainement_csv")
        or decoupage["chemin_table_entrainement"]
    )

    niveau = _harmoniser_niveau(_lire_serie_quotidienne(
        chemin_niveau,
        reglages["colonne_date_hubeau"],
        reglages["colonne_valeur_hubeau"],
        "niveau",
    ) * float(reglages["facteur_niveau_m"]), reglages)
    debit = _lire_serie_quotidienne(
        chemin_debit,
        reglages["colonne_date_hubeau"],
        reglages["colonne_valeur_hubeau"],
        "debit",
    ) * float(reglages["facteur_debit_m3s"])
    pluie = _lire_serie_quotidienne(
        chemin_pluie,
        reglages["colonne_date_pluie"],
        reglages["colonne_pluie_mm"],
        "pluie",
    )

    debut = pd.Timestamp(decoupage["train"]["debut"])
    fin = pd.Timestamp(decoupage["test"]["fin"])
    jours = pd.date_range(debut, fin, freq="D")
    decalage = pd.Timedelta(days=int(reglages["decalage_pluie_jours"]))
    tableau = pd.DataFrame(
        {
            "input_date": jours,
            "rain_measurement_date": jours - decalage,
            "target_date": jours + pd.Timedelta(days=1),
            "ablon_level_today_m": niveau.reindex(jours).to_numpy(),
            "upstream_flow_today_m3s": debit.reindex(jours).to_numpy(),
            "orly_rain_previous_period_mm": pluie.reindex(jours - decalage).to_numpy(),
            "target_ablon_level_m_tomorrow": niveau.reindex(
                jours + pd.Timedelta(days=1)
            ).to_numpy(),
        }
    )
    colonnes = decoupage.get("colonnes_attendues") or COLONNES_TABLEAU
    tableau = tableau.dropna(subset=COLONNES_TABLEAU[3:])
    if tableau.empty:
        def _plage(serie):
            return f"{serie.index.min()}..{serie.index.max()} n={serie.notna().sum()}"
        raise ValueError(
            "Aucun jour complet dans la plage du découpage : "
            f"niveau[{_plage(niveau)}] debit[{_plage(debit)}] "
            f"pluie[{_plage(pluie)}] plage={debut.date()}..{fin.date()}"
        )
    for colonne in ("input_date", "rain_measurement_date", "target_date"):
        tableau[colonne] = tableau[colonne].dt.strftime("%Y-%m-%d")
    tableau = tableau[list(colonnes)] if set(colonnes) == set(COLONNES_TABLEAU) else tableau
    sortie.parent.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(sortie, index=False)
    return sortie


def _calculer_indicateur(chemin_image: Path, seuil_vv_db: float) -> tuple[float, float]:
    """Calcule s avec le même indicateur que celui exposé par le modèle."""
    with rasterio.open(chemin_image) as image:
        bandes = {nom.casefold(): i for i, nom in enumerate(image.descriptions, start=1) if nom}
        if "vv" not in bandes:
            return float("nan"), 0.0

        indice_vv = bandes["vv"]
        vv = image.read(indice_vv).astype(np.float32)
        valides = image.read_masks(indice_vv) > 0
        if "alpha" in bandes:
            valides &= image.read(bandes["alpha"]) > 0
        valides &= np.isfinite(vv) & (vv > 0)
        # Les rasters RTC stockent VV en puissance linéaire, le seuil est en dB.
        vv_db = np.full(vv.shape, np.nan, dtype=np.float32)
        np.log10(vv, out=vv_db, where=vv > 0)
        vv_db *= 10.0

    indicateur = IndicateurImage(seuil_vv_db)
    s, a = indicateur(
        torch.from_numpy(vv_db.reshape(1, -1)),
        torch.from_numpy(valides.reshape(1, -1)),
    )
    return float(s.item()), float(a.item())


def construire_index(
    config: dict, chemin_racine: str | Path = "."
) -> tuple[Path, Path]:
    """Produit l'index quotidien et le cache compact des indicateurs de scènes."""
    racine = Path(chemin_racine)
    decoupage = config["validation"]["decoupage"]
    table_path = racine / decoupage["chemin_table_entrainement"]
    dossier_images = racine / config["sorties"]["images_satellite_pipeline"]
    manifeste_path = racine / config["sorties"]["manifeste_satellite_pipeline"]
    sortie_index = racine / config["sorties"]["fusion_index"]
    sortie_cache = racine / config["sorties"]["embeddings_b"]
    seuil_vv_db = float(config["fusion"]["seuil_vv_db"])

    tableau = pd.read_csv(table_path)
    dates = pd.to_datetime(tableau["input_date"], errors="raise")
    tableau["input_date"] = dates.dt.strftime("%Y-%m-%d")
    tableau["split"] = attribuer_split(dates, decoupage).to_numpy()

    manifeste = pd.read_csv(manifeste_path)
    colonnes_requises = {"scene_id", "datetime_utc", "file", "serie"}
    manquantes = colonnes_requises - set(manifeste.columns)
    if manquantes:
        raise ValueError(f"Colonnes manquantes dans le manifeste satellite : {sorted(manquantes)}")

    embeddings = []
    for ligne in manifeste.itertuples(index=False):
        date_scene = pd.to_datetime(ligne.datetime_utc, utc=True, errors="raise").date()
        chemin_image = dossier_images / ligne.file
        s, a = _calculer_indicateur(chemin_image, seuil_vv_db)
        embeddings.append(
            {
                "scene_id": str(ligne.scene_id),
                "date": date_scene.isoformat(),
                "s": s,
                "a": a,
                "image_file": chemin_image.relative_to(racine).as_posix(),
                "serie": str(ligne.serie),
                "datetime_utc": str(ligne.datetime_utc),
            }
        )

    if not embeddings:
        raise ValueError(f"Le manifeste satellite ne contient aucune scène : {manifeste_path}")

    sortie_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        sortie_cache,
        scene_id=np.asarray([item["scene_id"] for item in embeddings], dtype=str),
        date=np.asarray([item["date"] for item in embeddings], dtype=str),
        s=np.asarray([item["s"] for item in embeddings], dtype=np.float32),
    )

    scenes = pd.DataFrame(embeddings)
    scenes = scenes[np.isfinite(scenes["s"])].copy()
    scenes["priorite"] = scenes["serie"].map(
        lambda serie: 0 if "draveil" in serie or "ablon" in serie else 1
    )
    scenes = scenes.sort_values(
        ["date", "priorite", "datetime_utc", "image_file"], kind="stable"
    ).drop_duplicates("date", keep="first")
    scenes = scenes.rename(columns={"date": "input_date"})
    scenes = scenes[["input_date", "image_file", "a", "s"]]

    index = tableau.merge(scenes, on="input_date", how="outer", validate="one_to_one")
    splits_index = attribuer_split(
        pd.to_datetime(index["input_date"], errors="raise"), decoupage
    )
    index["split"] = index["split"].fillna(splits_index)
    index["image_file"] = index["image_file"].fillna("")
    index["a"] = index["a"].fillna(0.0).astype(np.float32)
    index["s"] = index["s"].fillna(0.0).astype(np.float32)
    index = index[["input_date", "split", "image_file", "a", "s"]].sort_values(
        "input_date", kind="stable"
    )

    sortie_index.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(sortie_index, index=False)
    return sortie_index, sortie_cache


def run(chemin_config: str | Path) -> tuple[Path, Path]:
    """Lance la construction de l'index et du cache depuis params.yaml."""
    config = charger_config(chemin_config)
    return construire_index(config, Path(chemin_config).resolve().parent.parent)


def run_tableau(chemin_config: str | Path) -> Path:
    """Lance la construction du tableau d'entraînement depuis params.yaml."""
    config = charger_config(chemin_config)
    return construire_tableau(config, Path(chemin_config).resolve().parent.parent)


if __name__ == "__main__":
    import sys

    arguments = sys.argv[1:]
    # Forme historique (un seul argument) = index, pour ne rien casser.
    if len(arguments) == 1:
        commande, chemin_config = "index", arguments[0]
    elif len(arguments) == 2 and arguments[0] in ("index", "tableau"):
        commande, chemin_config = arguments
    else:
        sys.exit(
            "Usage : python -m src.alignment.alignement [index|tableau] <chemin_config>"
        )
    if commande == "tableau":
        print(f"Tableau : {run_tableau(chemin_config)}")
    else:
        index_path, cache_path = run(chemin_config)
        print(f"Index : {index_path}")
        print(f"Cache : {cache_path}")
