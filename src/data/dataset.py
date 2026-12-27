"""Dataset multimodal basé sur l'index préparé par src.alignment."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import Dataset

from src.alignment.alignement import attribuer_split

RACINE = Path(__file__).resolve().parents[2]
COLONNES_A = [
    "ablon_level_today_m",
    "upstream_flow_today_m3s",
    "orly_rain_previous_period_mm",
]
CIBLE = "target_ablon_level_m_tomorrow"


def calculer_normalisation_train(tableau: pd.DataFrame, decoupage: dict) -> dict:
    """Calcule une seule fois les statistiques de A sur les dates du train."""
    splits = attribuer_split(tableau["input_date"], decoupage)
    train = tableau.loc[splits == "train", COLONNES_A].apply(
        pd.to_numeric, errors="coerce"
    )
    if train.empty or train.isna().any().any():
        raise ValueError("Le train doit contenir des valeurs numériques complètes pour A.")
    moyennes = train.mean()
    ecarts_types = train.std(ddof=0)
    if (ecarts_types <= 0).any() or not np.isfinite(ecarts_types).all():
        raise ValueError("L'écart-type des trois variables de A doit être positif et fini.")
    dates_train = pd.to_datetime(tableau.loc[splits == "train", "input_date"])
    return {
        "features": COLONNES_A,
        "mean": [float(moyennes[colonne]) for colonne in COLONNES_A],
        "std": [float(ecarts_types[colonne]) for colonne in COLONNES_A],
        "train_count": int(len(train)),
        "train_start": str(dates_train.min().date()),
        "train_end": str(dates_train.max().date()),
    }


def _charger_yaml(chemin: Path) -> dict:
    with chemin.open("r", encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


class MultimodalDataset(Dataset):
    """Lit les lignes alignées, sans supprimer les dates où l'image manque."""

    def __init__(
        self,
        split: str | None = None,
        *,
        index_path: str | Path | None = None,
        table_path: str | Path | None = None,
        normalization_path: str | Path | None = None,
        params_path: str | Path | None = None,
        model_config_path: str | Path | None = None,
    ) -> None:
        params_path = Path(params_path or RACINE / "configs" / "params.yaml")
        model_config_path = Path(
            model_config_path or RACINE / "configs" / "model.yaml"
        )
        params = _charger_yaml(params_path)
        sorties = params["sorties"]
        decoupage = params["validation"]["decoupage"]

        self.index_path = Path(
            index_path or RACINE / sorties["fusion_index"]
        )
        self.table_path = Path(
            table_path or RACINE / decoupage["chemin_table_entrainement"]
        )
        normalization_path = Path(
            normalization_path or RACINE / "configs" / "normalization.json"
        )
        model_config = _charger_yaml(model_config_path)
        self.bruit = float(model_config["entrainement"].get("bruit_normalise", 0.0))
        if self.bruit < 0 or not np.isfinite(self.bruit):
            raise ValueError("entrainement.bruit_normalise doit être positif ou nul.")
        self.graine = int(model_config["entrainement"].get("graine", 42))
        # Augmentation inactive tant que definir_epoque n'a pas été appelé :
        # une extraction unique (évaluation, OLS, ...) reste propre, et la
        # boucle d'entraînement re-tire le bruit à chaque époque.
        self.epoque_bruit = None
        self.graine_bruit = self.graine

        with normalization_path.open("r", encoding="utf-8") as fichier:
            normalisation = json.load(fichier)
        if normalisation.get("features") != COLONNES_A:
            raise ValueError("Le fichier de normalisation ne correspond pas aux variables de A.")
        moyenne = np.asarray(normalisation["mean"], dtype=np.float32)
        ecart_type = np.asarray(normalisation["std"], dtype=np.float32)
        if (
            moyenne.shape != (3,)
            or ecart_type.shape != (3,)
            or not np.isfinite(moyenne).all()
            or not np.isfinite(ecart_type).all()
            or (ecart_type <= 0).any()
        ):
            raise ValueError("Statistiques de normalisation invalides dans le fichier versionné.")
        self.moyenne = torch.from_numpy(moyenne)
        self.ecart_type = torch.from_numpy(ecart_type)

        index = pd.read_csv(self.index_path)
        if index["input_date"].duplicated().any():
            raise ValueError("index.csv doit contenir une seule ligne par input_date.")
        attendu = {"input_date", "split", "image_file", "a", "s"}
        if not attendu.issubset(index.columns):
            raise ValueError(f"Colonnes manquantes dans index.csv : {sorted(attendu - set(index))}")

        tableau = pd.read_csv(self.table_path)
        if tableau["input_date"].duplicated().any():
            raise ValueError("Le tableau d'entraînement contient des input_date en double.")
        dates = pd.to_datetime(tableau["input_date"], errors="raise")
        index["input_date"] = pd.to_datetime(index["input_date"], errors="raise").dt.strftime(
            "%Y-%m-%d"
        )
        tableau["input_date"] = dates.dt.strftime("%Y-%m-%d")
        if not set(tableau["input_date"]).issubset(set(index["input_date"])):
            raise ValueError("index.csv doit contenir chaque date du tableau.")
        if not index["split"].isin({"train", "validation", "test"}).all():
            raise ValueError("index.csv contient un split inconnu.")
        splits_index = attribuer_split(
            pd.to_datetime(index["input_date"], errors="raise"), decoupage
        ).to_numpy()
        if not index["split"].eq(splits_index).all():
            raise ValueError("Le split d'index.csv ne respecte pas validation.decoupage.")

        donnees = tableau.merge(
            index, on="input_date", how="left", validate="one_to_one", indicator=True
        )
        if not donnees["_merge"].eq("both").all():
            raise ValueError("index.csv doit contenir chaque date du tableau d'entraînement.")
        donnees = donnees.drop(columns="_merge")
        donnees["a"] = pd.to_numeric(donnees["a"], errors="raise").fillna(0.0)
        donnees["s"] = pd.to_numeric(donnees["s"], errors="raise").fillna(0.0)
        donnees["image_file"] = donnees["image_file"].fillna("")
        if not donnees["a"].isin({0.0, 1.0}).all():
            raise ValueError("Le masque d'image a doit valoir 0 ou 1.")

        if split is not None:
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"Split inconnu : {split}")
            donnees = donnees.loc[donnees["split"] == split]
        self.donnees = donnees.reset_index(drop=True)

    def definir_epoque(self, epoque: int | None, graine: int | None = None):
        """Active le bruit d'augmentation pour une époque (None = propre).

        Le bruit d'un échantillon est seedé par (graine, époque, index) :
        il est re-tiré à chaque époque, mais reste reproductible et
        indépendant de l'ordre de mélange du DataLoader. Seul le split
        train est bruité, jamais validation/test.
        """
        self.epoque_bruit = None if epoque is None else int(epoque)
        if graine is not None:
            self.graine_bruit = int(graine)
        return self

    def __len__(self) -> int:
        return len(self.donnees)

    def __getitem__(self, index: int) -> dict:
        ligne = self.donnees.iloc[index]
        valeurs_a = torch.tensor(
            [float(ligne[colonne]) for colonne in COLONNES_A], dtype=torch.float32
        )
        valeurs_a = (valeurs_a - self.moyenne) / self.ecart_type
        if (
            ligne["split"] == "train"
            and self.bruit > 0
            and self.epoque_bruit is not None
        ):
            generateur = torch.Generator().manual_seed(
                self.graine_bruit * 1000003 + self.epoque_bruit * 10007 + int(index)
            )
            valeurs_a = valeurs_a + (
                torch.randn(valeurs_a.shape, generator=generateur) * self.bruit
            )

        presence_image = float(ligne["a"])
        return {
            "modalites": {
                "A": valeurs_a,
                "B": torch.tensor([float(ligne["s"]) if presence_image else 0.0]),
            },
            "masque": {
                "A": torch.tensor([1.0]),
                "B": torch.tensor([presence_image]),
            },
            "cible": torch.tensor([float(ligne[CIBLE])], dtype=torch.float32),
            "date": str(ligne["input_date"]),
        }


def collate_multimodal(echantillons: list[dict]) -> dict:
    """Empile les tenseurs d'un lot en conservant toutes ses dates."""
    if not echantillons:
        raise ValueError("Impossible de regrouper un lot vide.")
    return {
        "modalites": {
            nom: torch.stack([echantillon["modalites"][nom] for echantillon in echantillons])
            for nom in ("A", "B")
        },
        "masque": {
            nom: torch.stack([echantillon["masque"][nom] for echantillon in echantillons])
            for nom in ("A", "B")
        },
        "cible": torch.stack([echantillon["cible"] for echantillon in echantillons]),
        "date": [echantillon["date"] for echantillon in echantillons],
    }
