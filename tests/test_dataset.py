"""Tests du chargement, de l'alignement et des lots multimodaux sans réseau."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
import yaml
from rasterio.transform import Affine

from src.alignment.alignement import construire_index
from src.data.dataset import (
    COLONNES_A,
    MultimodalDataset,
    calculer_normalisation_train,
    collate_multimodal,
)


def _decoupage():
    return {
        "train": {"debut": "2019-01-01", "fin": "2019-12-31"},
        "validation": {"debut": "2020-01-01", "fin": "2020-12-31"},
        "test": {"debut": "2021-01-01", "fin": "2021-12-31"},
    }


def _creer_dataset(tmp_path: Path, bruit: float = 0.0):
    dates_train = pd.date_range("2019-01-01", periods=16, freq="D")
    dates = [*dates_train, pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01")]
    tableau = pd.DataFrame(
        {
            "input_date": [date.strftime("%Y-%m-%d") for date in dates],
            "ablon_level_today_m": np.arange(18, dtype=float) + 2,
            "upstream_flow_today_m3s": np.arange(18, dtype=float) * 2 + 10,
            "orly_rain_previous_period_mm": np.arange(18, dtype=float) * 0.5,
            "target_ablon_level_m_tomorrow": np.arange(18, dtype=float) + 3,
        }
    )
    index = pd.DataFrame(
        {
            "input_date": tableau["input_date"],
            "split": ["train"] * 16 + ["validation", "test"],
            "image_file": [f"image_{i}.tif" for i in range(16)] + ["", ""],
            "a": [1] * 16 + [0, 0],
            "s": [0.25] * 16 + [0, 0],
        }
    )
    table_path = tmp_path / "training.csv"
    index_path = tmp_path / "index.csv"
    tableau.to_csv(table_path, index=False)
    index.to_csv(index_path, index=False)

    params = {
        "sorties": {"fusion_index": str(index_path)},
        "validation": {"decoupage": _decoupage()},
    }
    params_path = tmp_path / "params.yaml"
    params_path.write_text(yaml.safe_dump(params), encoding="utf-8")
    model_path = tmp_path / "model.yaml"
    model_path.write_text(
        yaml.safe_dump({"entrainement": {"bruit_normalise": bruit}}), encoding="utf-8"
    )
    stats = calculer_normalisation_train(tableau, _decoupage())
    stats_path = tmp_path / "normalization.json"
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    return tableau, index, table_path, index_path, params_path, model_path, stats_path


def test_forme_et_masque_des_echantillons(tmp_path):
    _, _, table_path, index_path, params_path, model_path, stats_path = _creer_dataset(
        tmp_path
    )
    train = MultimodalDataset(
        "train",
        table_path=table_path,
        index_path=index_path,
        params_path=params_path,
        model_config_path=model_path,
        normalization_path=stats_path,
    )

    assert len(train) == 16
    exemple = train[0]
    assert exemple["modalites"]["A"].shape == (3,)
    assert exemple["modalites"]["B"].shape == (1,)
    assert exemple["cible"].shape == (1,)
    assert exemple["masque"]["A"].item() == 1
    assert exemple["masque"]["B"].item() == 1
    assert exemple["date"] == "2019-01-01"
    assert sum(train[i]["masque"]["B"].item() for i in range(len(train))) == 16


def test_normalisation_calculee_uniquement_sur_train(tmp_path):
    tableau, _, table_path, index_path, params_path, model_path, _ = _creer_dataset(
        tmp_path
    )
    tableau.loc[16:, COLONNES_A] = 100000
    stats = calculer_normalisation_train(tableau, _decoupage())
    attendu = tableau.iloc[:16][COLONNES_A].mean().to_numpy()
    assert np.allclose(stats["mean"], attendu)
    assert stats["train_count"] == 16

    stats_path = tmp_path / "normalization.json"
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    index = pd.read_csv(index_path)
    index.loc[index["input_date"] == "2020-01-01", "split"] = "train"
    index.to_csv(index_path, index=False)
    with pytest.raises(ValueError, match="validation.decoupage"):
        MultimodalDataset(
            table_path=table_path,
            index_path=index_path,
            params_path=params_path,
            model_config_path=model_path,
            normalization_path=stats_path,
        )


def test_collate_conserve_les_jours_sans_image(tmp_path):
    _, _, table_path, index_path, params_path, model_path, stats_path = _creer_dataset(
        tmp_path
    )
    dataset = MultimodalDataset(
        table_path=table_path,
        index_path=index_path,
        params_path=params_path,
        model_config_path=model_path,
        normalization_path=stats_path,
    )
    lot = collate_multimodal([dataset[0], dataset[16], dataset[17]])

    assert lot["modalites"]["A"].shape == (3, 3)
    assert lot["modalites"]["B"].shape == (3, 1)
    assert lot["cible"].shape == (3, 1)
    assert lot["masque"]["B"].flatten().tolist() == [1, 0, 0]
    assert lot["modalites"]["B"].flatten().tolist() == [0.25, 0, 0]
    assert lot["date"] == ["2019-01-01", "2020-01-01", "2021-01-01"]


def test_bruit_uniquement_sur_train(tmp_path, monkeypatch):
    _, _, table_path, index_path, params_path, model_path, stats_path = _creer_dataset(
        tmp_path, bruit=0.5
    )
    dataset = MultimodalDataset(
        table_path=table_path,
        index_path=index_path,
        params_path=params_path,
        model_config_path=model_path,
        normalization_path=stats_path,
    )
    appels_bruit = []

    def bruit_constant(valeurs):
        appels_bruit.append(tuple(valeurs.shape))
        return torch.ones_like(valeurs)

    monkeypatch.setattr(torch, "randn_like", bruit_constant)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    tableau = pd.read_csv(table_path)

    train = dataset[0]["modalites"]["A"]
    validation = dataset[16]["modalites"]["A"]
    test = dataset[17]["modalites"]["A"]
    attendu_train = (
        torch.tensor(tableau.loc[0, COLONNES_A].to_numpy(dtype=float), dtype=torch.float32)
        - torch.tensor(stats["mean"], dtype=torch.float32)
    ) / torch.tensor(stats["std"], dtype=torch.float32) + 0.5
    attendu_validation = (
        torch.tensor(tableau.loc[16, COLONNES_A].to_numpy(dtype=float), dtype=torch.float32)
        - torch.tensor(stats["mean"], dtype=torch.float32)
    ) / torch.tensor(stats["std"], dtype=torch.float32)
    attendu_test = (
        torch.tensor(tableau.loc[17, COLONNES_A].to_numpy(dtype=float), dtype=torch.float32)
        - torch.tensor(stats["mean"], dtype=torch.float32)
    ) / torch.tensor(stats["std"], dtype=torch.float32)

    assert torch.allclose(train, attendu_train)
    assert torch.allclose(validation, attendu_validation)
    assert torch.allclose(test, attendu_test)
    assert appels_bruit == [(3,)]


def _ecrire_geotiff(chemin: Path, bandes: list[np.ndarray], noms: list[str]):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        chemin,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=len(bandes),
        dtype="float32",
        nodata=-32768.0,
        transform=Affine(1, 0, 0, 0, -1, 2),
    ) as image:
        for numero, (bande, nom) in enumerate(zip(bandes, noms, strict=True), start=1):
            image.write(bande.astype(np.float32), numero)
            image.set_band_description(numero, nom)


def test_construit_index_et_cache_sans_reseau(tmp_path):
    images = tmp_path / "satellite"
    _ecrire_geotiff(
        images / "vv.tif",
        [np.array([[0.01, 0.1], [-32768, 0.01]]), np.array([[255, 255], [255, 0]])],
        ["vv", "alpha"],
    )
    _ecrire_geotiff(images / "s2.tif", [np.ones((2, 2))], ["B04"])
    _ecrire_geotiff(
        images / "vv_extra.tif",
        [np.array([[0.01, 0.1], [-32768, 0.01]]), np.array([[255, 255], [255, 0]])],
        ["vv", "alpha"],
    )
    table_path = tmp_path / "training.csv"
    pd.DataFrame(
        {
            "input_date": ["2019-01-01", "2020-01-01", "2021-01-01"],
            "ablon_level_today_m": [1, 2, 3],
            "upstream_flow_today_m3s": [10, 20, 30],
            "orly_rain_previous_period_mm": [0, 1, 2],
            "target_ablon_level_m_tomorrow": [2, 3, 4],
        }
    ).to_csv(table_path, index=False)
    manifeste_path = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "scene_id": "S1",
                "datetime_utc": "2019-01-01T10:00:00Z",
                "file": "vv.tif",
                "serie": "sentinel1_ablon",
            },
            {
                "scene_id": "S1_EXTRA",
                "datetime_utc": "2019-01-02T10:00:00Z",
                "file": "vv_extra.tif",
                "serie": "sentinel1_ablon",
            },
            {
                "scene_id": "S2",
                "datetime_utc": "2020-01-01T10:00:00Z",
                "file": "s2.tif",
                "serie": "sentinel2",
            },
        ]
    ).to_csv(manifeste_path, index=False)
    config = {
        "fusion": {"seuil_vv_db": -15.0},
        "sorties": {
            "images_satellite_pipeline": "satellite",
            "manifeste_satellite_pipeline": "manifest.csv",
            "fusion_index": "fusion/index.csv",
            "embeddings_b": "fusion/embeddings_B.npz",
        },
        "validation": {
            "decoupage": {
                **_decoupage(),
                "chemin_table_entrainement": "training.csv",
            }
        },
    }

    index_path, cache_path = construire_index(config, tmp_path)
    index = pd.read_csv(index_path)
    cache = np.load(cache_path)

    assert index.columns.tolist() == ["input_date", "split", "image_file", "a", "s"]
    assert len(index) == 4
    assert index.loc[index.input_date == "2019-01-01", "a"].iloc[0] == 1
    assert index.loc[index.input_date == "2019-01-02", "split"].iloc[0] == "train"
    assert index.loc[index.input_date == "2019-01-01", "s"].iloc[0] == pytest.approx(0.5)
    assert np.isnan(cache["s"][2])
    assert cache["scene_id"].tolist() == ["S1", "S1_EXTRA", "S2"]
