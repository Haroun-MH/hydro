"""Contrôles qualité minimaux pour les sorties du pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image


def validate_timeseries(data: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Vérifie le schéma, la fréquence et les valeurs manquantes."""
    required = {
        "station_code",
        "datetime_utc",
        "H_m",
        "Q_m3_s",
        "H_m_missing",
        "Q_m3_s_missing",
    }
    missing_columns = sorted(required.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Colonnes manquantes: {missing_columns}")
    timestamps = pd.to_datetime(data["datetime_utc"], utc=True)
    if timestamps.duplicated().any():
        raise ValueError("Des timestamps dupliqués sont présents.")
    if len(timestamps) > 1:
        expected = pd.Timedelta(config["resample_frequency"])
        if not (timestamps.diff().dropna() == expected).all():
            raise ValueError("La fréquence de la série n'est pas régulière.")
    if (data[["H_m", "Q_m3_s"]].dropna() < 0).any().any():
        raise ValueError("Une valeur hydrométrique négative est présente.")
    return {
        "rows": int(len(data)),
        "missing_rate": {
            column: float(data[column].mean())
            for column in ("H_m_missing", "Q_m3_s_missing")
        },
        "start": timestamps.min().isoformat(),
        "end": timestamps.max().isoformat(),
    }


def validate_images(image_dir: Path, size: tuple[int, int]) -> dict[str, Any]:
    """Vérifie les dimensions et le nombre d'images préparées."""
    files = sorted(image_dir.glob("*.png")) if image_dir.exists() else []
    for path in files:
        with Image.open(path) as image:
            if image.size != size:
                raise ValueError(f"Dimensions invalides pour {path}: {image.size}")
    return {"images": len(files), "size": list(size)}


def validate_multimodal_index(
    index: pd.DataFrame,
    timeseries: pd.DataFrame,
) -> dict[str, Any]:
    """Vérifie les clés et l'alignement d'un index hydrométrie/satellite."""
    required_index = {
        "datetime_utc",
        "station_code",
        "image_present",
        "image_path",
    }
    missing = sorted(required_index.difference(index.columns))
    if missing:
        raise ValueError(f"Colonnes d'index multimodal manquantes: {missing}")

    index_times = pd.to_datetime(index["datetime_utc"], utc=True)
    series_times = pd.to_datetime(timeseries["datetime_utc"], utc=True)
    unknown_keys = set(index_times).difference(set(series_times))
    if unknown_keys:
        raise ValueError("L'index contient des horodatages absents de la série hydrométrique.")
    duplicate_keys = index.duplicated(["datetime_utc", "station_code"]).sum()
    if duplicate_keys:
        raise ValueError("Des clés station/horodatage sont dupliquées dans l'index.")
    return {
        "rows": int(len(index)),
        "image_present_rate": float(index["image_present"].mean()),
        "unknown_timestamps": int(len(unknown_keys)),
    }


def validate_chronological_split(
    timestamps: pd.Series,
    train_end: str,
    validation_end: str,
) -> dict[str, Any]:
    """Contrôle les frontières d'un découpage chronologique sans chevauchement."""
    values = pd.to_datetime(timestamps, utc=True)
    train_limit = pd.Timestamp(train_end, tz="UTC")
    validation_limit = pd.Timestamp(validation_end, tz="UTC")
    if values.min() >= train_limit or train_limit >= validation_limit:
        raise ValueError("Les frontières temporelles du découpage sont invalides.")
    overlap = set(values[values < train_limit]).intersection(
        set(values[(values >= train_limit) & (values < validation_limit)])
    )
    overlap.update(
        set(values[values < validation_limit]).intersection(
            set(values[values >= validation_limit])
        )
    )
    if overlap:
        raise ValueError("Un chevauchement est présent entre les ensembles.")
    return {
        "train_end": train_limit.isoformat(),
        "validation_end": validation_limit.isoformat(),
        "rows": int(len(values)),
    }


def write_quality_report(report: dict[str, Any], output: Path) -> None:
    """Écrit les statistiques de qualité en JSON."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
