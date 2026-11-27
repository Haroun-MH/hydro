"""Alignement temporel entre séries hydrométriques et images Satellite."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def build_multimodal_index(
    timeseries: pd.DataFrame,
    station_code: str,
    image_dir: Path,
) -> pd.DataFrame:
    """Construit un index horaire avec une marque explicite d'image absente."""
    timestamps = pd.to_datetime(timeseries["datetime_utc"], utc=True)
    image_paths = {}
    if image_dir.exists():
        for path in sorted(image_dir.glob("*.png")):
            stem = path.stem
            try:
                timestamp = pd.Timestamp(stem, tz="UTC")
            except (ValueError, TypeError):
                continue
            image_paths[timestamp.floor("10min")] = str(path)

    rows = []
    for timestamp in timestamps:
        key = timestamp.floor("10min")
        image_path = image_paths.get(key)
        rows.append(
            {
                "datetime_utc": key.isoformat(),
                "station_code": station_code,
                "image_present": bool(image_path),
                "image_path": image_path or "",
            }
        )
    return pd.DataFrame(rows).drop_duplicates(
        ["datetime_utc", "station_code"],
        keep="last",
    )
