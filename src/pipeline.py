"""Orchestrateur unique du pipeline DataOps."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml

from src.config import load_env_file
from src.timeseries import fetch_recent_observations, make_session, prepare_timeseries
from src.validation import validate_timeseries, write_quality_report
from src.alignment import build_multimodal_index
from src.satellite import collect


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config() -> dict[str, Any]:
    with (project_root() / "configs" / "params.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def run_timeseries(config: dict[str, Any]) -> dict[str, Any]:
    session = make_session()
    raw = fetch_recent_observations(
        session,
        config["station_code"],
        config["days"],
        page_size=config["page_size"],
        max_pages=config["max_pages"],
    )
    clean = prepare_timeseries(
        raw,
        config["station_code"],
        frequency=config["resample_frequency"],
        interpolation_limit=config["interpolation_limit"],
    )
    output = project_root() / config["paths"]["timeseries_clean"]
    output.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    report = validate_timeseries(clean, config)

    image_dir = root = project_root() / config["paths"]["image_dir"]
    image_dir.mkdir(parents=True, exist_ok=True)
    index = build_multimodal_index(
        clean,
        config["station_code"],
        image_dir,
    )
    index_output = project_root() / config["paths"]["index"]
    index_output.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(index_output, index=False)
    report["index_rows"] = int(len(index))
    report["image_present_rate"] = (
        float(index["image_present"].mean()) if len(index) else 0.0
    )
    return report


def main() -> None:
    root = project_root()
    config = load_config()
    load_env_file(root / ".env")
    config["station_code"] = __import__("os").getenv(
        "HYDRO_STATION_CODE", config["station_code"]
    )
    if __import__("os").getenv("HYDRO_DAYS"):
        config["days"] = int(__import__("os").getenv("HYDRO_DAYS"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    logging.info("Démarrage du pipeline DataOps pour la station %s", config["station_code"])
    report = {"timeseries": run_timeseries(config)}
    satellite_config = {
        **config,
        "satellite_start": report["timeseries"]["start"],
        "satellite_end": report["timeseries"]["end"],
    }
    try:
        satellite_products = collect(satellite_config)
    except Exception as exc:
        logging.warning("Collecte Satellite non disponible: %s", exc)
        satellite_products = []
    report["satellite"] = {
        "products": len(satellite_products),
        "status": "collected" if satellite_products else "skipped_no_credentials_or_products",
    }
    write_quality_report(report, root / config["paths"]["quality_report"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
