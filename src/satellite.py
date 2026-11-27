"""Recherche et préparation automatique des produits Copernicus Sentinel."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests

try:
    from src.config import load_env_file
except ModuleNotFoundError:
    from config import load_env_file


def project_root() -> Path:
    """Retourne la racine du projet."""
    return Path(__file__).resolve().parents[1]


def read_copernicus_credentials() -> tuple[str | None, str | None]:
    """Lit les identifiants Copernicus depuis .env."""
    load_env_file(project_root() / ".env")
    return os.getenv("CDSE_CLIENT_ID"), os.getenv("CDSE_CLIENT_SECRET")


def get_access_token(client_id: str, client_secret: str) -> str:
    """Obtient un jeton OAuth2 auprès du Data Space Copernicus."""
    response = requests.post(
        "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
        "protocol/openid-connect/token",
        data={
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def search_products(
    session: requests.Session,
    token: str,
    start: str,
    end: str,
    latitude: float,
    longitude: float,
    radius_km: float,
    collection: str,
    max_cloud_cover: int,
    limit: int,
) -> list[dict[str, Any]]:
    """Recherche les produits Sentinel autour d'une station."""
    lat_delta = radius_km / 111.0
    lon_delta = radius_km / (111.0 * max(abs(__import__("math").cos(__import__("math").radians(latitude))), 0.1))
    area = (
        f"POLYGON(({longitude - lon_delta} {latitude - lat_delta},"
        f"{longitude + lon_delta} {latitude - lat_delta},"
        f"{longitude + lon_delta} {latitude + lat_delta},"
        f"{longitude - lon_delta} {latitude + lat_delta},"
        f"{longitude - lon_delta} {latitude - lat_delta}))"
    )
    platform = "Sentinel-2" if collection.upper() == "S2" else "Sentinel-1"
    filters = [
        f"Collection/Name eq '{platform}'",
        f"OData.CSC.Intersects(area=geography'SRID=4326;{area}')",
        f"ContentDate/Start gt {start}",
        f"ContentDate/Start lt {end}",
    ]
    if collection.upper() == "S2":
        filters.append(f"Attributes/OData.CSC.DoubleAttribute/any(a:a/Name eq 'cloudCover' and a/Value le {max_cloud_cover})")
    query = " and ".join(filters)
    response = session.get(
        "https://catalogue.dataspace.copernicus.eu/odata/v1/Products",
        params={"$filter": query, "$top": limit, "$orderby": "ContentDate/Start asc"},
        headers={"Authorization": f"Bearer {token}"},
        timeout=60,
    )
    response.raise_for_status()
    return response.json().get("value", [])


def download_product(
    session: requests.Session,
    token: str,
    product: dict[str, Any],
    destination: Path,
) -> Path:
    """Télécharge un produit Copernicus vers data/raw/satellite."""
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"{product['Name']}.zip"
    if output.exists():
        return output
    url = (
        "https://catalogue.dataspace.copernicus.eu/odata/v1/"
        f"Products({product['Id']})/$value"
    )
    with session.get(
        url,
        headers={"Authorization": f"Bearer {token}", "Accept": "*/*"},
        stream=True,
        timeout=120,
    ) as response:
        response.raise_for_status()
        with output.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
    return output


def collect(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Exécute la collecte Satellite si les identifiants sont disponibles."""
    client_id, client_secret = read_copernicus_credentials()
    if not client_id or not client_secret:
        return []
    token = get_access_token(client_id, client_secret)
    session = requests.Session()
    products: list[dict[str, Any]] = []
    raw_dir = project_root() / "data" / "raw" / "satellite"
    for collection in ("S1", "S2"):
        found = search_products(
            session=session,
            token=token,
            start=config["satellite_start"],
            end=config["satellite_end"],
            latitude=config["latitude"],
            longitude=config["longitude"],
            radius_km=config["radius_km"],
            collection=collection,
            max_cloud_cover=config["max_cloud_cover"],
            limit=config["max_products"],
        )
        for product in found:
            download_product(session, token, product, raw_dir)
            products.append(product)
    return products


def main() -> None:
    """Affiche clairement l'état de la collecte lorsque les accès sont absents."""
    client_id, client_secret = read_copernicus_credentials()
    if not client_id or not client_secret:
        raise RuntimeError(
            "CDSE_CLIENT_ID/CDSE_CLIENT_SECRET absents. Ajoutez-les dans .env "
            "pour activer la collecte Copernicus."
        )


if __name__ == "__main__":
    main()
