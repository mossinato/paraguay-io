#!/usr/bin/env python3
"""Export the December 2026 Asuncion flood mask as simplified GeoJSON.

The mask follows the satellite flood analysis for this event:

- Optical new water: Sentinel-2 MNDWI > 0 on 2026-12-13 and not on 2026-11-13
- Radar new water: Sentinel-1 VV < -16 dB on 2026-12-19 and not on 2026-11-13
- Combined flood mask: union of the two new-water masks

Scenes, bounding box, grid, and thresholds match that analysis. Sentinel-2
windows come from AWS Earth Search. Sentinel-1 RTC windows come from Microsoft
Planetary Computer after SAS signing. Intermediate arrays are cached under
data/interim/ and are not committed.

Usage:
    python scripts/export_flood_geojson.py
    python scripts/export_flood_geojson.py --refresh
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.features import shapes
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import reproject, transform_bounds, transform_geom
from rasterio.windows import Window
from rasterio.windows import from_bounds as window_from_bounds
from scipy.ndimage import binary_opening, label, uniform_filter
from shapely.geometry import mapping, shape
from shapely.validation import make_valid

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "interim" / "flood-satellite"
OUTPUT_PATH = ROOT / "public" / "data" / "flood_2026_12.geojson"

# Asuncion region: [west, south, east, north] in WGS84 degrees.
BBOX = [-57.75, -25.40, -57.45, -25.18]
CRS = "EPSG:32721"
WGS84 = "EPSG:4326"
RES = 10

EARTH_SEARCH = "https://earth-search.aws.element84.com/v1/search"
PC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"

SCENES = {
    "s2_before": {"id": "S2C_21JVN_20261113_0_L2A", "date": "2026-11-13"},
    "s2_after": {"id": "S2C_21JVN_20261213_0_L2A", "date": "2026-12-13"},
    "s1_before": {"date": "2026-11-13", "rel_orbit": 68},
    "s1_after": {"date": "2026-12-19", "rel_orbit": 68},
}

MNDWI_THRESHOLD = 0.0
S1_VV_THRESHOLD_DB = -16.0
SIMPLIFY_TOLERANCE_M = 20.0
MIN_AREA_M2 = 2_000.0

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")

WEST, SOUTH, EAST, NORTH = BBOX
BOUNDS = transform_bounds(WGS84, CRS, WEST, SOUTH, EAST, NORTH)
# Keep the same integer grid size as the satellite analysis script.
WIDTH = int(round((BOUNDS[2] - BOUNDS[0]) / RES))  # noqa: RUF046
HEIGHT = int(round((BOUNDS[3] - BOUNDS[1]) / RES))  # noqa: RUF046
GRID_TF = transform_from_bounds(BOUNDS[0], BOUNDS[1], BOUNDS[2], BOUNDS[3], WIDTH, HEIGHT)


def stac_item(url: str, item_id: str) -> dict:
    response = requests.post(url, json={"ids": [item_id]}, timeout=60)
    response.raise_for_status()
    return response.json()["features"][0]


def read_to_grid(href: str, nearest: bool = False) -> np.ndarray:
    """Read the AOI window from a COG and reproject it onto the common grid."""
    with rasterio.open(href) as src:
        bounds = transform_bounds(CRS, src.crs, BOUNDS[0], BOUNDS[1], BOUNDS[2], BOUNDS[3])
        window = window_from_bounds(
            bounds[0],
            bounds[1],
            bounds[2],
            bounds[3],
            transform=src.transform,
        )
        array = src.read(1, window=window, boundless=True, fill_value=0)
        src_tf = src.window_transform(window)
        out = np.zeros((HEIGHT, WIDTH), array.dtype)
        reproject(
            array,
            out,
            src_transform=src_tf,
            src_crs=src.crs,
            dst_transform=GRID_TF,
            dst_crs=CRS,
            resampling=Resampling.nearest if nearest else Resampling.bilinear,
        )
    return out


def load_sentinel2_bands(key: str, refresh: bool = False) -> dict[str, np.ndarray]:
    cache = CACHE_DIR / f"{key}_mndwi_bands.npz"
    if cache.exists() and not refresh:
        loaded = np.load(cache)
        return {name: loaded[name] for name in loaded.files}

    item = stac_item(EARTH_SEARCH, SCENES[key]["id"])
    assets = item["assets"]
    bands = {
        "green": read_to_grid(assets["green"]["href"]),
        "swir16": read_to_grid(assets["swir16"]["href"]),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, green=bands["green"], swir16=bands["swir16"])
    return bands


def pc_sign(href: str) -> str:
    response = requests.get(PC_SIGN, params={"href": href}, timeout=30)
    response.raise_for_status()
    return response.json()["href"]


def read_s1_vv_window(href: str) -> np.ndarray:
    """Read and reproject one Sentinel-1 VV RTC window onto the common grid."""
    signed = pc_sign(href)
    with rasterio.open(signed) as src:
        bounds = transform_bounds(CRS, src.crs, BOUNDS[0], BOUNDS[1], BOUNDS[2], BOUNDS[3])
        window = window_from_bounds(
            bounds[0],
            bounds[1],
            bounds[2],
            bounds[3],
            transform=src.transform,
        )
        padded = Window(
            window.col_off - 5,  # pyright: ignore[reportCallIssue]
            window.row_off - 5,  # pyright: ignore[reportCallIssue]
            window.width + 10,  # pyright: ignore[reportCallIssue]
            window.height + 10,  # pyright: ignore[reportCallIssue]
        )
        padded = padded.intersection(
            Window(
                0,  # pyright: ignore[reportCallIssue]
                0,  # pyright: ignore[reportCallIssue]
                src.width,  # pyright: ignore[reportCallIssue]
                src.height,  # pyright: ignore[reportCallIssue]
            )
        )
        array = src.read(1, window=padded).astype(np.float32)
        array[(array == src.nodata) | (array <= 0)] = np.nan
        src_tf = src.window_transform(padded)
        src_crs = src.crs
    out = np.full((HEIGHT, WIDTH), np.nan, np.float32)
    reproject(
        array,
        out,
        src_transform=src_tf,
        src_crs=src_crs,
        dst_transform=GRID_TF,
        dst_crs=CRS,
        resampling=Resampling.average,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    return out


def load_sentinel1_vv(key: str, refresh: bool = False) -> np.ndarray:
    cache = CACHE_DIR / f"{key}_vv.npz"
    if cache.exists() and not refresh:
        return np.load(cache)["vv"]

    day = SCENES[key]["date"]
    response = requests.post(
        PC_SEARCH,
        json={
            "collections": ["sentinel-1-rtc"],
            "bbox": BBOX,
            "datetime": f"{day}T00:00:00Z/{day}T23:59:59Z",
            "query": {"sat:relative_orbit": {"eq": SCENES[key]["rel_orbit"]}},
        },
        timeout=60,
    )
    response.raise_for_status()
    items = sorted(response.json()["features"], key=lambda feature: feature["properties"]["datetime"])
    if not items:
        raise RuntimeError(f"No Sentinel-1 RTC items found for {key} on {day}")

    mosaic = np.full((HEIGHT, WIDTH), np.nan, np.float32)
    for item in items:
        window = read_s1_vv_window(item["assets"]["vv"]["href"])
        mosaic = np.where(np.isnan(mosaic), window, mosaic)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, vv=mosaic)
    return mosaic


def mndwi(bands: dict[str, np.ndarray]) -> np.ndarray:
    green = bands["green"].astype(np.float32)
    swir = bands["swir16"].astype(np.float32)
    return (green - swir) / (green + swir + 1e-6)


def lee_db(values: np.ndarray, size: int = 5) -> np.ndarray:
    """Apply a simplified Lee filter and convert linear VV to decibels."""
    valid = np.isfinite(values) & (values > 0)
    filled = np.where(valid, values, 0)
    mean = uniform_filter(filled, size)
    variance = np.maximum(uniform_filter(filled * filled, size) - mean * mean, 0)
    noise = np.var(values[valid]) * 0.25
    weight = np.clip(variance / (variance + noise + 1e-12), 0, 1)
    return 10 * np.log10(np.maximum(mean + weight * (filled - mean), 1e-6))


def clean_mask(mask: np.ndarray) -> np.ndarray:
    return binary_opening(mask, iterations=1)


def flood_mask(
    s2_before: dict[str, np.ndarray],
    s2_after: dict[str, np.ndarray],
    s1_before_vv: np.ndarray,
    s1_after_vv: np.ndarray,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    water_before = clean_mask(mndwi(s2_before) > MNDWI_THRESHOLD)
    water_after = clean_mask(mndwi(s2_after) > MNDWI_THRESHOLD)
    optical_new = water_after & ~water_before

    radar_before = clean_mask(lee_db(s1_before_vv) < S1_VV_THRESHOLD_DB)
    radar_after = clean_mask(lee_db(s1_after_vv) < S1_VV_THRESHOLD_DB)
    radar_new = radar_after & ~radar_before

    combined = optical_new | radar_new
    pixel_km2 = RES * RES / 1e6
    stats: dict[str, float | int | str] = {
        "optical_new_water_km2": round(float(optical_new.sum()) * pixel_km2, 2),
        "radar_new_water_km2": round(float(radar_new.sum()) * pixel_km2, 2),
        "combined_new_water_km2": round(float(combined.sum()) * pixel_km2, 2),
    }
    return combined, stats


def polygonize_mask(mask: np.ndarray) -> list[dict]:
    labeled_result = label(mask)
    labeled = np.asarray(labeled_result[0] if isinstance(labeled_result, tuple) else labeled_result)
    features: list[dict] = []
    for geom, value in shapes(
        labeled.astype(np.int32),
        mask=mask,
        transform=GRID_TF,
        connectivity=8,
    ):
        if int(value) == 0:
            continue
        polygon = shape(geom)
        if not polygon.is_valid:
            polygon = make_valid(polygon)
        if polygon.is_empty:
            continue
        simplified = polygon.simplify(SIMPLIFY_TOLERANCE_M, preserve_topology=True)
        if simplified.is_empty or simplified.area < MIN_AREA_M2:
            continue
        wgs84 = transform_geom(CRS, WGS84, mapping(simplified), precision=6)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "source": "optical_or_radar_new_water",
                    "area_m2": round(float(simplified.area), 1),
                },
                "geometry": wgs84,
            }
        )
    features.sort(key=lambda feature: feature["properties"]["area_m2"], reverse=True)
    return features


def export_geojson(refresh: bool = False) -> dict[str, float | int | str]:
    s2_before = load_sentinel2_bands("s2_before", refresh)
    s2_after = load_sentinel2_bands("s2_after", refresh)
    s1_before = load_sentinel1_vv("s1_before", refresh)
    s1_after = load_sentinel1_vv("s1_after", refresh)

    mask, stats = flood_mask(s2_before, s2_after, s1_before, s1_after)
    features = polygonize_mask(mask)
    collection = {
        "type": "FeatureCollection",
        "name": "flood_2026_12",
        "crs": {"type": "name", "properties": {"name": "EPSG:4326"}},
        "features": features,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(collection, separators=(",", ":")))
    stats.update(
        {
            "feature_count": len(features),
            "output": str(OUTPUT_PATH.relative_to(ROOT)),
            "bytes": OUTPUT_PATH.stat().st_size,
        }
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore cached arrays under data/interim/flood-satellite and read the scenes again",
    )
    args = parser.parse_args()
    stats = export_geojson(refresh=args.refresh)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
