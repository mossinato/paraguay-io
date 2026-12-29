#!/usr/bin/env python3
"""Export Sentinel-2 true-color JPEG tiles for the Asunción flood window.

Reads a Sentinel-2 L2A true-color COG (TCI) and scene-classification COG (SCL)
from the public AWS ``sentinel-cogs`` bucket, after querying Earth Search.
The default scene is ``S2C_21JVN_20261213_0_L2A`` (2026-12-13). A later
``21JVN`` L2A scene is used only when flood-bbox SCL cloud or shadow is at
most 5 percent.

The published window is the flood bbox
``[-57.75054, -25.400722, -57.483114, -25.179278]``. Tiles are Web Mercator
XYZ JPEGs for zooms 10 through 14. Raw COGs stay out of git. Intermediate
windows are cached under ``data/interim/asuncion-satellite/`` (gitignored).

Writes committed artifacts under ``public/data/asuncion/``:

- ``satellite/{z}/{x}/{y}.jpg``
- ``satellite.meta.json``
- ``manifest.json`` (keeps ``city-boundary``, ``neighborhoods``, and
  ``road-network``)

Dependencies (install once)::

    uv pip install rasterio numpy requests pillow

Reproduce::

    python scripts/export_asuncion_satellite.py
    python scripts/export_asuncion_satellite.py --refresh
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import requests
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from asuncion_manifest import upsert_manifest_layer  # noqa: E402

CACHE_DIR = ROOT / "data" / "interim" / "asuncion-satellite"
OUT_DIR = ROOT / "public" / "data" / "asuncion"
TILE_DIR = OUT_DIR / "satellite"
META_PATH = OUT_DIR / "satellite.meta.json"
MANIFEST_PATH = OUT_DIR / "manifest.json"

# Published December 2026 flood bbox: [west, south, east, north] in EPSG:4326.
FLOOD_BBOX = (-57.75054, -25.400722, -57.483114, -25.179278)
WGS84 = "EPSG:4326"
WEB_MERCATOR = "EPSG:3857"
METRIC_CRS = "EPSG:32721"

MIN_ZOOM = 10
MAX_ZOOM = 14
TILE_SIZE = 256
JPEG_QUALITY = 82
MAX_PACKAGE_BYTES = 10 * 1024 * 1024
MAX_CLOUD_SHADOW_PERCENT = 5.0
# SCL classes counted as cloud or shadow, matching the planning check.
SCL_CLOUD_SHADOW = frozenset({3, 8, 9, 10})
SCL_WATER = 6
SCL_NODATA = 0

DEFAULT_SCENE_ID = "S2C_21JVN_20261213_0_L2A"
DEFAULT_SCENE_DATETIME = "2026-12-13T13:59:30.664000Z"
MGRS_TILE = "21JVN"
LICENSE_NOTICE = "Contains modified Copernicus Sentinel data 2026"

EARTH_SEARCH_ITEM = (
    "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/{scene_id}"
)
EARTH_SEARCH_SEARCH = "https://earth-search.aws.element84.com/v1/search"
COG_BASE = (
    "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/"
    "21/J/VN/{year}/{month:02d}/{scene_id}"
)

SATELLITE_MANIFEST_LAYER = {
    "id": "satellite",
    "label": "Satellite imagery",
    "path": "satellite/{z}/{x}/{y}.jpg",
    "kind": "raster",
    "meta_path": "satellite.meta.json",
}
MANIFEST_LAYER_ORDER = (
    "city-boundary",
    "neighborhoods",
    "road-network",
    "satellite",
)

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.tiff")
os.environ.setdefault("GDAL_HTTP_TIMEOUT", "60")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "4")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def scene_cog_urls(scene_id: str) -> tuple[str, str]:
    # Scene ids look like S2C_21JVN_20261213_0_L2A.
    date_token = scene_id.split("_")[2]
    year = int(date_token[0:4])
    month = int(date_token[4:6])
    base = COG_BASE.format(year=year, month=month, scene_id=scene_id)
    return f"{base}/TCI.tif", f"{base}/SCL.tif"


def item_url(scene_id: str) -> str:
    return EARTH_SEARCH_ITEM.format(scene_id=scene_id)


def fetch_stac_item(scene_id: str) -> dict[str, Any]:
    response = requests.get(item_url(scene_id), timeout=60)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("id") != scene_id:
        raise RuntimeError(f"Earth Search item {scene_id} was not returned.")
    return payload


def search_later_scenes() -> list[dict[str, Any]]:
    """Return 21JVN L2A items acquired after the default scene."""
    features: list[dict[str, Any]] = []
    body: dict[str, Any] = {
        "collections": ["sentinel-2-l2a"],
        "bbox": list(FLOOD_BBOX),
        "datetime": "2026-12-13T14:00:00Z/..",
        "limit": 100,
        "query": {"grid:code": {"eq": "MGRS-21JVN"}},
    }
    next_url: str | None = EARTH_SEARCH_SEARCH
    next_body: dict[str, Any] | None = body
    while next_url:
        if next_body is None:
            response = requests.get(next_url, timeout=60)
        else:
            response = requests.post(next_url, json=next_body, timeout=60)
        response.raise_for_status()
        payload = response.json()
        page = payload.get("features") or []
        if isinstance(page, list):
            features.extend(item for item in page if isinstance(item, dict))
        next_url = None
        next_body = None
        for link in payload.get("links") or []:
            if isinstance(link, dict) and link.get("rel") == "next" and link.get("href"):
                next_url = str(link["href"])
                method = str(link.get("method") or "GET").upper()
                if method == "POST" and isinstance(link.get("body"), dict):
                    next_body = link["body"]
                break
    later = [
        item
        for item in features
        if str(item.get("id") or "") != DEFAULT_SCENE_ID
        and MGRS_TILE in str(item.get("id") or "")
        and str((item.get("properties") or {}).get("datetime") or "") > DEFAULT_SCENE_DATETIME
    ]
    later.sort(key=lambda item: str((item.get("properties") or {}).get("datetime") or ""))
    return later


def read_scl_window(scl_url: str) -> np.ndarray:
    west, south, east, north = FLOOD_BBOX
    with rasterio.open(scl_url) as src:
        bounds = transform_bounds(WGS84, src.crs, west, south, east, north)
        window = window_from_bounds(
            bounds[0],
            bounds[1],
            bounds[2],
            bounds[3],
            transform=src.transform,
        )
        array = src.read(1, window=window, boundless=True, fill_value=SCL_NODATA)
    return np.asarray(array)


def scl_stats(scl: np.ndarray) -> tuple[float, float, float]:
    valid = scl != SCL_NODATA
    valid_count = int(valid.sum())
    if valid_count == 0:
        return 100.0, 0.0, 100.0
    cloud = np.isin(scl, list(SCL_CLOUD_SHADOW)) & valid
    water = (scl == SCL_WATER) & valid
    nodata_percent = 100.0 * float((~valid).sum()) / float(scl.size)
    cloud_percent = 100.0 * float(cloud.sum()) / float(valid_count)
    water_percent = 100.0 * float(water.sum()) / float(valid_count)
    return cloud_percent, water_percent, nodata_percent


def lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    n = 2**zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    x = min(max(x, 0), n - 1)
    y = min(max(y, 0), n - 1)
    return x, y


def tile_range(zoom: int) -> tuple[range, range]:
    west, south, east, north = FLOOD_BBOX
    x_west, y_south = lonlat_to_tile(west, south, zoom)
    x_east, y_north = lonlat_to_tile(east, north, zoom)
    xs = range(min(x_west, x_east), max(x_west, x_east) + 1)
    ys = range(min(y_north, y_south), max(y_north, y_south) + 1)
    return xs, ys


def tile_bounds_mercator(zoom: int, x: int, y: int) -> tuple[float, float, float, float]:
    origin = 20037508.342789244
    n = 2**zoom
    size = (2.0 * origin) / n
    minx = -origin + x * size
    maxx = minx + size
    maxy = origin - y * size
    miny = maxy - size
    return minx, miny, maxx, maxy


def mosaic_shape_and_bounds(
    zoom: int,
) -> tuple[int, int, tuple[float, float, float, float], range, range]:
    xs, ys = tile_range(zoom)
    minx, _, _, maxy = tile_bounds_mercator(zoom, xs.start, ys.start)
    _, miny, maxx, _ = tile_bounds_mercator(zoom, xs.stop - 1, ys.stop - 1)
    width = len(xs) * TILE_SIZE
    height = len(ys) * TILE_SIZE
    return width, height, (minx, miny, maxx, maxy), xs, ys


def published_tile_bounds_wgs84() -> tuple[float, float, float, float]:
    """Return WGS84 bounds covering every published XYZ tile at min zoom."""
    xs, ys = tile_range(MIN_ZOOM)
    west, _south_nw, _east_nw, north = tile_bounds_wgs84(MIN_ZOOM, xs.start, ys.start)
    _west_se, south, east, _north_se = tile_bounds_wgs84(
        MIN_ZOOM, xs.stop - 1, ys.stop - 1
    )
    return west, south, east, north


def tile_bounds_wgs84(zoom: int, x: int, y: int) -> tuple[float, float, float, float]:
    n = 2**zoom
    west = x / n * 360.0 - 180.0
    east = (x + 1) / n * 360.0 - 180.0

    def merc_y_to_lat(tile_y: int) -> float:
        return math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * tile_y / n))))

    north = merc_y_to_lat(y)
    south = merc_y_to_lat(y + 1)
    return west, south, east, north


def read_tci_rgb(tci_url: str) -> tuple[np.ndarray, Any, Any]:
    """Read the true-color window that covers every published XYZ tile."""
    west, south, east, north = published_tile_bounds_wgs84()
    pad = 0.002
    with rasterio.open(tci_url) as src:
        bounds = transform_bounds(
            WGS84,
            src.crs,
            west - pad,
            south - pad,
            east + pad,
            north + pad,
        )
        window = window_from_bounds(
            bounds[0],
            bounds[1],
            bounds[2],
            bounds[3],
            transform=src.transform,
        )
        rgb = src.read([1, 2, 3], window=window, boundless=True, fill_value=0)
        transform = src.window_transform(window)
        crs = src.crs
    return np.asarray(rgb), transform, crs


def reproject_rgb_to_mosaic(
    rgb: np.ndarray,
    src_transform: Any,
    src_crs: Any,
    zoom: int,
) -> tuple[np.ndarray, Any]:
    width, height, bounds, _xs, _ys = mosaic_shape_and_bounds(zoom)
    dst_transform = transform_from_bounds(*bounds, width, height)
    destination = np.zeros((3, height, width), dtype=np.uint8)
    for band in range(3):
        reproject(
            source=rgb[band],
            destination=destination[band],
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=WEB_MERCATOR,
            resampling=Resampling.bilinear,
            src_nodata=0,
            dst_nodata=0,
        )
    return destination, dst_transform


def write_jpeg_tile(path: Path, rgb_tile: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.transpose(rgb_tile, (1, 2, 0)), mode="RGB")
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    path.write_bytes(buffer.getvalue())


def write_tiles(rgb: np.ndarray, src_transform: Any, src_crs: Any) -> int:
    if TILE_DIR.exists():
        shutil.rmtree(TILE_DIR)
    TILE_DIR.mkdir(parents=True, exist_ok=True)
    tile_count = 0
    for zoom in range(MIN_ZOOM, MAX_ZOOM + 1):
        mosaic, _transform = reproject_rgb_to_mosaic(rgb, src_transform, src_crs, zoom)
        xs, ys = tile_range(zoom)
        for row, y in enumerate(ys):
            for col, x in enumerate(xs):
                tile = mosaic[
                    :,
                    row * TILE_SIZE : (row + 1) * TILE_SIZE,
                    col * TILE_SIZE : (col + 1) * TILE_SIZE,
                ]
                write_jpeg_tile(TILE_DIR / str(zoom) / str(x) / f"{y}.jpg", tile)
                tile_count += 1
        print(f"wrote zoom {zoom} tiles", flush=True)
    return tile_count


def package_bytes() -> int:
    total = 0
    if META_PATH.is_file():
        total += META_PATH.stat().st_size
    if TILE_DIR.is_dir():
        for path in TILE_DIR.rglob("*.jpg"):
            total += path.stat().st_size
    return total


def choose_scene() -> dict[str, Any]:
    """Keep 2026-12-13 unless a later clear flood-window scene is verified."""
    default_item = fetch_stac_item(DEFAULT_SCENE_ID)
    chosen = {
        "id": DEFAULT_SCENE_ID,
        "datetime": str(default_item["properties"]["datetime"]),
        "item": default_item,
    }
    later_scenes = search_later_scenes()
    print(
        json.dumps(
            {
                "later_scene_count": len(later_scenes),
                "later_scene_ids": [item.get("id") for item in later_scenes],
            }
        ),
        flush=True,
    )
    for item in later_scenes:
        scene_id = str(item["id"])
        _tci_url, scl_url = scene_cog_urls(scene_id)
        assets = item.get("assets") or {}
        if isinstance(assets.get("scl"), dict) and assets["scl"].get("href"):
            scl_url = str(assets["scl"]["href"])
        cloud_percent, water_percent, _nodata = scl_stats(read_scl_window(scl_url))
        print(
            json.dumps(
                {
                    "candidate": scene_id,
                    "datetime": item["properties"]["datetime"],
                    "flood_bbox_cloud_shadow_percent": round(cloud_percent, 4),
                    "flood_bbox_water_percent": round(water_percent, 4),
                    "tile_cloud_cover": item["properties"].get("eo:cloud_cover"),
                }
            ),
            flush=True,
        )
        if cloud_percent <= MAX_CLOUD_SHADOW_PERCENT:
            chosen = {
                "id": scene_id,
                "datetime": str(item["properties"]["datetime"]),
                "item": item,
            }
    return chosen


def build_manifest(*, updated_at: str) -> dict[str, Any]:
    return upsert_manifest_layer(
        manifest_path=MANIFEST_PATH,
        layer=SATELLITE_MANIFEST_LAYER,
        updated_at=updated_at,
        preferred_order=MANIFEST_LAYER_ORDER,
    )


def export_satellite(*, refresh: bool = False) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    chosen = choose_scene()
    scene_id = str(chosen["id"])
    item = chosen["item"]
    tci_url, scl_url = scene_cog_urls(scene_id)
    assets = item.get("assets") or {}
    if isinstance(assets.get("visual"), dict) and assets["visual"].get("href"):
        tci_url = str(assets["visual"]["href"])
    if isinstance(assets.get("scl"), dict) and assets["scl"].get("href"):
        scl_url = str(assets["scl"]["href"])

    cache_marker = CACHE_DIR / f"{scene_id}.json"
    if refresh and cache_marker.exists():
        cache_marker.unlink()

    scl = read_scl_window(scl_url)
    cloud_percent, water_percent, nodata_percent = scl_stats(scl)
    if scene_id == DEFAULT_SCENE_ID and cloud_percent > MAX_CLOUD_SHADOW_PERCENT:
        raise RuntimeError(
            f"Default scene {scene_id} flood-bbox cloud/shadow is "
            f"{cloud_percent:.4f}%, above {MAX_CLOUD_SHADOW_PERCENT}%."
        )

    rgb, src_transform, src_crs = read_tci_rgb(tci_url)
    tile_count = write_tiles(rgb, src_transform, src_crs)
    cache_marker.write_text(
        json.dumps({"scene_id": scene_id, "exported_at": utc_now_iso()}),
        encoding="utf-8",
    )

    tile_bytes = sum(path.stat().st_size for path in TILE_DIR.rglob("*.jpg"))
    meta = {
        "scene_id": scene_id,
        "acquisition_datetime_utc": str(chosen["datetime"]),
        "earth_search_item_url": item_url(scene_id),
        "tci_url": tci_url,
        "scl_url": scl_url,
        "flood_bbox_scl_cloud_shadow_percent": round(cloud_percent, 4),
        "flood_bbox_scl_water_percent": round(water_percent, 4),
        "flood_bbox_scl_nodata_percent": round(nodata_percent, 4),
        "publication_bounds": list(FLOOD_BBOX),
        "publication_crs": WGS84,
        "tile_crs": WEB_MERCATOR,
        "metric_crs": METRIC_CRS,
        "minzoom": MIN_ZOOM,
        "maxzoom": MAX_ZOOM,
        "tile_size": TILE_SIZE,
        "tile_count": tile_count,
        "jpeg_quality": JPEG_QUALITY,
        "tiles_bytes": tile_bytes,
        "license_notice": LICENSE_NOTICE,
        "source": "Copernicus Sentinel-2 L2A true color",
        "mgrs_tile": MGRS_TILE,
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    total_bytes = package_bytes()
    meta["total_bytes"] = total_bytes
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    # Meta size changed after writing total_bytes; record the final package size.
    total_bytes = package_bytes()
    meta["total_bytes"] = total_bytes
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if total_bytes >= MAX_PACKAGE_BYTES:
        raise RuntimeError(
            f"Published imagery package is {total_bytes} bytes; limit is "
            f"{MAX_PACKAGE_BYTES}."
        )

    manifest = build_manifest(updated_at=utc_now_iso())
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "scene_id": scene_id,
        "acquisition_datetime_utc": chosen["datetime"],
        "tile_count": tile_count,
        "total_bytes": total_bytes,
        "flood_bbox_scl_cloud_shadow_percent": meta["flood_bbox_scl_cloud_shadow_percent"],
        "output": str(TILE_DIR.relative_to(ROOT)),
        "meta": str(META_PATH.relative_to(ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore the interim cache marker and read the scenes again",
    )
    args = parser.parse_args()
    stats = export_satellite(refresh=args.refresh)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
