"""Validate the published Asunción Sentinel-2 satellite tiles, metadata, and manifest."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "public" / "data" / "asuncion"
TILE_DIR = DATA_DIR / "satellite"
META_PATH = DATA_DIR / "satellite.meta.json"
MANIFEST_PATH = DATA_DIR / "manifest.json"
FLOOD_GEOJSON = ROOT / "public" / "data" / "flood_2026_12.geojson"
CITY_BOUNDARY_GEOJSON = DATA_DIR / "city-boundary.geojson"
NEIGHBORHOODS_GEOJSON = DATA_DIR / "neighborhoods.geojson"
ROAD_NETWORK_GEOJSON = DATA_DIR / "road-network.geojson"
POPULATION_DEPARTMENTS = ROOT / "public" / "data" / "paraguay" / "population_departments.geojson"
POPULATION_DISTRICTS = ROOT / "public" / "data" / "paraguay" / "population_districts.geojson"

DEFAULT_SCENE_ID = "S2C_21JVN_20261213_0_L2A"
DEFAULT_SCENE_DATE = "2026-12-13"
FLOOD_BBOX = (-57.75054, -25.400722, -57.483114, -25.179278)
ASUNCION_CENTER = (-57.6359, -25.2867)
MIN_ZOOM = 10
MAX_ZOOM = 14
MAX_PACKAGE_BYTES = 10 * 1024 * 1024
MAX_CLOUD_SHADOW_PERCENT = 5.0
LICENSE_NOTICE = "Contains modified Copernicus Sentinel data 2026"
JPEG_MAGIC = b"\xff\xd8\xff"

# Published files that this imagery export must leave unchanged.
UNCHANGED_SHA256 = {
    FLOOD_GEOJSON: "9060badb564906ce0f4e6ef51d8d59d41a4a03b346bafebb1a301a1b3e6f0b84",
    CITY_BOUNDARY_GEOJSON: "ea92ecee37d6aa0a02fae722090d7e444fbe022095a647a13108f64b20ed8cd0",
    DATA_DIR / "city-boundary.meta.json": (
        "5f52801bb85ad55164107f1fd3ea7283c984536fea20e9d74e5b0df358685408"
    ),
    NEIGHBORHOODS_GEOJSON: "e0968bf131e39a45d17eafa2af7e16cd20eaa2a556bfdb2a2d2c8d1fd3332272",
    DATA_DIR / "neighborhoods.meta.json": (
        "4ad0505201a33b0bf398c63201125166e5cc7efc0f7c451b898393af6e327e46"
    ),
    ROAD_NETWORK_GEOJSON: "200eef9c739b60f703db41a3419ee8020524be95cad169da455098fee8914bb6",
    DATA_DIR / "road-network.meta.json": (
        "34a7bf0311a1fd5df7d6a763123b5219828f8eb2974a2a0373cf9b8923fa2d02"
    ),
    POPULATION_DEPARTMENTS: "1063b3d9cfefa1410f5788d75efbb4e375cebf69e8daabe7257d397ba90150f0",
    POPULATION_DISTRICTS: "57dbc01df3cdaa1a3390b069a445470d73d15c896154f4bd09440795c1f30b9b",
    ROOT / "public" / "data" / "paraguay" / "manifest.json": (
        "74a768819fb1c1b36ceaacd03f085efe1a77d2b91bbdd3ff5163f2ecb111584f"
    ),
    ROOT / "public" / "data" / "paraguay" / "population.meta.json": (
        "5ccd735db584ce6684191b4c8204981ff2be9df4b5708d98326e7f6b73e84c80"
    ),
}


def _lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    n = 2**zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def _tile_path(zoom: int, lon: float, lat: float) -> Path:
    x, y = _lonlat_to_tile(lon, lat, zoom)
    return TILE_DIR / str(zoom) / str(x) / f"{y}.jpg"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def test_asuncion_satellite_meta_scene_and_license() -> None:
    assert META_PATH.is_file(), f"Missing satellite metadata: {META_PATH}"
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    scene_id = str(meta["scene_id"])
    acquired = _parse_datetime(str(meta["acquisition_datetime_utc"]))
    cloud = float(meta["flood_bbox_scl_cloud_shadow_percent"])
    assert cloud <= MAX_CLOUD_SHADOW_PERCENT
    if scene_id == DEFAULT_SCENE_ID:
        assert acquired.date().isoformat() == DEFAULT_SCENE_DATE
    else:
        assert acquired.date().isoformat() > DEFAULT_SCENE_DATE
        assert "21JVN" in scene_id
        assert scene_id.endswith("_L2A")
    assert meta["license_notice"] == LICENSE_NOTICE
    assert meta["minzoom"] == MIN_ZOOM
    assert meta["maxzoom"] == MAX_ZOOM
    assert meta["publication_bounds"] == list(FLOOD_BBOX)
    assert "earth-search.aws.element84.com" in str(meta["earth_search_item_url"])
    assert str(meta["tci_url"]).endswith("/TCI.tif")
    assert str(meta["scl_url"]).endswith("/SCL.tif")
    assert float(meta["flood_bbox_scl_water_percent"]) >= 0.0
    assert int(meta["tile_count"]) > 0
    assert int(meta["total_bytes"]) < MAX_PACKAGE_BYTES


def test_asuncion_satellite_tiles_cover_flood_bbox() -> None:
    assert TILE_DIR.is_dir(), f"Missing satellite tiles: {TILE_DIR}"
    zooms_present = {int(path.name) for path in TILE_DIR.iterdir() if path.is_dir()}
    assert set(range(MIN_ZOOM, MAX_ZOOM + 1)) <= zooms_present

    west, south, east, north = FLOOD_BBOX
    coverage_points = (
        (west, south),
        (west, north),
        (east, south),
        (east, north),
        ASUNCION_CENTER,
    )
    jpeg_paths = sorted(TILE_DIR.rglob("*.jpg"))
    assert jpeg_paths, "No JPEG tiles were published."
    for zoom in range(MIN_ZOOM, MAX_ZOOM + 1):
        zoom_tiles = list((TILE_DIR / str(zoom)).rglob("*.jpg"))
        assert zoom_tiles, f"No tiles published for zoom {zoom}."
        for lon, lat in coverage_points:
            tile_path = _tile_path(zoom, lon, lat)
            assert tile_path.is_file(), f"Missing tile covering {(lon, lat)} at z{zoom}: {tile_path}"

    for zoom in (12, 14):
        center_tile = _tile_path(zoom, *ASUNCION_CENTER)
        assert center_tile.is_file(), f"Missing Asunción center tile at zoom {zoom}."

    package_bytes = META_PATH.stat().st_size
    for path in jpeg_paths:
        header = path.read_bytes()[:3]
        assert header == JPEG_MAGIC, f"{path} is not a JPEG."
        package_bytes += path.stat().st_size
    assert package_bytes < MAX_PACKAGE_BYTES

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert int(meta["tile_count"]) == len(jpeg_paths)
    assert int(meta["total_bytes"]) == package_bytes


def test_asuncion_satellite_manifest_keeps_geojson_layers() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    layers = manifest["layers"]
    layer_ids = [layer["id"] for layer in layers]
    assert "city-boundary" in layer_ids
    assert "neighborhoods" in layer_ids
    assert "road-network" in layer_ids
    assert "satellite" in layer_ids

    satellite = next(layer for layer in layers if layer["id"] == "satellite")
    assert satellite["kind"] == "raster"
    assert satellite["path"] == "satellite/{z}/{x}/{y}.jpg"
    assert satellite["meta_path"] == "satellite.meta.json"
    assert satellite["label"] == "Satellite imagery"

    city_layer = next(layer for layer in layers if layer["id"] == "city-boundary")
    neighborhoods_layer = next(layer for layer in layers if layer["id"] == "neighborhoods")
    road_layer = next(layer for layer in layers if layer["id"] == "road-network")
    assert city_layer["path"] == "city-boundary.geojson"
    assert neighborhoods_layer["path"] == "neighborhoods.geojson"
    assert road_layer["path"] == "road-network.geojson"


def test_existing_published_overlays_are_unchanged() -> None:
    for path, expected in UNCHANGED_SHA256.items():
        assert path.is_file(), f"Missing published file: {path}"
        assert _sha256(path) == expected, f"{path} changed during the satellite publication."

    flood = json.loads(FLOOD_GEOJSON.read_text(encoding="utf-8"))
    assert len(flood["features"]) == 611

    city = json.loads(CITY_BOUNDARY_GEOJSON.read_text(encoding="utf-8"))
    assert len(city["features"]) == 1
    assert city["features"][0]["geometry"]["type"] == "MultiPolygon"

    neighborhoods = json.loads(NEIGHBORHOODS_GEOJSON.read_text(encoding="utf-8"))
    assert len(neighborhoods["features"]) == 68

    roads = json.loads(ROAD_NETWORK_GEOJSON.read_text(encoding="utf-8"))
    assert len(roads["features"]) == 14_791

    departments = json.loads(POPULATION_DEPARTMENTS.read_text(encoding="utf-8"))
    districts = json.loads(POPULATION_DISTRICTS.read_text(encoding="utf-8"))
    assert departments["features"]
    assert districts["features"]
