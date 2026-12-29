"""Validate the published Asunción city-boundary GeoJSON, metadata, and manifest."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "public" / "data" / "asuncion"
GEOJSON_PATH = DATA_DIR / "city-boundary.geojson"
META_PATH = DATA_DIR / "city-boundary.meta.json"
MANIFEST_PATH = DATA_DIR / "manifest.json"

REQUIRED_PROPERTIES = (
    "city_id",
    "name",
    "department_code",
    "district_code",
    "source",
    "source_layer",
)
EXPECTED_PROPERTIES = {
    "city_id": "asuncion",
    "name": "Asunción",
    "department_code": "00",
    "district_code": "00",
    "source": "INE Cartografía Digital 2022",
    "source_layer": "Distrito_Asuncion",
}
CHECKED_SOURCE_BBOX = (-57.67386, -25.38090, -57.52481, -25.22464)
BBOX_TOLERANCE_DEG = 0.01
ASUNCION_MIN_LON = -58.0
ASUNCION_MAX_LON = -57.0
ASUNCION_MIN_LAT = -26.0
ASUNCION_MAX_LAT = -25.0
MAX_BYTES = 10 * 1024 * 1024
REQUIRED_MANIFEST_KEYS = frozenset({"region_id", "crs", "layers"})
REQUIRED_LAYER_KEYS = frozenset({"id", "path", "kind", "meta_path"})


def _iter_positions(coordinates: Any) -> list[tuple[float, float]]:
    if not coordinates:
        return []
    if isinstance(coordinates[0], (int, float)):
        if len(coordinates) < 2:
            raise AssertionError(f"Position is missing latitude: {coordinates!r}")
        lon = float(coordinates[0])
        lat = float(coordinates[1])
        return [(lon, lat)]
    positions: list[tuple[float, float]] = []
    for part in coordinates:
        positions.extend(_iter_positions(part))
    return positions


def _parse_iso8601(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    return datetime.fromisoformat(normalized)


def test_asuncion_city_boundary_geojson_contract() -> None:
    assert GEOJSON_PATH.is_file(), f"Missing published GeoJSON: {GEOJSON_PATH}"
    size = GEOJSON_PATH.stat().st_size
    assert size < MAX_BYTES, f"City boundary is {size} bytes; limit is {MAX_BYTES}."

    payload = json.loads(GEOJSON_PATH.read_text(encoding="utf-8"))
    assert payload["type"] == "FeatureCollection"
    features = payload["features"]
    assert isinstance(features, list)
    assert len(features) == 1

    feature = features[0]
    assert feature["type"] == "Feature"
    geometry = feature["geometry"]
    assert geometry["type"] in {"Polygon", "MultiPolygon"}
    assert geometry["type"] != "Point"

    properties = feature["properties"]
    for key in REQUIRED_PROPERTIES:
        assert key in properties, f"Missing required property {key!r}."
        assert properties[key] not in (None, ""), f"Required property {key!r} is empty."
    for key, expected in EXPECTED_PROPERTIES.items():
        assert properties[key] == expected

    positions = _iter_positions(geometry["coordinates"])
    assert len(positions) >= 4, "City boundary polygon has too few vertices."

    lons = [lon for lon, _lat in positions]
    lats = [lat for _lon, lat in positions]
    for lon, lat in positions:
        assert math.isfinite(lon) and math.isfinite(lat)
        assert ASUNCION_MIN_LON <= lon <= ASUNCION_MAX_LON
        assert ASUNCION_MIN_LAT <= lat <= ASUNCION_MAX_LAT
        # Publication order is [longitude, latitude], clustered on Asunción.
        assert lon < -50
        assert lat < 0

    bbox = (min(lons), min(lats), max(lons), max(lats))
    for actual, expected in zip(bbox, CHECKED_SOURCE_BBOX, strict=True):
        assert abs(actual - expected) <= BBOX_TOLERANCE_DEG, (
            f"Published bbox {bbox} is not close to the checked source bbox "
            f"{CHECKED_SOURCE_BBOX}."
        )


def test_asuncion_city_boundary_meta_and_manifest() -> None:
    assert META_PATH.is_file(), f"Missing metadata: {META_PATH}"
    assert MANIFEST_PATH.is_file(), f"Missing manifest: {MANIFEST_PATH}"

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    source_url = str(meta.get("source_url", ""))
    assert "ine.gov.py" in source_url
    assert meta["source_layer"] == "Distrito_Asuncion"
    assert meta["publication_crs"] == "EPSG:4326"
    capture_date = str(meta["capture_date"])
    datetime.fromisoformat(capture_date)
    assert meta["feature_count"] == 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert REQUIRED_MANIFEST_KEYS <= manifest.keys()
    assert manifest["region_id"] == "asuncion"
    assert manifest["crs"] == "EPSG:4326"
    if "updated_at" in manifest:
        _parse_iso8601(str(manifest["updated_at"]))

    layers = manifest["layers"]
    assert isinstance(layers, list)
    layer_ids = {layer["id"] for layer in layers}
    assert "city-boundary" in layer_ids

    for layer in layers:
        assert REQUIRED_LAYER_KEYS <= layer.keys()
        meta_path = DATA_DIR / layer["meta_path"]
        assert meta_path.is_file(), f"Meta file not found: {meta_path}"
        if layer.get("kind") == "raster":
            continue
        layer_path = DATA_DIR / layer["path"]
        assert layer_path.is_file(), f"Layer file not found: {layer_path}"

    city_layer = next(layer for layer in layers if layer["id"] == "city-boundary")
    assert city_layer["kind"] == "line"
    assert city_layer["path"] == GEOJSON_PATH.name
    assert city_layer["meta_path"] == META_PATH.name
