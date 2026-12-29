"""Validate the published Asunción road-network GeoJSON, metadata, and manifest."""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
DATA_DIR = ROOT / "public" / "data" / "asuncion"
GEOJSON_PATH = DATA_DIR / "road-network.geojson"
META_PATH = DATA_DIR / "road-network.meta.json"
MANIFEST_PATH = DATA_DIR / "manifest.json"
CITY_BOUNDARY_GEOJSON = DATA_DIR / "city-boundary.geojson"
NEIGHBORHOODS_GEOJSON = DATA_DIR / "neighborhoods.geojson"

REQUIRED_PROPERTIES = (
    "city_id",
    "name",
    "road_type_code",
    "road_type",
    "surface_code",
    "surface",
    "length_m",
    "department_code",
    "district_code",
    "source",
    "source_layer",
)
EXPECTED_CONSTANT_PROPERTIES = {
    "city_id": "asuncion",
    "department_code": "00",
    "district_code": "00",
    "source": "INE Cartografía Digital 2022",
    "source_layer": "Vías_Asuncion",
}
ALLOWED_ROAD_TYPES = frozenset(
    {
        "Calle Urbana",
        "Pasillo Peatonal",
        "Avenida",
        "Pasillo Vehicular",
        "Ruta Nacional",
        "Ruta Departamental",
        "Vía Férrea",
    }
)
ALLOWED_SURFACES = frozenset(
    {
        "Asfalto",
        "Empedrado",
        "Tierra",
        "Hormigón",
        "Ripio",
        "Vía Férrea",
        "Adoquinado",
    }
)
CHECKED_SOURCE_BBOX = (-57.67073, -25.36757, -57.52492, -25.22606)
BBOX_TOLERANCE_DEG = 0.01
ASUNCION_MIN_LON = -58.0
ASUNCION_MAX_LON = -57.0
ASUNCION_MIN_LAT = -26.0
ASUNCION_MAX_LAT = -25.0
MAX_BYTES = 10 * 1024 * 1024
EXPECTED_FEATURE_COUNT = 14_791
PRINCIPAL_ROAD_FEATURE_COUNT = 412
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


def test_asuncion_road_network_geojson_contract() -> None:
    assert GEOJSON_PATH.is_file(), f"Missing published GeoJSON: {GEOJSON_PATH}"
    size = GEOJSON_PATH.stat().st_size
    assert size < MAX_BYTES, f"Road network file is {size} bytes; limit is {MAX_BYTES}."

    raw = GEOJSON_PATH.read_text(encoding="utf-8")
    assert "NaN" not in raw
    assert "Infinity" not in raw
    payload = json.loads(raw)
    assert payload["type"] == "FeatureCollection"
    features = payload["features"]
    assert isinstance(features, list)
    assert len(features) == EXPECTED_FEATURE_COUNT
    assert len(features) != PRINCIPAL_ROAD_FEATURE_COUNT

    road_types: set[str] = set()
    surfaces: set[str] = set()
    null_names = 0
    all_positions: list[tuple[float, float]] = []

    for feature in features:
        assert feature["type"] == "Feature"
        geometry = feature["geometry"]
        assert geometry["type"] in {"LineString", "MultiLineString"}
        assert geometry["type"] not in {"Point", "MultiPoint", "Polygon", "MultiPolygon"}

        properties = feature["properties"]
        for key in REQUIRED_PROPERTIES:
            assert key in properties, f"Missing required property {key!r}."
        for key, expected in EXPECTED_CONSTANT_PROPERTIES.items():
            assert properties[key] == expected

        name = properties["name"]
        if name is None:
            null_names += 1
        else:
            assert isinstance(name, str) and name.strip(), "Named streets must be non-empty."

        for key in ("road_type_code", "road_type", "surface_code", "surface"):
            assert properties[key] not in (None, ""), f"Required property {key!r} is empty."
        assert properties["road_type"] in ALLOWED_ROAD_TYPES
        assert properties["surface"] in ALLOWED_SURFACES
        road_types.add(str(properties["road_type"]))
        surfaces.add(str(properties["surface"]))

        length_m = properties["length_m"]
        assert isinstance(length_m, (int, float))
        assert math.isfinite(float(length_m))

        positions = _iter_positions(geometry["coordinates"])
        assert len(positions) >= 2, "Street geometry has too few vertices."
        for lon, lat in positions:
            assert math.isfinite(lon) and math.isfinite(lat)
            assert ASUNCION_MIN_LON <= lon <= ASUNCION_MAX_LON
            assert ASUNCION_MIN_LAT <= lat <= ASUNCION_MAX_LAT
            # Publication order is [longitude, latitude], clustered on Asunción.
            assert lon < -50
            assert lat < 0
        all_positions.extend(positions)

    assert null_names > 0, "Published streets must allow null names."
    assert road_types == ALLOWED_ROAD_TYPES
    assert surfaces == ALLOWED_SURFACES
    assert "Calle Urbana" in road_types
    assert "Avenida" in road_types

    lons = [lon for lon, _lat in all_positions]
    lats = [lat for _lon, lat in all_positions]
    bbox = (min(lons), min(lats), max(lons), max(lats))
    for actual, expected in zip(bbox, CHECKED_SOURCE_BBOX, strict=True):
        assert abs(actual - expected) <= BBOX_TOLERANCE_DEG, (
            f"Published bbox {bbox} is not close to the checked source bbox "
            f"{CHECKED_SOURCE_BBOX}."
        )


def test_asuncion_road_network_meta_and_manifest() -> None:
    assert META_PATH.is_file(), f"Missing metadata: {META_PATH}"
    assert MANIFEST_PATH.is_file(), f"Missing manifest: {MANIFEST_PATH}"
    assert CITY_BOUNDARY_GEOJSON.is_file(), f"Missing city boundary: {CITY_BOUNDARY_GEOJSON}"
    assert NEIGHBORHOODS_GEOJSON.is_file(), f"Missing neighborhoods: {NEIGHBORHOODS_GEOJSON}"

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    source_url = str(meta.get("source_url", ""))
    assert "ine.gov.py" in source_url
    assert meta["source_layer"] == "Vías_Asuncion"
    assert meta["publication_crs"] == "EPSG:4326"
    capture_date = str(meta["capture_date"])
    datetime.fromisoformat(capture_date)
    assert meta["feature_count"] == EXPECTED_FEATURE_COUNT
    assert meta["json_encoding"] == "compact"
    assert meta["files"]["road-network.geojson"]["bytes"] == GEOJSON_PATH.stat().st_size
    assert meta["files"]["road-network.geojson"]["bytes"] < MAX_BYTES

    city_boundary = json.loads(CITY_BOUNDARY_GEOJSON.read_text(encoding="utf-8"))
    assert city_boundary["type"] == "FeatureCollection"
    assert len(city_boundary["features"]) == 1
    city_geometry = city_boundary["features"][0]["geometry"]
    assert city_geometry["type"] == "MultiPolygon"
    assert city_boundary["features"][0]["properties"]["source_layer"] == "Distrito_Asuncion"

    neighborhoods = json.loads(NEIGHBORHOODS_GEOJSON.read_text(encoding="utf-8"))
    assert neighborhoods["type"] == "FeatureCollection"
    assert len(neighborhoods["features"]) == 68
    assert neighborhoods["features"][0]["properties"]["source_layer"] == (
        "Barrios Localidades_Asuncion"
    )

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
    assert "neighborhoods" in layer_ids
    assert "road-network" in layer_ids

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
    assert city_layer["path"] == CITY_BOUNDARY_GEOJSON.name
    assert city_layer["meta_path"] == "city-boundary.meta.json"

    neighborhoods_layer = next(layer for layer in layers if layer["id"] == "neighborhoods")
    assert neighborhoods_layer["kind"] == "fill"
    assert neighborhoods_layer["path"] == NEIGHBORHOODS_GEOJSON.name
    assert neighborhoods_layer["meta_path"] == "neighborhoods.meta.json"

    road_layer = next(layer for layer in layers if layer["id"] == "road-network")
    assert road_layer["kind"] == "line"
    assert road_layer["path"] == GEOJSON_PATH.name
    assert road_layer["meta_path"] == META_PATH.name


def test_city_boundary_manifest_rewrite_keeps_road_network(tmp_path: Path) -> None:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    from asuncion_manifest import upsert_manifest_layer

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "region_id": "asuncion",
                "crs": "EPSG:4326",
                "layers": [
                    {
                        "id": "city-boundary",
                        "label": "City boundary",
                        "path": "city-boundary.geojson",
                        "kind": "line",
                        "meta_path": "city-boundary.meta.json",
                    },
                    {
                        "id": "neighborhoods",
                        "label": "Neighborhoods",
                        "path": "neighborhoods.geojson",
                        "kind": "fill",
                        "meta_path": "neighborhoods.meta.json",
                    },
                    {
                        "id": "road-network",
                        "label": "Road network",
                        "path": "road-network.geojson",
                        "kind": "line",
                        "meta_path": "road-network.meta.json",
                    },
                ],
                "updated_at": "2026-12-29T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    rewritten = upsert_manifest_layer(
        manifest_path=manifest_path,
        layer={
            "id": "city-boundary",
            "label": "City boundary",
            "path": "city-boundary.geojson",
            "kind": "line",
            "meta_path": "city-boundary.meta.json",
        },
        updated_at="2026-12-29T01:00:00Z",
        preferred_order=("city-boundary", "neighborhoods", "road-network"),
    )
    assert [layer["id"] for layer in rewritten["layers"]] == [
        "city-boundary",
        "neighborhoods",
        "road-network",
    ]
