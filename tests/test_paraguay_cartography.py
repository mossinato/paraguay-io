"""Validate the published national INE boundaries, blocks, and main roads."""

from __future__ import annotations

import json
import sys
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from vector_tiles import (  # noqa: E402
    features_by_id,
    iter_tile_features,
    read_header,
    read_metadata,
    tile_sizes,
)

DATA_DIR = ROOT / "public" / "data"
CARTOGRAPHY_DIR = DATA_DIR / "paraguay" / "cartography"
META = json.loads((CARTOGRAPHY_DIR / "cartography.meta.json").read_text(encoding="utf-8"))

SOURCE_COUNTS = {
    "ine-districts": 263,
    "ine-barrios": 7_994,
    "ine-census-blocks": 106_535,
    "ine-main-roads": 17_529,
    "ine-district-cities": 263,
}
ASUNCION_COUNTS = {
    "ine-districts": 1,
    "ine-barrios": 68,
    "ine-census-blocks": 6_095,
    "ine-main-roads": 412,
}
TILE_LAYER_IDS = tuple(ASUNCION_COUNTS)
MAX_TOTAL_BYTES = 40 * 1024 * 1024
MAX_TILE_BYTES = 500 * 1024
COUNT_WORDS = ("population", "poblacion", "dwelling", "vivienda", "household", "hogar", "density")


@cache
def published(layer_id: str) -> dict[int, dict[str, Any]]:
    """Return properties by feature id at the most detailed zoom."""
    layer = META["layers"][layer_id]
    return features_by_id(CARTOGRAPHY_DIR / layer["path"], layer["max_zoom"], layer["tile_layer"])


def undrawn(layer_id: str) -> list[dict[str, Any]]:
    return META["layers"][layer_id]["undrawn_features"]


@pytest.mark.parametrize("layer_id", TILE_LAYER_IDS)
def test_every_source_feature_is_drawn_or_listed(layer_id: str) -> None:
    layer = META["layers"][layer_id]
    drawn = set(published(layer_id))
    missing = {item["id"] for item in undrawn(layer_id)}

    assert not drawn & missing
    assert drawn | missing == set(range(1, SOURCE_COUNTS[layer_id] + 1))
    assert layer["source_feature_count"] == SOURCE_COUNTS[layer_id]
    assert layer["drawn_feature_count"] == len(drawn)


def test_only_slivers_and_empty_source_rows_are_undrawn() -> None:
    assert undrawn("ine-districts") == []
    assert undrawn("ine-barrios") == []
    for item in undrawn("ine-census-blocks"):
        assert item["reason"] in {"no_shape_in_source", "smaller_than_tile_grid"}
        assert (item["area_m2"] or 0) < 1
    for item in undrawn("ine-main-roads"):
        assert item["length_m"] < 2


def test_codes_are_official_strings() -> None:
    districts = {row["clave_dist"] for row in published("ine-districts").values()}
    barrios = {row["clave_bar"] for row in published("ine-barrios").values()}
    assert len(districts) == 263
    assert len(barrios) == 7_994

    for layer_id in TILE_LAYER_IDS:
        for row in published(layer_id).values():
            assert row["clave_dist"] == row["department_code"] + row["district_code"]
            assert row["clave_dist"] in districts
    for row in published("ine-barrios").values():
        assert row["clave_bar"] == (
            row["clave_dist"] + row["area_code"] + row["neighborhood_code"]
        )
        assert row["name"]
    # INE skips numbers in the Chaco, so these codes catch row-order numbering.
    names = {row["clave_dist"]: row["name"] for row in published("ine-districts").values()}
    assert names["1504"] == "VILLA HAYES"
    assert names["1604"] == "FILADELFIA"
    assert {"1501", "1601", "1603", "1703"}.isdisjoint(names)


def test_every_block_joins_a_barrio() -> None:
    barrios = {row["clave_bar"] for row in published("ine-barrios").values()}
    for row in published("ine-census-blocks").values():
        assert row["clave_bar"] in barrios
        assert row["clave_manz"].startswith(row["clave_dist"])


def test_repeated_block_codes_match_the_documented_source_problem() -> None:
    codes = Counter(row["clave_manz"] for row in published("ine-census-blocks").values())
    codes.update(item["clave_manz"] for item in undrawn("ine-census-blocks"))
    repeated = {code: count for code, count in codes.items() if count > 1}
    documented = META["layers"]["ine-census-blocks"]["repeated_codes"]

    assert len(codes) == META["layers"]["ine-census-blocks"]["unique_codes"] == 106_154
    assert len(repeated) == documented["codes"] == 352
    assert sum(repeated.values()) == documented["features"] == 733


def test_blocks_outside_their_barrio_are_documented() -> None:
    documented = META["layers"]["ine-census-blocks"]["blocks_outside_their_barrio"]
    pairs = {(item["clave_bar"], item["located_in"]): item["features"] for item in documented["pairs"]}
    barrios = {row["clave_bar"] for row in published("ine-barrios").values()}

    assert documented["features"] == sum(pairs.values()) == 546
    assert documented["in_another_district"] == sum(
        count for (code, location), count in pairs.items() if code[:4] != location[:4]
    )
    assert all(code != location and {code, location} <= barrios for code, location in pairs)
    # The two largest groups of the source problem.
    assert pairs["10011001", "10011049"] == 254
    assert pairs["01031005", "13031005"] + pairs["01031007", "13031007"] == 95


def test_blocks_carry_no_census_counts() -> None:
    allowed = {"department_code", "district_code", "clave_dist", "clave_bar", "clave_manz"}
    for row in published("ine-census-blocks").values():
        assert set(row) == allowed
    for layer_id in TILE_LAYER_IDS:
        properties = {key for row in published(layer_id).values() for key in row}
        assert not [key for key in properties if any(word in key for word in COUNT_WORDS)]


def test_main_roads_share_the_asuncion_road_properties() -> None:
    path = DATA_DIR / "asuncion" / "road-network.geojson"
    streets = [item["properties"] for item in json.loads(path.read_text("utf-8"))["features"]]
    surfaces = {row["surface_code"]: row["surface"] for row in streets}
    types = {row["road_type_code"]: row["road_type"] for row in streets}

    roads = published("ine-main-roads").values()
    mismatches = 0
    assert {row["road_type"] for row in roads} == {"Ruta Nacional", "Ruta Departamental"}
    for row in roads:
        assert row["surface"] in surfaces.values()
        mismatches += surfaces[row["surface_code"]] != row["surface"]
        assert types[row["road_type_code"]] == row["road_type"]
        assert row["length_m"] > 0
    assert mismatches == META["layers"]["ine-main-roads"]["surface_code_label_mismatches"] == 4


@pytest.mark.parametrize("layer_id", TILE_LAYER_IDS)
def test_asuncion_counts_match_the_city_package(layer_id: str) -> None:
    code_key = "clave_manz" if layer_id == "ine-census-blocks" else "clave_dist"
    rows = [*published(layer_id).values(), *undrawn(layer_id)]
    in_asuncion = [row for row in rows if row[code_key].startswith("0000")]
    assert len(in_asuncion) == ASUNCION_COUNTS[layer_id]


def test_asuncion_barrios_match_the_published_neighborhoods() -> None:
    path = DATA_DIR / "asuncion" / "neighborhoods.geojson"
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    city = {item["properties"]["clave_bar"]: item["properties"]["name"] for item in features}
    national = {
        row["clave_bar"]: row["name"]
        for row in published("ine-barrios").values()
        if row["clave_dist"] == "0000"
    }
    assert national == city


def test_every_barrio_has_one_label_point() -> None:
    layer = META["layers"]["ine-barrios"]
    path = CARTOGRAPHY_DIR / layer["path"]
    labels = features_by_id(path, layer["max_zoom"], "barrio_labels")
    barrios = published("ine-barrios")
    assert labels.keys() == barrios.keys()
    for feature_id, label in labels.items():
        assert label["clave_bar"] == barrios[feature_id]["clave_bar"]
        assert label["name"] == barrios[feature_id]["name"]


@pytest.mark.parametrize("layer_id", TILE_LAYER_IDS)
def test_tile_geometry_is_valid(layer_id: str) -> None:
    layer = META["layers"][layer_id]
    expected = "LineString" if layer_id == "ine-main-roads" else "Polygon"
    invalid = 0
    for name, feature in iter_tile_features(CARTOGRAPHY_DIR / layer["path"], layer["max_zoom"]):
        if name != layer["tile_layer"]:
            continue
        geometry = shape(feature["geometry"])
        assert geometry.geom_type.endswith(expected)
        assert not geometry.is_empty
        invalid += not geometry.is_valid
    assert invalid == 0


@pytest.mark.parametrize("layer_id", TILE_LAYER_IDS)
def test_tiles_are_small_and_cover_the_expected_area(layer_id: str) -> None:
    layer = META["layers"][layer_id]
    path = CARTOGRAPHY_DIR / layer["path"]
    header = read_header(path)
    assert path.stat().st_size == layer["bytes"]
    assert (header["min_zoom"], header["max_zoom"]) == (layer["min_zoom"], layer["max_zoom"])
    assert max(max(sizes) for sizes in tile_sizes(path).values()) <= MAX_TILE_BYTES

    assert -63 <= header["min_lon_e7"] / 1e7 < header["max_lon_e7"] / 1e7 <= -54
    assert -28 <= header["min_lat_e7"] / 1e7 < header["max_lat_e7"] / 1e7 <= -19
    vector_layers = {item["id"] for item in read_metadata(path)["vector_layers"]}
    assert layer["tile_layer"] in vector_layers


def test_barrio_index_matches_the_tiles() -> None:
    layer = META["layers"]["ine-barrios"]
    path = CARTOGRAPHY_DIR / layer["index"]["path"]
    index = json.loads(path.read_text(encoding="utf-8"))
    tiles = index["tiles"]
    assert path.stat().st_size == layer["index"]["bytes"] < 1024 * 1024
    assert tiles["url"] == f"/data/paraguay/cartography/{layer['path']}"
    assert tiles["source_layer"] == layer["tile_layer"]

    fields = ("clave_bar", "name", "clave_dist")
    indexed = {tuple(area[field] for field in fields) for area in index["areas"]}
    drawn = {tuple(row[field] for field in fields) for row in published("ine-barrios").values()}
    assert index["area_count"] == len(index["areas"]) == SOURCE_COUNTS["ine-barrios"]
    assert indexed == drawn
    assert index["district_names"] == {
        row["clave_dist"]: row["name"] for row in published("ine-districts").values()
    }

    west, south, east, north = index["bounds"]
    for area in index["areas"]:
        assert west <= area["bounds"][0] < area["bounds"][2] <= east
        assert south <= area["bounds"][1] < area["bounds"][3] <= north

    neighborhoods = json.loads(
        (DATA_DIR / "asuncion" / "neighborhoods.geojson").read_text(encoding="utf-8")
    )
    bounds = {area["clave_bar"]: area["bounds"] for area in index["areas"]}
    for item in neighborhoods["features"]:
        expected = shape(item["geometry"]).bounds
        assert bounds[item["properties"]["clave_bar"]] == pytest.approx(expected, abs=2e-5)


def test_district_cities() -> None:
    path = CARTOGRAPHY_DIR / "district-cities.geojson"
    payload = json.loads(path.read_text(encoding="utf-8"))
    codes = [item["properties"]["clave_dist"] for item in payload["features"]]
    assert len(codes) == SOURCE_COUNTS["ine-district-cities"]
    assert set(codes) == {row["clave_dist"] for row in published("ine-districts").values()}
    for item in payload["features"]:
        lon, lat = item["geometry"]["coordinates"]
        assert item["geometry"]["type"] == "Point"
        assert -63 < lon < -54 and -28 < lat < -19


def test_metadata_and_manifest() -> None:
    assert META["source_crs"] == "EPSG:4674"
    assert META["publication_crs"] == "EPSG:4326"
    assert META["year"] == 2022
    assert META["source_url"].startswith("https://www.ine.gov.py/")
    assert META["total_bytes"] == sum(layer["bytes"] for layer in META["layers"].values())
    assert META["total_bytes"] < MAX_TOTAL_BYTES

    manifest_path = DATA_DIR / "paraguay" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = {layer["id"]: layer for layer in manifest["layers"]}
    assert {"population-departments", "population-districts"} <= entries.keys()
    for layer_id, layer in META["layers"].items():
        assert entries[layer_id]["path"] == f"cartography/{layer['path']}"
