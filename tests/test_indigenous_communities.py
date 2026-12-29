"""Validate the indigenous community outlines."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from vector_tiles import features_by_id, iter_tile_features, read_header, tile_sizes  # noqa: E402

REGION_DIR = ROOT / "public" / "data" / "paraguay"
CARTOGRAPHY_DIR = REGION_DIR / "cartography"
META = json.loads(
    (CARTOGRAPHY_DIR / "indigenous-communities.meta.json").read_text(encoding="utf-8")
)
LAYER = META["layer"]
TILES = CARTOGRAPHY_DIR / LAYER["path"]
COMMUNITIES = features_by_id(TILES, LAYER["max_zoom"], LAYER["tile_layer"])
LABELS = features_by_id(TILES, LAYER["max_zoom"], "indigenous_community_labels")
SOURCE_COUNT = 782


def test_every_source_row_is_drawn_or_listed() -> None:
    missing = {item["id"] for item in LAYER["undrawn_features"]}
    assert not COMMUNITIES.keys() & missing
    assert COMMUNITIES.keys() | missing == set(range(1, SOURCE_COUNT + 1))
    assert LAYER["source_feature_count"] == SOURCE_COUNT
    assert LAYER["drawn_feature_count"] == len(COMMUNITIES)
    assert all(item["area_m2"] < 1 for item in LAYER["undrawn_features"])


def test_only_names_and_codes_are_published() -> None:
    allowed = {
        "department_code",
        "district_code",
        "clave_dist",
        "clave_bar",
        "area_code",
        "neighborhood_code",
        "name",
        "district_name",
        "department_name",
    }
    assert all(set(row) == allowed for row in COMMUNITIES.values())
    assert all(set(row) == {"clave_bar", "name"} for row in LABELS.values())


def test_codes_match_the_national_layers() -> None:
    index = json.loads((CARTOGRAPHY_DIR / "barrios.index.json").read_text(encoding="utf-8"))
    barrios = {area["clave_bar"] for area in index["areas"]}
    codes = Counter(row["clave_bar"] for row in COMMUNITIES.values())
    codes.update(item["clave_bar"] for item in LAYER["undrawn_features"])

    for row in COMMUNITIES.values():
        assert row["clave_dist"] == row["department_code"] + row["district_code"]
        assert row["clave_dist"] in index["district_names"]
        assert row["clave_bar"] == (
            row["clave_dist"] + row["area_code"] + row["neighborhood_code"]
        )
        assert row["name"]
    assert len(codes) == LAYER["unique_codes"] == 777
    assert {code: n for code, n in codes.items() if n > 1} == LAYER["repeated_codes"]
    assert sorted(codes.keys() - barrios) == LAYER["codes_not_in_barrio_layer"]
    assert len(LAYER["codes_not_in_barrio_layer"]) == 5


def test_each_visible_outline_has_one_label() -> None:
    # 782 rows, less one exact copy and two slivers.
    assert len(LABELS) == 779
    assert all(COMMUNITIES[key]["name"] == row["name"] for key, row in LABELS.items())


def test_tiles_are_valid_and_small() -> None:
    for name, feature in iter_tile_features(TILES, LAYER["max_zoom"]):
        geometry = shape(feature["geometry"])
        assert geometry.is_valid and not geometry.is_empty
        if name == LAYER["tile_layer"]:
            assert geometry.geom_type in {"Polygon", "MultiPolygon"}
    header = read_header(TILES)
    assert (header["min_zoom"], header["max_zoom"]) == (LAYER["min_zoom"], LAYER["max_zoom"])
    assert -63 <= header["min_lon_e7"] / 1e7 < header["max_lon_e7"] / 1e7 <= -54
    assert -28 <= header["min_lat_e7"] / 1e7 < header["max_lat_e7"] / 1e7 <= -19
    assert TILES.stat().st_size == LAYER["bytes"] < 2 * 1024 * 1024
    assert max(max(sizes) for sizes in tile_sizes(TILES).values()) < 100 * 1024


def test_terms_and_manifest() -> None:
    assert META["year"] == 2022
    assert "no tienen alcance legal" in META["use_note"]
    assert "exclusivo para fines estadísticos" in META["use_note"]
    manifest = json.loads((REGION_DIR / "manifest.json").read_text(encoding="utf-8"))
    entries = {layer["id"]: layer for layer in manifest["layers"]}
    assert entries["ine-indigenous-communities"]["path"] == f"cartography/{LAYER['path']}"
    assert len(entries) == len(manifest["layers"]) == 8
