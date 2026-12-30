"""Check the 2012 health, school, and police points."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from district_codes import DistrictCodes  # noqa: E402
from later_districts import LaterDistricts  # noqa: E402
from shapely.geometry import Point, box  # noqa: E402
from vector_tiles import features_by_id, tile_sizes  # noqa: E402

CARTOGRAPHY_DIR = ROOT / "public" / "data" / "paraguay" / "cartography"
MANIFEST = CARTOGRAPHY_DIR.parent / "manifest.json"
META = json.loads((CARTOGRAPHY_DIR / "public-facilities-2012.meta.json").read_text("utf-8"))
# Rows in INE's file, and points published.
COUNTS = {
    "ine-health-2012": (1_629, 1_618),
    "ine-schools-2012": (9_117, 9_079),
    "ine-police-2012": (1_082, 1_080),
}
PATHS = {
    layer["id"]: MANIFEST.parent / layer["path"]
    for layer in json.loads(MANIFEST.read_text(encoding="utf-8"))["layers"]
    if layer["id"] in COUNTS
}
LABELS = DistrictCodes.load().labels
LOST = "\N{REPLACEMENT CHARACTER}"


@pytest.fixture(scope="module")
def export() -> ModuleType:
    pytest.importorskip("geopandas")
    return importlib.import_module("export_public_facilities")


def published_points(layer_id: str, zoom_key: str = "max_zoom") -> dict[int, dict[str, Any]]:
    layer = META["layers"][layer_id]
    return features_by_id(PATHS[layer_id], layer[zoom_key], layer["tile_layer"])


@pytest.mark.parametrize("layer_id", COUNTS)
def test_tiles_hold_every_published_point(layer_id: str) -> None:
    layer = META["layers"][layer_id]
    source_rows, published = COUNTS[layer_id]
    left_out = layer["left_out"]
    assert (layer["source_feature_count"], layer["published_count"]) == COUNTS[layer_id]
    assert published == source_rows - left_out["exact_copies"] - len(left_out["not_working"])
    assert len(published_points(layer_id, "min_zoom")) == published
    points = published_points(layer_id)
    assert len(points) == published
    for row in points.values():
        assert set(row) <= {
            "name",
            "district_code",
            "district_name",
            "department_name",
            "district_2012",
        }
        assert LABELS[row["district_code"]] == row["district_name"]
        assert LOST not in row.get("name", "")
    assert sum("name" not in row for row in points.values()) == layer["names_withheld"]
    assert max(max(sizes) for sizes in tile_sizes(PATHS[layer_id]).values()) < 150 * 1024


@pytest.mark.parametrize("layer_id", COUNTS)
def test_every_point_outside_its_stated_district_is_explained(layer_id: str) -> None:
    position = META["layers"][layer_id]["position_check"]
    assert COUNTS[layer_id][0] == (
        position["inside_stated_district"]
        + position["stated_under_former_district"]
        + position["near_border"]
    )


@pytest.mark.parametrize("layer_id", COUNTS)
def test_no_published_name_is_withheld_or_not_working(
    export: ModuleType, layer_id: str
) -> None:
    names = [row["name"] for row in published_points(layer_id).values() if "name" in row]
    assert not {export.name_hash(name) for name in names} & export.WITHHELD_NAMES
    assert not [name for name in names if export.NOT_WORKING.search(name)]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (f"ESCUELA N{LOST} 766 JAIME PE{LOST}A", "ESCUELA N° 766 JAIME PEÑA"),
        (f"CENTRO DE SALUD 1{LOST} DE MARZO", "CENTRO DE SALUD 1° DE MARZO"),
        (f"ESCUELA SAN JOS{LOST}", "ESCUELA SAN JOSÉ"),
        (f"ESCUELA N{LOST} 3 {LOST} CICLO", "ESCUELA N° 3 CICLO"),
        (f"HOSPITAL  ACOSTA {LOST}U", "HOSPITAL ACOSTA ÑU"),
        (f"FINCA COMPA{LOST}{LOST}A", "FINCA COMPAÑÍA"),
    ],
)
def test_lost_letters_are_restored(export: ModuleType, source: str, expected: str) -> None:
    assert export.repair_name(source) == expected


def test_only_places_that_were_not_working_are_left_out(export: ModuleType) -> None:
    for name in ("FUTURO PUESTO DE SALUD", "EX ESCUELA N° 2021", "COLEGIO X (CERRADO)"):
        assert export.NOT_WORKING.search(name)
    for name in ("ESCUELA DEL FUTURO", "COLEGIO 1618 EX COMBATIENTE", "ESCUELA X (EX REMANSITO)"):
        assert not export.NOT_WORKING.search(name)


def test_a_point_far_from_its_stated_district_stops_the_export(export: ModuleType) -> None:
    gpd = importlib.import_module("geopandas")
    polygons = gpd.GeoDataFrame(
        {"code": ["0101", "0102", "0110"]},
        geometry=[box(0, 0, 10, 10), box(10, 0, 9_000, 10), box(-10, 0, 0, 10)],
        crs=export.METRIC_CRS,
    ).set_index("code")
    later = LaterDistricts(origins={"0110": ("0101",)}, redrawn={})

    def check(stated: str, x: float) -> dict[str, int]:
        points = gpd.GeoDataFrame(
            {"stated": [stated]}, geometry=[Point(x, 5)], crs=export.METRIC_CRS
        )
        return export.check_districts(points, polygons, later)

    assert check("0101", 5)["inside_stated_district"] == 1
    assert check("0101", 500)["near_border"] == 1
    assert check("0101", -5)["stated_under_former_district"] == 1
    with pytest.raises(ValueError, match="far from"):
        check("0101", 8_000)
    with pytest.raises(ValueError, match="outside Paraguay"):
        check("0101", 20_000)


def test_source_year_and_manifest() -> None:
    assert META["year"] == 2012
    assert "may have moved" in META["use_note"]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = {layer["id"]: layer for layer in manifest["layers"]}
    for layer_id in COUNTS:
        assert "2012" in entries[layer_id]["label"]
        assert (MANIFEST.parent / entries[layer_id]["path"]).is_file()
