"""The population layers must cover the country with INE's 2022 districts."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import shapely
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

DATA_DIR = ROOT / "public" / "data" / "paraguay"
NATIONAL_TOTAL = 6_109_903
METERS_PER_DEGREE = 111_000
MAX_BYTES = 2 * 1024 * 1024

# Areas in km², measured on INE's unsimplified polygons. Older INE packages have
# no polygon for the first six, and outdated ones for the last three.
AREAS_KM2 = {
    "0112": 882.7,
    "0113": 1048.1,
    "0114": 1753.1,
    "0221": 363.0,
    "0222": 705.5,
    "0918": 312.8,
    "0101": 444.4,
    "0103": 1299.7,
    "0110": 1971.3,
}


def read(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["features"]


def by_code(file_name: str, *keys: str) -> dict[str, dict[str, Any]]:
    features = read(DATA_DIR / file_name)
    layer = {"".join(item["properties"][key] for key in keys): item for item in features}
    assert len(layer) == len(features)
    return layer


@pytest.fixture(scope="module")
def districts() -> dict[str, dict[str, Any]]:
    return by_code("population_districts.geojson", "department_code", "district_code")


@pytest.fixture(scope="module")
def departments() -> dict[str, dict[str, Any]]:
    return by_code("population_departments.geojson", "department_code")


def test_every_area_is_a_polygon_with_population_and_density(
    districts: dict[str, dict[str, Any]], departments: dict[str, dict[str, Any]]
) -> None:
    for layer, count in ((districts, 263), (departments, 18)):
        assert len(layer) == count
        assert sum(item["properties"]["population_total"] for item in layer.values()) == (
            NATIONAL_TOTAL
        )
        for item in layer.values():
            properties = item["properties"]
            assert item["geometry"]["type"] in {"Polygon", "MultiPolygon"}
            assert shape(item["geometry"]).is_valid
            assert properties["population_density_per_km2"] == pytest.approx(
                properties["population_total"] / properties["area_km2"], rel=1e-4, abs=1e-4
            )


def test_each_district_contains_its_town(districts: dict[str, dict[str, Any]]) -> None:
    codes = list(districts)
    tree = shapely.STRtree([shape(item["geometry"]) for item in districts.values()])
    towns = read(DATA_DIR / "cartography" / "district-cities.geojson")
    found = {
        town["properties"]["clave_dist"]: [
            codes[index] for index in tree.query(shape(town["geometry"]), predicate="within")
        ]
        for town in towns
    }
    assert found == {code: [code] for code in codes}


def test_newer_and_changed_districts_use_the_2022_areas(
    districts: dict[str, dict[str, Any]],
) -> None:
    areas = {code: districts[code]["properties"]["area_km2"] for code in AREAS_KM2}
    assert areas == pytest.approx(AREAS_KM2, abs=0.1)


def test_neighbors_share_borders_and_departments_follow_their_districts(
    districts: dict[str, dict[str, Any]], departments: dict[str, dict[str, Any]]
) -> None:
    polygons = {code: shape(item["geometry"]) for code, item in districts.items()}
    outlines = {code: shape(item["geometry"]) for code, item in departments.items()}
    assert shapely.coverage_is_valid(list(polygons.values()))
    assert shapely.coverage_is_valid(list(outlines.values()))
    for code, outline in outlines.items():
        members = [polygon for key, polygon in polygons.items() if key[:2] == code]
        assert shapely.coverage_union_all(members).equals(outline)
    country = shapely.coverage_union_all(list(outlines.values()))
    assert country.geom_type == "Polygon"
    assert not country.interiors


def test_asuncion_matches_the_city_boundary(districts: dict[str, dict[str, Any]]) -> None:
    [city] = read(ROOT / "public" / "data" / "asuncion" / "city-boundary.geojson")
    distance = shape(districts["0000"]["geometry"]).hausdorff_distance(shape(city["geometry"]))
    assert distance * METERS_PER_DEGREE < 70


def test_files_stay_small_and_metadata_describes_them() -> None:
    meta = json.loads((DATA_DIR / "population.meta.json").read_text(encoding="utf-8"))
    cartography = json.loads(
        (DATA_DIR / "cartography" / "cartography.meta.json").read_text(encoding="utf-8")
    )
    for name, item in meta["files"].items():
        assert (DATA_DIR / name).stat().st_size == item["bytes"] <= MAX_BYTES
        assert item["population_total"] == NATIONAL_TOTAL
    assert meta["boundaries"]["year"] == 2022
    assert meta["boundaries"]["source_sha256"] == cartography["source_sha256"]


def test_simplifying_keeps_one_common_border() -> None:
    gpd = pytest.importorskip("geopandas")
    from shared_borders import simplify_shared_borders

    zigzag = [(500_000 + (20 if step % 2 else 0), 7_200_000 + step * 100) for step in range(11)]
    left = shapely.Polygon([*zigzag, (499_000, 7_201_000), (499_000, 7_200_000)])
    right = shapely.Polygon([*zigzag, (501_000, 7_201_000), (501_000, 7_200_000)])
    frame = gpd.GeoDataFrame(geometry=[right, left], index=["r", "l"], crs="EPSG:32721")

    def simplify(tolerance_m: float) -> Any:
        return simplify_shared_borders(
            frame, tolerance_m=tolerance_m, metric_crs="EPSG:32721", precision=2
        )

    result = simplify(30)
    assert list(result.index) == ["r", "l"]
    assert result["l"].centroid.x < result["r"].centroid.x
    assert shapely.coverage_is_valid(result.to_numpy())
    assert shapely.get_num_coordinates(result["l"]) == 5
    assert shapely.get_num_coordinates(simplify(1)["l"]) > 10


def test_simplifying_stops_when_a_polygon_would_disappear() -> None:
    gpd = pytest.importorskip("geopandas")
    from shared_borders import simplify_shared_borders

    outer = shapely.box(500_000, 7_200_000, 501_000, 7_201_000)
    islet = shapely.Point(500_500, 7_200_500).buffer(0.01)
    frame = gpd.GeoDataFrame(geometry=[outer.difference(islet), islet], crs="EPSG:32721")
    with pytest.raises(ValueError, match="2 polygons became"):
        simplify_shared_borders(
            frame, tolerance_m=50, metric_crs="EPSG:32721", precision=0
        )
