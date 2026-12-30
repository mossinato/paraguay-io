"""Check the census segment export: ids, border rule, mapping, and published files."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_asuncion_segments as export
from indicator_format import area_codes, count_breaks, count_labels

DATA_DIR = ROOT / "public" / "data" / "asuncion"
INDICATORS_DIR = DATA_DIR / "indicators"
VALUES_DIR = INDICATORS_DIR / "values" / "segment"
SEGMENTS = json.loads(
    (DATA_DIR / "census-segments.geojson").read_text(encoding="utf-8")
)
REPORT = json.loads(
    (INDICATORS_DIR / "reports" / export.REPORT_NAME).read_text(encoding="utf-8")
)
ACTIVITIES = export.load_activity_groups()
SQUARE = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]


def published(indicator_id: str) -> dict[str, Any]:
    return json.loads((VALUES_DIR / f"{indicator_id}.json").read_text(encoding="utf-8"))


def multipolygon(*rings: list[list[float]]) -> dict[str, Any]:
    return {"type": "MultiPolygon", "coordinates": [list(rings)]}


# Segment id


def test_segment_id_ignores_ring_start_and_direction() -> None:
    expected = export.segment_id("001", multipolygon(SQUARE))
    rotated = [*SQUARE[2:], *SQUARE[1:3]]
    assert export.segment_id("001", multipolygon(rotated)) == expected
    assert export.segment_id("001", multipolygon(SQUARE[::-1])) == expected


def test_segment_id_ignores_noise_but_not_a_redrawn_border() -> None:
    expected = export.segment_id("001", multipolygon(SQUARE))
    noise = [[x + 0.01, y - 0.01] for x, y in SQUARE]
    moved = [[x + 1 if x else x, y] for x, y in SQUARE]
    assert export.segment_id("001", multipolygon(noise)) == expected
    assert export.segment_id("001", multipolygon(moved)) != expected
    assert export.segment_id("002", multipolygon(SQUARE)) != expected


def test_segment_id_ignores_the_order_of_parts() -> None:
    other = [[x + 50, y] for x, y in SQUARE]
    first = {"coordinates": [[SQUARE], [other]]}
    second = {"coordinates": [[other], [SQUARE]]}
    assert export.segment_id("001", first) == export.segment_id("001", second)


# Border rule


def test_shared_border_prefers_the_recorded_neighborhood_then_the_lowest_id() -> None:
    neighborhoods = {"a": "001", "b": "002", "c": "002"}
    assert export.choose_segment(["c", "b", "a"], "002", neighborhoods) == "b"
    assert export.choose_segment(["c", "b", "a"], "001", neighborhoods) == "a"
    assert export.choose_segment(["c", "b", "a"], "009", neighborhoods) == "a"
    assert export.choose_segment([], "001", neighborhoods) is None


def test_points_on_a_border_and_outside() -> None:
    shapely = pytest.importorskip("shapely")
    shapes = {"b": shapely.box(0, 0, 10, 10), "a": shapely.box(10, 0, 20, 10)}
    neighborhoods = {"a": "001", "b": "002"}
    points = [(5, 5), (10, 5), (10, 5), (25, 5)]
    assigned, summary = export.assign_points(
        points, ["001", "002", "001", "001"], shapes, neighborhoods
    )
    assert assigned == ["b", "b", "a", None]
    assert summary == {
        "points": 4,
        "assigned": 3,
        "on_a_shared_border": 2,
        "outside_every_segment": 1,
        "outside_farthest_m": 5.0,
        "neighborhood_code_differs_from_segment": 1,
    }


# Activity groups


def test_each_listed_spelling_has_one_group() -> None:
    payload = json.loads(export.ACTIVITY_GROUPS_PATH.read_text(encoding="utf-8"))
    listed = [item for group in payload["groups"] for item in group["activities"]]
    listed += payload["too_vague"]["activities"]
    assert len(listed) == len(set(listed))
    assert REPORT["activity_groups"]["listed_but_absent_from_source"] == []


@pytest.mark.parametrize(
    ("activity", "group"),
    [
        (" Farmacia ", "pharmacies"),
        ("DESPENSA", "grocery-shops"),
        ("DESPENSA Y  COPETIN", "grocery-shops"),
        ("COPETIN Y DESPENSA", "snack-bars"),
        ("SUPERMERCADO DE REPUESTOS", None),
        ("CLINICA VETERINARIA", None),
        ("DISTRIBUIDORA FARMACEUTICA", None),
        ("TALLER", None),
        ("PREPARADOS MAGISTRALES", "pharmacies"),
        ("SOLUCIONES FINANCIERAS", "banks-payments"),
        ("CASA DE EMPEÑOS", None),
        ("CENTRO DE HEMODIALISIS", "health-care"),
        ("VENTAS DE MATERIALES ELECTRICOS", "hardware-stores"),
        ("VENTA DE CAMISAS", "clothing-shoes"),
        ("VENTA DE SUSHI", "restaurants"),
        ("BODEGA", None),
    ],
)
def test_activity_match_is_exact(activity: str, group: str | None) -> None:
    assert ACTIVITIES.group_of.get(export.normalize_activity(activity)) == group


def test_coverage_counts_what_is_left() -> None:
    pairs = [
        ("COMERCIO", "FARMACIA"),
        ("COMERCIO", "JOYERIA"),
        ("SERVICIO", "TALLER"),
        ("INDUSTRIA", "IMPRENTA"),
    ]
    coverage = export.activity_coverage(pairs, ACTIVITIES)
    assert coverage["all"] == {
        "businesses": 4,
        "in_a_group": 1,
        "too_vague": 1,
        "other_activities": 2,
        "unclassified": 3,
        "unclassified_percent": 75,
    }
    assert coverage["by_group"]["pharmacies"] == 1


# Classes for counts


def test_count_classes_keep_zero_apart_and_are_never_empty() -> None:
    values = [0] * 90 + [1] * 7 + [2, 2, 9]
    breaks = count_breaks(values)
    assert breaks == [1, 2, 9]
    assert count_labels(breaks) == ["None", "1", "2 to 8", "9 or more"]
    assert count_breaks([0, 0]) == [1]
    assert count_labels([85, 91]) == ["Under 85", "85 to 90", "91 or more"]


# Published files


def test_segments_are_polygons_with_our_ids() -> None:
    codes = area_codes("asuncion-segment")
    assert len(codes) == 1480
    assert codes == sorted(codes)
    neighborhoods = set(export.neighborhood_labels())
    for feature in SEGMENTS["features"]:
        properties = feature["properties"]
        assert feature["geometry"]["type"] in {"Polygon", "MultiPolygon"}
        assert properties["segment_id"].startswith(
            f"pyio-{properties['neighborhood_code']}-"
        )
        assert properties["neighborhood_code"] in neighborhoods
    west, south, east, north = json.loads(
        (DATA_DIR / "census-segments.meta.json").read_text(encoding="utf-8")
    )["bbox"]
    assert -57.7 < west < east < -57.5
    assert -25.4 < south < north < -25.2


def test_published_polygons_are_valid() -> None:
    shapely = pytest.importorskip("shapely")
    geometries = [
        shapely.from_geojson(json.dumps(item["geometry"]))
        for item in SEGMENTS["features"]
    ]
    assert shapely.is_valid(geometries).all()


def test_no_single_location_is_published() -> None:
    files = [
        *VALUES_DIR.glob("*.json"),
        INDICATORS_DIR / "reports" / export.REPORT_NAME,
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert '"coordinates"' not in text
        assert '"ogc_fid":' not in text


def test_levels_match_the_published_totals_and_carry_the_warning() -> None:
    indicator = published("socioeconomic-level")
    values = list(indicator["values"].values())
    assert [values.count(level) for level in (1, 2, 3, 4)] == [103, 209, 431, 737]
    assert indicator["classification"]["labels"] == [
        "Low",
        "Lower middle",
        "Upper middle",
        "High",
    ]
    for text in ("relative to Asunción", "not income", "other departments"):
        assert text in indicator["warning"]
    assert indicator["theme"] != "income-poverty"


def test_dwellings_add_up_and_show_the_gap() -> None:
    indicator = published("occupied-dwellings")
    points = REPORT["dwelling_points"]
    assert sum(indicator["values"].values()) == points["assigned"] == 135_898
    assert points["points"] - points["assigned"] == points["outside_every_segment"] == 1
    gap = REPORT["dwelling_gap"]
    assert (gap["map_points"], gap["census"], gap["percent"]) == (135_899, 129_806, 4.7)
    areas = gap["by_neighborhood"]
    assert sum(area["map_points"] for area in areas) == gap["map_points"]
    assert sum(area["census"] for area in areas) == gap["census"]
    assert "135,899" in indicator["warning"]
    assert "129,806" in indicator["warning"]


def test_density_is_dwellings_over_area() -> None:
    density = published("occupied-dwelling-density")
    details = {item["id"]: item["values"] for item in density["details"]}
    for code, value in density["values"].items():
        if details["area"][code] > 1:
            expected = details["dwellings"][code] / details["area"][code]
            assert value == pytest.approx(expected, rel=0.01, abs=0.01)


def test_businesses_add_up() -> None:
    totals = published("businesses-total")["values"]
    sectors = [
        published(f"businesses-{name}")["values"]
        for name, *_ in export.SECTORS.values()
    ]
    groups = [
        published(f"businesses-{group['id']}")["values"] for group in ACTIVITIES.groups
    ]
    points = REPORT["business_points"]
    assert sum(totals.values()) == points["assigned"] == 20_992
    assert (
        points["points"] - points["assigned"] == points["outside_every_segment"] == 49
    )
    for code, total in totals.items():
        assert sum(sector[code] for sector in sectors) == total
        assert sum(group[code] for group in groups) <= total


def test_limits_show_without_opening_the_notes() -> None:
    total = REPORT["activity_groups"]["all"]
    share = f"{total['unclassified_percent']:.1f}%"
    assert (total["unclassified"], share) == (10_369, "49.3%")
    groups = {f"businesses-{group['id']}" for group in ACTIVITIES.groups}
    index = json.loads(
        (export.OUT_SEGMENTS.parent / "indicators/index.json").read_text()
    )
    entries = [
        entry for entry in index["indicators"] if entry["geography"] == export.GEOGRAPHY
    ]
    assert len(entries) == 21
    for entry in entries:
        notes = " ".join(entry["key_notes"])
        assert "approximate" in notes
        assert "only statistical use" in notes
        assert (share in notes and "10,369" in notes) == (entry["id"] in groups)


def test_a_popup_without_neighborhood_totals_says_why() -> None:
    for indicator_id in ("occupied-dwellings", "occupied-dwelling-density"):
        indicator = published(indicator_id)
        details = {item["id"]: item["values"] for item in indicator["details"]}
        without = {
            code
            for code in indicator["values"]
            if details["neighborhood-map"][code] is None
            or details["neighborhood-census"][code] is None
        }
        assert len(without) == 1
        assert set(indicator["area_notes"]) == without
        (note,) = indicator["area_notes"].values()
        assert "no totals for Ñu Guasú" in note
        assert "86 dwellings in this segment are recorded under Mbocayaty" in note


def test_every_check_passed_and_sources_are_recorded() -> None:
    assert all(check["ok"] for check in REPORT["checks"])
    for source in REPORT["sources"].values():
        assert source["license_mark"] == "public_domain"
        assert source["last_updated"]
        assert source["wfs_parameters"]["typeNames"] == f"geonode:{source['layer']}"
    for name in ("dwellings", "businesses"):
        assert (
            "exclusivo para fines estadísticos"
            in REPORT["sources"][name]["description"]
        )


def test_no_indicator_estimates_population_by_segment() -> None:
    for path in VALUES_DIR.glob("*.json"):
        indicator = json.loads(path.read_text(encoding="utf-8"))
        assert indicator["unit"] != "people"
        assert all(
            detail["unit"] != "people" for detail in indicator.get("details", [])
        )


def test_manifest_lists_the_segments() -> None:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    ids = [layer["id"] for layer in manifest["layers"]]
    assert ids.index("census-segments") == ids.index("neighborhoods") + 1
    assert "indicators" in ids
