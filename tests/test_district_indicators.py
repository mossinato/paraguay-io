"""Check the district indicator export: readers, corrections, and published values."""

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

import export_district_indicators as export  # noqa: E402
from district_codes import DistrictCodes  # noqa: E402
from export_asuncion_indicators import DEPRIVATIONS, Report, SourceTableError  # noqa: E402
from ine_district_tables import (  # noqa: E402
    CENSORED_RATES_FROM,
    Reader,
    Table,
    Workbooks,
    add_parts_check,
    add_table_checks,
)

DATA_DIR = ROOT / "public" / "data" / "paraguay"
INDICATORS_DIR = DATA_DIR / "indicators"
REPORT = json.loads(
    (INDICATORS_DIR / "reports" / "ine-district-tables.json").read_text(encoding="utf-8")
)
CODES = DistrictCodes.load()
SYNTHETIC = {"1602", "1604", "1605", "1606", "1701", "1702", "1704", "1705"}


def published(indicator_id: str) -> dict[str, Any]:
    path = INDICATORS_DIR / "values" / "district" / f"{indicator_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def details(indicator_id: str) -> dict[str, dict[str, Any]]:
    return {item["id"]: item["values"] for item in published(indicator_id)["details"]}


class FakeWorkbooks(Workbooks):
    def __init__(self, sheets: dict[str, list[tuple[Any, ...]]]) -> None:
        super().__init__({})
        self._sheets = {"book": sheets}

    def _load(self, workbook: str) -> dict[str, list[Any]]:
        return self._sheets[workbook]


def row(*cells: Any) -> tuple[Any, ...]:
    return (None, *cells, *([None] * (8 - len(cells))))


def country_sheet(*rows: tuple[Any, ...], title: str = "People by district") -> Any:
    head = [row(), row("Cuadro 1"), row(title), row(), row("Distrito", "Total")]
    return FakeWorkbooks({"S": [*head, *rows, row("Fuente: INE")]})


def read_country(books: FakeWorkbooks, *, title: str = "People by district") -> Table:
    reader = Reader(books, CODES, Report())
    without = sorted(set(CODES.labels) - {"0000", "0702", "1302"})
    return reader.country_table(
        "Test", "book", "S", title, {"total": (2, "Total")}, without=without
    )


# Readers


def test_country_table_joins_same_names_by_department() -> None:
    table = read_country(
        country_sheet(
            row("Total País", 60),
            row("Asunción", 10),
            row("Departamento Itapúa", 20),
            row("Bella Vista", 20),
            row("Departamento Amambay", 30),
            row("Bella Vista", 30),
        )
    )
    assert table.districts == {"0000": (10,), "0702": (20,), "1302": (30,)}
    assert table.departments == {"00": (10,), "07": (20,), "13": (30,)}
    assert table.national == (60,)


def test_country_table_fails_when_a_district_is_absent() -> None:
    with pytest.raises(SourceTableError, match="1302"):
        read_country(
            country_sheet(
                row("Asunción", 10), row("Departamento Itapúa", 20), row("Bella Vista", 20)
            )
        )


def test_changed_title_stops_the_export() -> None:
    with pytest.raises(SourceTableError, match="title"):
        read_country(country_sheet(row("Asunción", 1)), title="Households by district")


def test_total_checks_reject_a_wrong_sum() -> None:
    departments = {f"{index:02d}": (0.0,) for index in range(18)}
    table = Table("Test", ("total",), {"0101": (5.0,)}, {**departments, "01": (6.0,)}, (6.0,))
    with pytest.raises(SourceTableError, match="sum of their districts"):
        add_table_checks(Report(), table, ["total"])
    table.unassigned["01"] = (1.0,)
    add_table_checks(Report(), table, ["total"])

    parts = Table("Test", ("total", "a", "b"), {"0101": (5.0, 2.0, 2.0)})
    with pytest.raises(SourceTableError, match="parts add up"):
        add_parts_check(Report(), parts, "total", ["a", "b"])


def test_share_is_null_without_a_denominator() -> None:
    assert export.share(1, 4) == 25
    assert export.share(0, 4) == 0
    assert export.share(0, 0) is None
    assert export.share(None, 4) is None


# Published values


def test_report_covers_every_published_district_indicator() -> None:
    files = {path.stem for path in (INDICATORS_DIR / "values" / "district").glob("*.json")}
    assert set(REPORT["indicators"]) <= files
    assert REPORT["areas"] == 263
    assert all(check["ok"] for check in REPORT["checks"])
    assert not any(join["unmatched_table_names"] for join in REPORT["joins"])
    outside = {code for join in REPORT["joins"] for code in join["districts_without_row"]}
    assert outside == {"0000"}


def test_population_equals_the_published_map_layer_and_the_census_total() -> None:
    collection = json.loads((DATA_DIR / "population_districts.geojson").read_text(encoding="utf-8"))
    layer = {
        item["properties"]["department_code"] + item["properties"]["district_code"]: item[
            "properties"
        ]["population_total"]
        for item in collection["features"]
    }
    indicator = published("population-total")
    assert indicator["values"] == layer
    assert sum(layer.values()) == indicator["reference"]["value"] == 6_109_903


@pytest.mark.parametrize(
    ("indicator_id", "code", "expected"),
    [
        # Read by hand from the INE workbooks.
        ("female-headed-households", "1502", 100 * 2872 / 6027),
        ("female-headed-households", "1511", 100 * 403 / 978),
        ("average-years-of-schooling", "0114", 6.8711),
        ("nbi-any", "1606", 85.6239),
        ("nbi-any", "1704", 60.4706),
        ("monetary-poverty-rate", "1705", 39.4135),
        ("ipm-incidence", "1704", 58.9688),
        ("ipm-incidence-rural", "1702", 92.4614),
        ("dwellings-piped-water", "0000", 95.3662),
        ("population-projection-2035", "1705", 5774),
        ("migration-arrivals", "0000", 76.7671),
        ("born-in-district", "0114", 100 * 1524 / 2157),
        ("school-attendance-6-14", "0000", 100 * 51243 / 52220),
        ("illiteracy-rate", "0101", 100 * 1642 / 50463),
    ],
)
def test_values_match_the_source_tables(indicator_id: str, code: str, expected: float) -> None:
    assert published(indicator_id)["values"][code] == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize(
    ("indicator_id", "expected"),
    [
        ("dwellings-electricity", 98.6152),
        ("female-headed-households", 40.9594),
        ("labor-force-participation-rate", 66.0468),
        ("labor-force-participation-rate-rural", 55.5212),
        ("migration-departures", 46.8233),
        ("average-years-of-schooling", 9.8211),
    ],
)
def test_reference_is_the_national_figure_ine_prints(indicator_id: str, expected: float) -> None:
    assert published(indicator_id)["reference"]["value"] == pytest.approx(expected, abs=1e-4)


def test_poverty_is_a_model_estimate_with_limits_and_marks_synthetic_districts() -> None:
    poverty = published("monetary-poverty-rate")
    assert poverty["basis"] == "model_estimate"
    assert set(poverty["intervals"]) == set(CODES.labels)
    synthetic = details("monetary-poverty-rate")["synthetic"]
    assert set(synthetic.values()) == {0, 1}
    assert {code for code, value in synthetic.items() if value == 1} == SYNTHETIC
    assert poverty["reliability"]["detail"] == "synthetic"
    assert poverty["reliability"]["limit"] == 0
    assert "Boquerón and Alto Paraguay" in poverty["warning"]
    assert set(REPORT["synthetic_estimates"]) == SYNTHETIC


def test_asuncion_has_only_the_published_multidimensional_rate() -> None:
    incidence = published("ipm-incidence")
    assert incidence["values"]["0000"] == 2.5
    assert any("methodology report" in note for note in incidence["notes"])
    others = ["ipm-intensity", "ipm-index", *(f"deprivation-{d.id}" for d in DEPRIVATIONS)]
    for indicator_id in others:
        indicator = published(indicator_id)
        assert indicator["values"]["0000"] is None
        assert indicator["missing"] == {"0000": "not_published"}


def test_censored_rates_reproduce_the_ipm_or_are_missing() -> None:
    poor = {item.id: details(f"deprivation-{item.id}")["also-poor"] for item in DEPRIVATIONS}
    index = published("ipm-index")["values"]
    blank = {code for code, value in poor["improved-water"].items() if value is None}
    assert blank == {"0000", "0508", "0902"}
    for code in set(index) - blank:
        weighted = sum(item.weight * poor[item.id][code] for item in DEPRIVATIONS)
        assert weighted == pytest.approx(index[code], abs=0.001), code
    corrected = {item["code"] for item in REPORT["source_corrections"]}
    assert corrected == set(CENSORED_RATES_FROM)


def test_districts_without_rural_areas_are_null_not_zero() -> None:
    rural = published("population-total")["details"][3]["values"]
    urban_only = {code for code, value in rural.items() if value == 0}
    assert "0000" in urban_only
    for indicator_id in ("age-0-14-share-rural", "labor-force-participation-rate-rural"):
        missing = published(indicator_id)["missing"]
        assert missing == dict.fromkeys(sorted(urban_only), "not_applicable")
    missing = published("ipm-incidence-rural")["missing"]
    assert missing["0000"] == "not_published"
    assert set(missing) == urban_only


def test_projections_stay_apart_from_census_counts() -> None:
    index = json.loads((INDICATORS_DIR / "index.json").read_text(encoding="utf-8"))
    for entry in index["indicators"]:
        if entry["geography_level"] != "district":
            continue
        is_projection = entry["id"].startswith("population-projection-")
        assert (entry["basis"] == "projection") == is_projection
        assert (entry["group"] == "Projections (2025 revision)") == is_projection
        if is_projection:
            assert any("not a census count" in note for note in entry["notes"])
            assert all(item.startswith("projection-") for item in details(entry["id"]))


def test_national_projection_equals_the_sum_of_districts() -> None:
    for year in export.PROJECTION_YEARS:
        indicator = published(f"population-projection-{year}")
        assert indicator["year"] == year
        assert sum(indicator["values"].values()) == indicator["reference"]["value"]


# People without an answer

DIVIDED_BY_ANSWERS = {
    *(f"school-attendance-{group}" for group in ("6-plus", "6-14", "15-17", "18-plus")),
    *(
        f"education-level-{level}"
        for level in ("none", "primary-cycles-1-2", "primary-cycle-3", "secondary", "tertiary")
    ),
    "illiteracy-rate",
    "born-in-district",
    "born-in-another-district",
    "born-abroad",
}


@pytest.mark.parametrize("indicator_id", sorted(DIVIDED_BY_ANSWERS))
def test_rates_divide_by_the_people_who_answered(indicator_id: str) -> None:
    indicator = published(indicator_id)
    missing, part, answered, everyone = (item["values"] for item in indicator["details"])
    for code, value in indicator["values"].items():
        if value is None:
            continue
        assert value == pytest.approx(100 * part[code] / answered[code], abs=1e-4)
        share = 100 * (everyone[code] - answered[code]) / everyone[code]
        assert missing[code] == pytest.approx(share, abs=1e-4)
    assert indicator["reliability"]["detail"] == "not-reported"
    assert indicator["reliability"]["limit"] == 10
    assert "not reported" in indicator["warning"]


def test_labor_force_keeps_the_published_denominator() -> None:
    for area in ("", "-rural", "-urban"):
        indicator = published(f"labor-force-participation-rate{area}")
        items = {item["id"]: item["values"] for item in indicator["details"]}
        assert "not-reported" in items
        assert "reliability" not in indicator
        for code, value in indicator["values"].items():
            if value is not None:
                expected = 100 * items["in"][code] / items["population"][code]
                assert value == pytest.approx(expected, abs=1e-4)


# Small numbers


def hidden_areas(indicator_id: str) -> set[str]:
    missing = published(indicator_id)["missing"]
    return {code for code, reason in missing.items() if reason == "small_count"}


def test_only_the_reviewed_districts_are_hidden() -> None:
    files = (INDICATORS_DIR / "values" / "district").glob("*.json")
    hidden = {path.stem: codes for path in files if (codes := hidden_areas(path.stem))}
    attendance = {"0105", "1204", "1206", "1214"}
    assert hidden == {
        "school-attendance-15-17": attendance,
        "school-attendance-18-plus": attendance,
        "disability-hearing-5-plus": {"1415"},
        "disability-self-care-5-plus": {"1415"},
    }


def test_no_published_rate_rests_on_a_small_base() -> None:
    for indicator_id in DIVIDED_BY_ANSWERS:
        answered = details(indicator_id)["reported"]
        assert min(value for value in answered.values() if value is not None) >= export.MIN_BASE
    for path in (INDICATORS_DIR / "values" / "district").glob("disability-*.json"):
        items = details(path.stem)
        cases = [value for value in items["people"].values() if value]
        assert min(cases) >= export.MIN_CASES_SENSITIVE
        bases = [value for value in items["population"].values() if value is not None]
        assert min(bases) >= export.MIN_BASE_SENSITIVE


def test_hidden_values_cannot_be_worked_out_from_totals() -> None:
    for indicator_id in ("school-attendance-15-17", "school-attendance-18-plus"):
        indicator = published(indicator_id)
        value = indicator["reference"]["value"]
        assert value == round(value, indicator["decimals"])
        for item in indicator["details"]:
            assert all(item["values"][code] is None for code in indicator["missing"])
    for indicator_id in ("disability-hearing-5-plus", "disability-self-care-5-plus"):
        assert published(indicator_id)["reference"] is None

    national = [
        check
        for check in REPORT["checks"]
        if check["check"].endswith("national total")
        and any(f": {group}:" in check["check"] for group in ("15-17", "18-plus"))
    ]
    assert len(national) == 10
    for check in national:
        assert check["computed"] is None and check["published"] is None
        assert check["withheld"] == "small_count"


def test_question_leaves_out_people_without_an_answer() -> None:
    question = export.Question(
        "Attendance", "age group", "All", {"a": 100, "b": 300}, {"a": 20, "b": 0}
    )
    assert question.answered == {"a": 80, "b": 300}
    assert question.national({"a": 40, "b": 150}) == 50
    assert "Leaves out the 5.0%" in question.flags["warning"]


# Notes


def test_multidimensional_poverty_does_not_claim_to_cover_all_residents() -> None:
    ids = ["ipm-incidence", "ipm-incidence-urban", "ipm-incidence-rural"]
    for indicator_id in [*ids, *(f"deprivation-{item.id}" for item in DEPRIVATIONS)]:
        indicator = published(indicator_id)
        assert "people covered by INE's IPM" in indicator["description"]
        assert any("collective dwellings" in note for note in indicator["notes"])
        assert not any("all residents" in note.lower() for note in indicator["notes"])


def test_unusual_districts_have_their_own_note() -> None:
    for item in DEPRIVATIONS:
        assert set(published(f"deprivation-{item.id}")["area_notes"]) == {"0508", "0902"}
    for indicator_id in ("migration-departures", "migration-net"):
        assert set(published(indicator_id)["area_notes"]) == {"1210"}


# Manifest

CARTOGRAPHY_LAYERS = [
    {"id": name, "path": f"cartography/{name}.pmtiles", "kind": "vector"}
    for name in ("ine-districts", "ine-barrios", "ine-census-blocks", "ine-main-roads")
]


def test_export_changes_only_its_own_manifest_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "manifest.json"
    monkeypatch.setattr(export, "OUT_MANIFEST", path)
    before = {"region_id": "paraguay", "crs": "EPSG:4326", "layers": CARTOGRAPHY_LAYERS}
    path.write_text(json.dumps(before), encoding="utf-8")
    for _run in range(2):
        export.list_index_in_manifest()
        written = json.loads(path.read_text(encoding="utf-8"))
        assert written["region_id"] == "paraguay"
        assert written["layers"] == [*CARTOGRAPHY_LAYERS, export.MANIFEST_LAYER]


def test_population_export_keeps_the_layers_of_other_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("geopandas")
    import export_population_geojson as population_export

    path = tmp_path / "manifest.json"
    monkeypatch.setattr(population_export, "OUT_MANIFEST", path)
    own = population_export.build_manifest()["layers"]
    others = [*CARTOGRAPHY_LAYERS, export.MANIFEST_LAYER]
    path.write_text(json.dumps({"layers": [*own, *others]}), encoding="utf-8")
    assert population_export.layers_of_other_exports(own) == others
