"""Check the department survey export: join, parsers, and published values."""

from __future__ import annotations

import bisect
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_department_survey_indicators as export  # noqa: E402
from indicator_format import area_codes, boundary_path  # noqa: E402

INDICATORS_DIR = ROOT / "public" / "data" / "paraguay" / "indicators"
CROSSWALK, OUTSIDE_SAMPLE = export.load_crosswalk()
AREAS = json.loads(export.CROSSWALK_PATH.read_text(encoding="utf-8"))
NAMES = [area["label"] for area in AREAS["departments"]]
SURVEYED = [area["code"] for area in AREAS["departments"]]

# Published by INE for the whole country, typed in from its reports.
NATIONAL = {
    "monetary-poverty-rate": 16.0024,
    "extreme-poverty-rate": 2.3869,
    "poverty-gap": 26.7871,
    "poverty-severity": 1.7559,
    "main-job-income": 3_217_356,
    "per-capita-income": 2_338_037,
    "gini-index": 0.4312,
    "gini-index-top-coded": 0.3966,
    "income-ratio-p90-p10": 5.9173,
    "informal-employment-rate": 60.1333,
}
LABOR_2019 = {
    "labor-force-participation-rate",
    "employment-rate",
    "unemployment-rate",
    "underemployment-rate",
}
WITHOUT_NATIONAL = {"main-job-income-real", *LABOR_2019}
EVERY_ID = sorted({*NATIONAL, *WITHOUT_NATIONAL})


def published(indicator_id: str) -> dict[str, Any]:
    path = INDICATORS_DIR / "values" / "department" / f"{indicator_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def detail(indicator: dict[str, Any], detail_id: str) -> dict[str, Any]:
    return next(item["values"] for item in indicator["details"] if item["id"] == detail_id)


def join(_table: str, names: Any) -> list[str]:
    return export.join_names("Test", names, CROSSWALK, export.Report())


# Join


def test_crosswalk_covers_every_department_with_its_official_name() -> None:
    features = json.loads(boundary_path("paraguay-department").read_text(encoding="utf-8"))[
        "features"
    ]
    boundary = {
        feature["properties"]["department_code"]: feature["properties"]["department_name"]
        for feature in features
    }
    listed = [*AREAS["departments"], *AREAS["outside_sample"]]
    assert {area["code"]: area["label"] for area in listed} == boundary
    assert OUTSIDE_SAMPLE == ["16", "17"]


@pytest.mark.parametrize("printed", ["Pdte. Hayes", "Pte. Hayes", "Presidente Hayes"])
def test_join_accepts_the_reviewed_spellings(printed: str) -> None:
    assert join("", [*NAMES[:-1], printed]) == SURVEYED


def test_join_stops_on_an_unreviewed_spelling() -> None:
    with pytest.raises(export.SourceTableError, match="names missing"):
        join("", [*NAMES[:-1], "P. Hayes"])


@pytest.mark.parametrize(
    "names",
    [NAMES[:-1], [*NAMES[:-1], NAMES[0]], [NAMES[1], NAMES[0], *NAMES[2:]]],
    ids=["absent", "repeated", "out of order"],
)
def test_join_stops_unless_every_department_appears_once_in_order(names: list[str]) -> None:
    with pytest.raises(export.SourceTableError, match="absent, repeated, or out of order"):
        join("", names)


# Parsers


def yearly_sheet(years: tuple[int, ...] = export.YEARS) -> list[list[Any]]:
    return [
        [None] * 6,
        [None, "Brecha de la pobreza", None, None, None, None],
        [None, "Departamento  ", "Año de la encuesta", None, None, None],
        [None, None, *(float(year) for year in years)],
        *([None, f"{name} ", 4.0, 3.0, 2.0, 1.0] for name in NAMES),
        [None, "Fuente: INE", None, None, None, None],
    ]


def test_yearly_table_reads_each_year_from_its_column() -> None:
    series = export.parse_yearly_table(export.Sheet(yearly_sheet()), "Brecha", join)
    assert list(series) == SURVEYED
    assert series["15"] == {2022: 4, 2023: 3, 2024: 2, 2025: 1}


def test_yearly_table_stops_when_the_years_move() -> None:
    sheet = export.Sheet(yearly_sheet((2023, 2024, 2025, 2026)))
    with pytest.raises(export.SourceTableError, match="expected 2022"):
        export.parse_yearly_table(sheet, "Brecha", join)


def test_yearly_table_stops_on_a_blank_figure() -> None:
    rows = yearly_sheet()
    rows[6][5] = None
    with pytest.raises(export.SourceTableError, match="expected a number"):
        export.parse_yearly_table(export.Sheet(rows), "Brecha", join)


def test_decile_blocks_ignore_the_misprinted_row_numbers() -> None:
    rows: list[list[Any]] = []
    for year in export.YEARS:
        first = 10 if year == 2025 else 2  # INE numbers the 2025 deciles from 10.
        rows += [
            [None, float(year), None],
            [None, "Total", 50.0],
            [None, "10% más pobre", 5.0],
            *([None, float(first + step), 20.0] for step in range(8)),
            [None, "10% más rico", 90.0],
        ]
    blocks = export.decile_blocks([*rows, [None, "Fuente: INE", None]])
    assert list(blocks) == list(export.YEARS)
    assert [row[2] for row in blocks[2025]] == [50, 5, 90]


@pytest.mark.parametrize(
    ("number_format", "flagged"),
    [
        (r"\(0.0\)", True),
        (r"\(#,#00\)", True),
        ("0.0", False),
        (r'_(* #,##0_);_(* \(#,##0\);_(* "-"??_);_(@_)', False),
        (r"0.0_);\(0.0\)", False),
    ],
)
def test_small_sample_marks_differ_from_negative_formats(
    number_format: str, flagged: bool
) -> None:
    assert export.prints_parentheses(number_format) is flagged


# Published files


def test_every_expected_indicator_is_published() -> None:
    index = json.loads((INDICATORS_DIR / "index.json").read_text(encoding="utf-8"))
    ids = {
        item["id"] for item in index["indicators"] if item["geography_level"] == "department"
    }
    assert set(EVERY_ID) <= ids


@pytest.mark.parametrize("indicator_id", EVERY_ID)
def test_departments_outside_the_sample_have_a_reason_and_no_figures(
    indicator_id: str,
) -> None:
    indicator = published(indicator_id)
    assert set(indicator["values"]) == set(area_codes("paraguay-department"))
    assert indicator["missing"] == {"16": "outside_sample", "17": "outside_sample"}
    for item in indicator["details"]:
        assert [code for code, value in item["values"].items() if value is None] == ["16", "17"]


@pytest.mark.parametrize("indicator_id", EVERY_ID)
def test_figures_are_labeled_as_survey_estimates_with_their_year(indicator_id: str) -> None:
    indicator = published(indicator_id)
    assert indicator["basis"] == "survey_estimate"
    assert indicator["year"] == (2019 if indicator_id in LABOR_2019 else 2025)
    assert indicator["source"]["last_modified"]


@pytest.mark.parametrize("indicator_id", EVERY_ID)
def test_years_of_the_two_survey_series_are_never_mixed(indicator_id: str) -> None:
    years = {
        int(item["id"].removeprefix("year-"))
        for item in published(indicator_id)["details"]
        if item["id"].startswith("year-")
    }
    assert years <= ({2017, 2018} if indicator_id in LABOR_2019 else {2022, 2023, 2024})


@pytest.mark.parametrize(("indicator_id", "figure"), NATIONAL.items())
def test_national_reference(indicator_id: str, figure: float) -> None:
    assert published(indicator_id)["reference"]["value"] == figure


@pytest.mark.parametrize("indicator_id", sorted(WITHOUT_NATIONAL))
def test_no_national_reference_when_ine_prints_none(indicator_id: str) -> None:
    assert published(indicator_id)["reference"] is None


@pytest.mark.parametrize(
    ("indicator_id", "detail_id", "total"),
    [
        ("monetary-poverty-rate", "people", 985_126),
        ("extreme-poverty-rate", "people", 146_938),
        ("informal-employment-rate", "informal", 1_663_276),
        ("informal-employment-rate", "employed", 2_765_982),
    ],
)
def test_department_counts_add_up_to_the_country(
    indicator_id: str, detail_id: str, total: int
) -> None:
    values = detail(published(indicator_id), detail_id).values()
    assert sum(value for value in values if value is not None) == total


@pytest.mark.parametrize("indicator_id", ["monetary-poverty-rate", "extreme-poverty-rate"])
def test_poverty_rates_publish_their_precision(indicator_id: str) -> None:
    indicator = published(indicator_id)
    assert set(indicator["intervals"]) == set(SURVEYED)
    assert indicator["interval_label"] == "95% confidence interval"
    assert detail(indicator, "variation")["12"] > 20
    assert "Ñeembucú" in indicator["notes"][0] or "except" in indicator["notes"][0]


@pytest.mark.parametrize(
    ("indicator_id", "reliable"),
    [
        ("monetary-poverty-rate", set(SURVEYED) - {"12"}),
        ("extreme-poverty-rate", {"05", "07"}),
    ],
)
def test_low_reliability_follows_the_ine_limit(indicator_id: str, reliable: set[str]) -> None:
    indicator = published(indicator_id)
    rule = indicator["reliability"]
    assert rule["limit"] == 20
    assert rule["label"] == "Low reliability (INE limit: 20%)"
    variation = detail(indicator, rule["detail"])
    assert {code for code in SURVEYED if variation[code] <= rule["limit"]} == reliable


@pytest.mark.parametrize("indicator_id", EVERY_ID)
def test_only_the_2019_series_warns_against_comparison(indicator_id: str) -> None:
    warning = published(indicator_id).get("warning")
    if indicator_id in LABOR_2019:
        assert warning is not None
        assert "Do not compare 2019 with the 2022 to 2025 indicators" in warning
    else:
        assert warning is None


def test_nominal_income_nearly_matches_constant_prices_in_2025() -> None:
    nominal = published("main-job-income")
    real = published("main-job-income-real")["values"]
    gaps = [abs(real[code] / nominal["values"][code] - 1) for code in SURVEYED]
    assert round(max(gaps) * 100, 1) == 0.6
    assert "nearly match" in nominal["notes"][0]


def test_small_samples_are_named() -> None:
    notes = " ".join(published("extreme-poverty-rate")["notes"])
    assert "Fewer than 30 sample cases" in notes
    assert "Asunción 2025" in notes


def test_income_states_currency_and_price_basis() -> None:
    for indicator_id, basis in (
        ("main-job-income", "current prices"),
        ("main-job-income-real", "2025 prices"),
        ("per-capita-income", "of 2025"),
    ):
        indicator = published(indicator_id)
        assert indicator["unit_suffix"] == " PYG"
        assert "guaraníes" in indicator["description"]
        assert basis in indicator["description"]
    for nominal in ("main-job-income", "per-capita-income"):
        assert not any(item["id"].startswith("year-") for item in published(nominal)["details"])


def test_outlier_note_names_the_departments_it_applies_to() -> None:
    gini = published("gini-index")
    top_coded = detail(gini, "top-coded")
    affected = [
        area["label"]
        for area in AREAS["departments"]
        if gini["values"][area["code"]] - top_coded[area["code"]] > 0.05
    ]
    assert affected == ["Caaguazú", "Canindeyú"]
    assert all(name in export.OUTLIER_NOTE for name in affected)


def test_every_check_in_the_report_passed() -> None:
    path = INDICATORS_DIR / "reports" / "ine-department-survey-tables.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["checks"] and all(check["ok"] for check in report["checks"])
    assert {join["matched"] for join in report["joins"]} == {export.SURVEY_AREAS}


@pytest.mark.parametrize("indicator_id", EVERY_ID)
def test_every_legend_class_holds_a_department(indicator_id: str) -> None:
    indicator = published(indicator_id)
    breaks = indicator["classification"]["breaks"]
    values = [value for value in indicator["values"].values() if value is not None]
    used = {bisect.bisect_right(breaks, value) for value in values}
    assert used == set(range(len(breaks) + 1))
