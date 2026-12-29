"""Check the Asunción indicator export: join, parsers, and published values."""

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

import export_asuncion_indicators as export  # noqa: E402
from indicator_format import area_codes, boundary_path  # noqa: E402

DATA_DIR = ROOT / "public" / "data" / "asuncion"
INDICATORS_DIR = DATA_DIR / "indicators"
CODES = area_codes("asuncion-neighborhood")
CROSSWALK = export.load_crosswalk()
NU_GUASU = "00001064"
AREAS = json.loads(export.CROSSWALK_PATH.read_text(encoding="utf-8"))["neighborhoods"]
INHABITED = [area for area in AREAS if area["code"] != NU_GUASU]


def published(indicator_id: str) -> dict[str, Any]:
    path = INDICATORS_DIR / "values" / "neighborhood" / f"{indicator_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def join(names: list[str]) -> list[str]:
    return export.join_names("Test", names, CROSSWALK, CODES, export.Report())


def names_in_order() -> list[str]:
    return [area["table_names"][0] for area in INHABITED]


# Join


def test_crosswalk_covers_each_official_code_once() -> None:
    assert [area["code"] for area in AREAS] == sorted(CODES)
    features = json.loads(
        boundary_path("asuncion-neighborhood").read_text(encoding="utf-8")
    )["features"]
    boundary_names = {
        feature["properties"]["clave_bar"]: feature["properties"]["name"]
        for feature in features
    }
    assert {area["code"]: area["boundary_name"] for area in AREAS} == boundary_names


def test_join_reports_the_neighborhood_without_a_row() -> None:
    report = export.Report()
    codes = export.join_names("Test", names_in_order(), CROSSWALK, CODES, report)
    assert codes == [area["code"] for area in INHABITED]
    assert report.joins[0]["neighborhoods_without_row"] == [NU_GUASU]
    assert report.joins[0]["unmatched_table_names"] == []


def test_join_stops_on_an_unreviewed_spelling() -> None:
    names = names_in_order()
    names[3] += " II"
    with pytest.raises(export.SourceTableError, match="names missing"):
        join(names)


def test_join_stops_on_a_repeated_neighborhood() -> None:
    names = names_in_order()
    names[3] = names[2]
    with pytest.raises(export.SourceTableError, match="same neighborhood"):
        join(names)


def test_join_stops_when_rows_leave_code_order() -> None:
    names = names_in_order()
    names[3], names[4] = names[4], names[3]
    with pytest.raises(export.SourceTableError, match="code order"):
        join(names)


def test_join_stops_when_an_inhabited_neighborhood_has_no_row() -> None:
    names = names_in_order()
    del names[3]
    with pytest.raises(export.SourceTableError, match="without a row"):
        join(names)


# Parsers, on rows with the layout of the INE sheets


def joiner(table: str, names: Any) -> list[str]:
    return export.join_names(table, names, CROSSWALK, CODES, export.Report())


def poverty_rows(rate: float = 0.02, printed: str | None = None) -> list[list[Any]]:
    label = printed or next(
        text for text, index in export.POVERTY_RANGES.items() if index == 0
    )
    rows: list[list[Any]] = [[None] * 6 for _ in range(5)]
    rows[0][1] = "Asunción. Estimación relativa de la incidencia de pobreza"
    rows[4] = [
        None,
        None,
        "Incidencia de Pobreza",
        "Límite inferior",
        "Límite superior",
        "Rango",
    ]
    rows.append([None, "Asunción", 0.07, 0.06, 0.08, None])
    for area in AREAS:
        figures = [None] * 4 if area["code"] == NU_GUASU else [rate, 0.01, 0.03, label]
        rows.append([None, area["table_names"][0], *figures])
    rows.append([None, "Fuente: INE", None, None, None, None])
    return rows


def test_poverty_fractions_become_percent_and_blank_row_stays_out() -> None:
    values, city = export.parse_poverty(poverty_rows(), joiner, export.Report())
    assert values["00001001"] == pytest.approx((2, 1, 3))
    assert city == pytest.approx((7, 6, 8))
    assert NU_GUASU not in values


def test_poverty_outside_its_printed_range_stops_the_export() -> None:
    with pytest.raises(export.SourceTableError, match="outside its published range"):
        export.parse_poverty(poverty_rows(rate=0.2), joiner, export.Report())


def population_rows(first_total: int) -> list[list[Any]]:
    rows: list[list[Any]] = [[None] * 6 for _ in range(6)]
    rows[0][1] = "Asunción. Población por sexo y edad mediana, según barrio"
    rows[4][2], rows[4][5] = "Total", "Edad mediana"
    rows[5][3], rows[5][4] = "Hombres", "Mujeres"
    total = export.CITY_POPULATION
    rows.append([None, "Asunción", total, 66, total - 66, 33])
    for index, area in enumerate(INHABITED):
        residents = first_total if index == 0 else 2
        men = 0 if index == 0 else 1
        rows.append([None, area["table_names"][0], residents, men, residents - men, 30])
    rows.append([None, "Fuente: INE", None, None, None, None])
    return rows


def test_population_must_add_up_to_the_city_row() -> None:
    first = export.CITY_POPULATION - 2 * 66
    values, city = export.parse_population(population_rows(first), joiner, export.Report())
    assert values["00001001"] == (first, 0, first, 30)
    assert city[0] == export.CITY_POPULATION
    with pytest.raises(export.SourceTableError, match="sum of neighborhoods and city"):
        export.parse_population(population_rows(first - 1), joiner, export.Report())


def test_changed_header_stops_the_export() -> None:
    rows = population_rows(10)
    rows[4][5] = "Edad promedio"
    with pytest.raises(export.SourceTableError, match="Edad mediana"):
        export.parse_population(rows, joiner, export.Report())


# Published files


def index_ids() -> list[str]:
    index = json.loads((INDICATORS_DIR / "index.json").read_text(encoding="utf-8"))
    return [
        item["id"]
        for item in index["indicators"]
        if item["geography"] == "asuncion-neighborhood"
    ]


def test_roadmap_indicators_are_published() -> None:
    ids = index_ids()
    assert {
        "monetary-poverty-rate",
        "ipm-incidence",
        "ipm-intensity",
        "ipm-index",
        "sex-ratio",
        "median-age",
        "school-attendance-6-14",
        "school-attendance-15-17",
        "school-attendance-18-plus",
        "disability-any",
    } <= set(ids)
    assert sum(item.startswith("deprivation-") for item in ids) == 13


@pytest.mark.parametrize("indicator_id", index_ids())
def test_nu_guasu_is_no_data_everywhere(indicator_id: str) -> None:
    indicator = published(indicator_id)
    assert indicator["values"][NU_GUASU] is None
    assert indicator["missing"][NU_GUASU] == "uninhabited"
    assert NU_GUASU not in indicator.get("intervals", {})
    for detail in indicator.get("details", []):
        assert detail["values"][NU_GUASU] is None


def test_published_poverty_is_an_estimate_with_limits() -> None:
    indicator = published("monetary-poverty-rate")
    assert indicator["basis"] == "model_estimate"
    assert len(indicator["intervals"]) == 67
    assert indicator["reference"]["value"] == pytest.approx(7.28, abs=0.005)
    # Banco San Miguel, Cuadro 2.
    assert indicator["values"]["00001026"] == pytest.approx(42.53, abs=0.005)


def test_published_residents_add_up_to_the_city() -> None:
    values = published("population-total")["values"].values()
    assert sum(value for value in values if value is not None) == 462_241


def test_report_records_only_passed_checks() -> None:
    report = json.loads(
        (INDICATORS_DIR / "reports" / "ine-asuncion-tables.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["checks"] and all(check["ok"] for check in report["checks"])
    assert all(not item["unmatched_table_names"] for item in report["joins"])


def test_manifest_lists_the_index() -> None:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    layer = next(item for item in manifest["layers"] if item["id"] == "indicators")
    assert (DATA_DIR / layer["path"]).is_file()
