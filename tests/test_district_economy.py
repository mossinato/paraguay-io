"""Check the 2011 economic census export and how it treats later districts."""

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

import export_district_economy as export  # noqa: E402
import later_districts  # noqa: E402
from district_codes import DistrictCodes  # noqa: E402
from export_asuncion_indicators import Report, SourceTableError  # noqa: E402

VALUES_DIR = ROOT / "public" / "data" / "paraguay" / "indicators" / "values" / "district"
REPORT = json.loads(
    (VALUES_DIR.parents[1] / "reports" / "ine-economic-census-2011.json").read_text("utf-8")
)
LATER = later_districts.LaterDistricts.load()
LAYOUT = export.LAYOUTS["Cuadro 6"]


def published(indicator_id: str) -> dict[str, Any]:
    return json.loads((VALUES_DIR / f"{indicator_id}.json").read_text(encoding="utf-8"))


ALL = [published(item["id"]) for item in REPORT["indicators"]]


def test_every_indicator_is_labeled_2010_and_warns_about_it() -> None:
    assert len(ALL) == 12
    for item in ALL:
        assert item["year"] == 2010
        assert "(2010)" in item["label"]
        assert "2010" in item["warning"]
        assert item["source"]["name"] == "INE, Censo Económico Nacional 2011"


def test_later_districts_have_no_value_and_say_where_their_area_was_counted() -> None:
    assert len(LATER.origins) == 25
    for item in ALL:
        for code, parents in LATER.origins.items():
            assert item["values"][code] is None
            assert item["missing"][code] == "not_listed"
            assert "Its area was counted in" in item["area_notes"][code]
            for parent in parents:
                assert "covers a larger area" in item["area_notes"][parent]
        listed = {code for code, why in item["missing"].items() if why == "not_listed"}
        assert listed == set(LATER.origins)


def test_district_values_add_up_to_the_country() -> None:
    assert sum(filter(None, published("businesses-2010")["values"].values())) == 224_242
    workers = sum(filter(None, published("workers-2010")["values"].values()))
    assert workers == pytest.approx(799_153, abs=5)
    revenue = sum(filter(None, published("revenue-2010")["values"].values()))
    assert revenue == pytest.approx(240_997.246, abs=0.2)
    assert all(check["ok"] for check in REPORT["checks"])


def test_a_withheld_sector_cannot_be_worked_out() -> None:
    for measure in ("businesses", "workers", "revenue"):
        sectors = [published(f"{measure}-2010-{s}") for s in export.SECTORS[1:]]
        for code in REPORT_CODES:
            hidden = sum(item["missing"].get(code) == "suppressed" for item in sectors)
            assert hidden != 1, (measure, code)


REPORT_CODES = [code for code in published("businesses-2010")["values"]]


def test_a_printed_zero_beside_a_withheld_count_is_withheld_too() -> None:
    row = ["X", 10, 5, 9, 0, 0, 0, 10, 5, 9, 0, 0, 0]
    row[4:7] = ["*", 0, 0]
    figures = export.read_figures(row, LAYOUT, "test")
    assert figures["revenue"]["industry"] is None
    assert figures["purchases"]["industry"] is None
    assert figures["revenue"]["commerce"] == 9


def test_an_unexpected_cell_stops_the_export() -> None:
    with pytest.raises(SourceTableError, match="unexpected"):
        export.read_figures(["X", "n/a", *[1] * 11], LAYOUT, "test")


def test_a_changed_title_stops_the_export() -> None:
    with pytest.raises(SourceTableError, match="title"):
        export.parse_table("Cuadro 6", [["Other"]], DistrictCodes.load(), Report())


def test_the_map_check_reports_a_transfer_the_file_does_not_list() -> None:
    payload = {
        "later": [{"code": "0112", "shares_2012": {"0103": 100.0}}],
        "redrawn": [],
    }
    shares = {"0112": {"0103": 99.6}, "0101": {"0101": 80.0, "0102": 20.0}}
    problems = later_districts.check_crosswalk(payload, shares, {"0101", "0102", "0103"})
    assert len(problems) == 1
    assert problems[0].startswith("0101")


def test_ybyrarobana_and_laurel_were_not_counted_in_katuete() -> None:
    labels = DistrictCodes.load().labels
    notes = later_districts.census_area_notes(LATER, labels)
    assert LATER.origins["1412"] == ("1402", "1403")
    assert LATER.origins["1416"] == ("1402", "1403", "1410")
    assert "1412" not in LATER.heirs().get("1408", [])
    assert "1416" not in LATER.heirs().get("1408", [])
    assert notes["1412"] == "Its area was counted in Corpus Christi and Villa Curuguaty."
    assert notes["1416"] == (
        "Its area was counted in Corpus Christi, Villa Curuguaty and Nueva Esperanza."
    )
    assert "1408" not in notes
    for item in ALL:
        assert item["area_notes"]["1412"] == notes["1412"]
        assert item["area_notes"]["1416"] == notes["1416"]
        assert "1408" not in item["area_notes"]
        assert item["values"]["1408"] is not None


def test_notes_join_names_into_a_sentence() -> None:
    assert later_districts.join_words(["A"]) == "A"
    assert later_districts.join_words(["A", "B", "C"]) == "A, B and C"
    note = later_districts.census_area_notes(LATER, DistrictCodes.load().labels)["1505"]
    assert "77% was in Villa Hayes" in note
