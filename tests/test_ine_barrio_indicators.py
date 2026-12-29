"""Check the barrio-layer export: file reading, code join, rates, and totals."""

from __future__ import annotations

import io
import json
import struct
import sys
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_ine_barrio_indicators as export  # noqa: E402
from indicator_format import area_codes  # noqa: E402

INDICATORS_DIR = ROOT / "public" / "data" / "asuncion" / "indicators"
REGION = export.REGIONS["asuncion"]
CODES = area_codes("asuncion-neighborhood")
NU_GUASU = "00001064"
SHARES = {share.id: share for share in export.SHARES}


def published(indicator_id: str) -> dict[str, Any]:
    path = INDICATORS_DIR / "values" / "neighborhood" / f"{indicator_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def published_report() -> dict[str, Any]:
    path = INDICATORS_DIR / "reports" / "ine-barrio-layer.json"
    return json.loads(path.read_text(encoding="utf-8"))


def counts(**values: int) -> export.Counts:
    """A barrio of 1,000 people, 400 households, and 380 occupied dwellings."""
    row = dict.fromkeys(export.COUNT_COLUMNS, 0)
    row |= {"pob1": 1000, "pob4": 200, "pob5": 700, "pob6": 100}
    row |= {"hog6": 400, "hog11": 250, "hog12": 150}
    row |= {"viv2": 380, "viv48": 190}
    # Walls, floors, roofs, and tenure: 300 of the 380 dwellings answered.
    row |= {"viv15": 240, "viv16": 60, "viv27": 300, "viv36": 300, "viv66": 300}
    return row | values


def layer_row(code: str, values: dict[str, int] | None) -> dict[str, str]:
    figures = {
        column: "*" * 19 if values is None else str(values[column])
        for column in export.COUNT_COLUMNS
    }
    parts = {"cod_dep": code[:2], "cod_dis": code[2:4], "cod_bar_lo": code[4:]}
    return {"cÓdigo": code, **parts, **figures}


# Files


def dbf(fields: list[tuple[str, int]], rows: list[list[str]], date: bytes) -> bytes:
    header = 32 + 32 * len(fields) + 1
    width = 1 + sum(size for _, size in fields)
    data = b"\x03" + date + struct.pack("<IHH", len(rows), header, width) + bytes(20)
    for name, size in fields:
        data += name.encode().ljust(11, b"\0") + b"N" + bytes(4) + bytes([size]) + bytes(15)
    data += b"\r"
    for row in rows:
        data += b" " + b"".join(
            text.encode().ljust(size) for text, (_, size) in zip(row, fields, strict=True)
        )
    return data


def zipped(name: str, data: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr(name, data)
    return buffer.getvalue()


def test_layer_is_read_from_the_nested_download() -> None:
    table = dbf([("cÓdigo", 7), ("barrio", 10)], [["0000064", "ÑU GUASU"]], b"\x7e\x0c\x1d")
    archive = zipped("layer.zip", zipped("layer.dbf", table))
    rows = export.read_dbf(export.dbf_bytes(archive))
    assert rows == [{"cÓdigo": "0000064", "barrio": "ÑU GUASU"}]


def test_layer_hash_ignores_the_download_date() -> None:
    fields, rows = [("viv1", 4)], [["12"]]
    first = dbf(fields, rows, b"\x7e\x0c\x1d")
    later = dbf(fields, rows, b"\x7f\x01\x01")
    assert first != later
    assert export.records_sha256(first) == export.records_sha256(later)
    assert export.records_sha256(first) != export.records_sha256(dbf(fields, [["13"]], b"abc"))


def test_a_truncated_layer_stops_the_export() -> None:
    table = dbf([("viv1", 4)], [["12"], ["13"]], b"\x7e\x0c\x1d")
    with pytest.raises(export.SourceLayerError, match="truncated"):
        export.read_dbf(table[:-6])


def test_missing_counts_are_not_zero() -> None:
    assert export.count_of("0") == 0
    assert export.count_of("129806.0") == 129806
    for text in ("", "*" * 19, ","):
        assert export.count_of(text) is None
    for text in ("4.5", "-1", "abc"):
        with pytest.raises(export.SourceLayerError):
            export.count_of(text)


def test_other_departments_are_left_out() -> None:
    rows = [layer_row("0000001", counts()), layer_row("0101001", counts())]
    assert list(export.read_barrios(rows, REGION)) == ["0000001"]


def test_lost_leading_zeros_are_restored() -> None:
    row = layer_row("0000001", counts()) | {"cod_dis": "0", "cod_bar_lo": "1"}
    assert list(export.read_barrios([row], REGION)) == ["0000001"]
    with pytest.raises(export.SourceLayerError, match="printed as"):
        export.read_barrios([row | {"cÓdigo": "0000002"}], REGION)


def test_a_blank_row_is_missing_and_a_blank_cell_needs_review() -> None:
    assert export.read_barrios([layer_row("0000001", None)], REGION) == {"0000001": None}
    row = layer_row("0000001", counts()) | {"viv64": ","}
    with pytest.raises(export.SourceLayerError, match="viv64"):
        export.read_barrios([row], REGION)
    reviewed = replace(REGION, empty_cells=frozenset({("0000001", "viv64")}))
    result = export.read_barrios([row], reviewed)["0000001"]
    assert result is not None and "viv64" not in result
    export.check_parts({"0000001": result}, export.Report())


def test_district_layer_household_columns_are_shifted() -> None:
    row = {export.district_column(column): "1" for column in export.COUNT_COLUMNS}
    row |= {"cod_dep": "00", "cod_dis": "0", "hog12": "25", "hog13": "15", "hog6": "9"}
    district = export.read_districts([row], REGION)["0000"]
    assert (district["hog11"], district["hog12"]) == (25, 15)


@pytest.mark.parametrize(
    "change",
    [{"license": {"identifier": "other"}}, {"constraints_other": "Uso estadístico"}],
)
def test_a_changed_license_stops_the_export(tmp_path: Path, change: dict[str, Any]) -> None:
    entry = {
        "alternate": f"geonode:{export.BARRIOS.name}",
        "license": {"identifier": "public_domain"},
        "constraints_other": "",
        "attribution": "Instituto Nacional de Estadística",
        "date": "2025-12-17T12:43:00Z",
        "last_updated": "2026-03-25T12:04:38Z",
    }
    path = tmp_path / "barrios.json"
    path.write_text(json.dumps({"dataset": entry}), encoding="utf-8")
    assert export.read_metadata(path, export.BARRIOS)["last_modified"] == "2026-03-25"
    path.write_text(json.dumps({"dataset": entry | change}), encoding="utf-8")
    with pytest.raises(export.SourceLayerError, match="review the license"):
        export.read_metadata(path, export.BARRIOS)


def test_a_renumbered_dictionary_stops_the_export() -> None:
    rows = [(column.upper(), text) for column, text in export.DICTIONARY.items()]
    export.check_dictionary(rows)
    with pytest.raises(export.SourceLayerError, match="viv48"):
        export.check_dictionary([row for row in rows if row[0] != "VIV48"])


def test_every_published_column_is_in_the_reviewed_dictionary() -> None:
    names = {share.column for share in export.SHARES}
    names |= {column for share in export.SHARES for column in share.base}
    names |= {
        column
        for share in export.SHARES
        for _, _, extra in share.companions
        for column in extra
    }
    assert names <= set(export.DICTIONARY)


# Join and checks


def test_join_drops_only_the_area_digit() -> None:
    assert export.layer_code("00001064") == "0000064"
    layer = {export.layer_code(code): counts(pob1=index) for index, code in enumerate(CODES)}
    joined, summary = export.join_barrios(layer, CODES, REGION)
    assert [row["pob1"] for row in joined.values() if row] == list(range(68))
    assert list(joined) == CODES
    assert summary["matched"] == summary["rows"] == 68


def test_join_stops_on_an_unmatched_code_on_either_side() -> None:
    layer = {export.layer_code(code): counts() for code in CODES}
    with pytest.raises(export.SourceLayerError, match="without a boundary"):
        export.join_barrios(layer | {"0000999": counts()}, CODES, REGION)
    del layer["0000001"]
    with pytest.raises(export.SourceLayerError, match="without a row"):
        export.join_barrios(layer, CODES, REGION)


def test_join_stops_when_the_area_digit_is_needed() -> None:
    with pytest.raises(export.SourceLayerError, match="share a code"):
        export.join_barrios({"0101001": counts()}, ["01011001", "01016001"], REGION)


def test_parts_must_fit_their_denominator() -> None:
    export.check_parts({"0000001": counts()}, export.Report())
    for change in ({"pob4": 201}, {"hog6": 401}, {"viv16": 150}, {"viv48": 390}):
        with pytest.raises(export.SourceLayerError):
            export.check_parts({"0000001": counts(**change)}, export.Report())


def test_barrios_must_add_up_to_the_district() -> None:
    barrios = {"0000001": counts(), "0000002": counts(), "0000003": None}
    total = {column: 2 * value for column, value in counts().items()}
    assert export.check_districts(barrios, {"0000": total}, REGION, export.Report()) == {}
    total["viv48"] += 1
    with pytest.raises(export.SourceLayerError, match="district layer"):
        export.check_districts(barrios, {"0000": total}, REGION, export.Report())


# Rates

SOURCE = {
    "name": "INE",
    "url": "https://example.org/file",
    "publication_url": "https://example.org",
    "last_modified": "",
    "sha256": "",
}


def test_rates_use_people_households_or_dwellings() -> None:
    barrios: dict[str, export.Counts | None] = {code: counts() for code in CODES}
    barrios[NU_GUASU] = counts(pob1=0)
    barrios["00001001"] = None
    empty = dict.fromkeys(("viv2", "viv15", "viv16", "viv27", "viv36", "viv66"), 0)
    barrios["00001002"] = counts(**empty)
    built = {
        item["id"]: item
        for item in export.build_indicators(barrios, {"0000": counts()}, REGION, SOURCE)
    }
    assert built["population-aged-0-14"]["values"]["00001003"] == 20
    assert built["households-headed-by-women"]["values"]["00001003"] == 37.5
    internet = built["dwellings-with-internet"]
    assert internet["values"]["00001003"] == 50
    assert internet["missing"] == {
        "00001001": "not_published",
        "00001002": "not_applicable",
        NU_GUASU: "uninhabited",
    }
    assert "00001002" not in built["population-aged-0-14"]["missing"]
    walls = {item["id"]: item for item in built["dwellings-with-brick-walls"]["details"]}
    assert walls["not-reported"]["values"]["00001003"] == pytest.approx(100 * 8 / 38, abs=1e-3)
    # Dwellings that did not answer are outside the rate.
    assert walls["answered"]["values"]["00001003"] == 300
    assert built["dwellings-with-brick-walls"]["values"]["00001003"] == 80


def test_small_denominators_hide_the_rate_and_every_count() -> None:
    barrios: dict[str, export.Counts | None] = {code: counts() for code in CODES}
    few = {"viv16": 0, "viv27": 40, "viv36": 40, "viv66": 40}
    some = {"viv16": 0, "viv27": 100, "viv36": 100, "viv66": 100}
    barrios["00001005"] = counts(viv2=49, viv15=40, viv48=30, **few)
    barrios["00001006"] = counts(viv2=200, viv15=100, viv48=90, **some)
    built = {
        item["id"]: item
        for item in export.build_indicators(barrios, {"0000": counts()}, REGION, SOURCE)
    }
    for share in export.SHARES:
        item = built[share.id]
        # 00001006 is hidden too, or the city total would give 00001005 away.
        hidden = {"00001005", "00001006"} if share.base == export.DWELLINGS else set()
        assert item["missing"] == dict.fromkeys(hidden, "small_count")
        for detail in item["details"]:
            assert {code for code, value in detail["values"].items() if value is None} == hidden


def test_few_answers_hide_the_rate_even_with_enough_dwellings() -> None:
    barrios: dict[str, export.Counts | None] = {code: counts() for code in CODES}
    barrios["00001005"] = counts(viv15=30, viv16=10)
    built = {
        item["id"]: item
        for item in export.build_indicators(barrios, {"0000": counts()}, REGION, SOURCE)
    }
    assert built["dwellings-with-brick-walls"]["missing"]["00001005"] == "small_count"
    assert built["dwellings-with-tile-floors"]["missing"] == {}


def test_an_empty_cell_hides_only_the_rates_that_need_it() -> None:
    barrios: dict[str, export.Counts | None] = {code: counts() for code in CODES}
    partial = counts()
    del partial["viv64"]
    barrios["00001009"] = partial
    built = export.build_indicators(barrios, {"0000": counts()}, REGION, SOURCE)
    affected = {item["id"] for item in built if item["missing"]}
    assert affected == {"dwellings-cooking-with-gas", "dwellings-cooking-with-electricity"}


# Published files


@pytest.mark.parametrize("indicator_id", sorted(SHARES))
def test_published_rate_matches_its_counts_and_the_city(indicator_id: str) -> None:
    indicator = published(indicator_id)
    share = SHARES[indicator_id]
    total_id = export.BASES[share.base][0]
    base_id = "answered" if share.answered_only else total_id
    details = {item["id"]: item["values"] for item in indicator["details"]}
    assert indicator["missing"] == {NU_GUASU: "uninhabited"}
    assert all(values[NU_GUASU] is None for values in details.values())
    inhabited = [code for code in CODES if code != NU_GUASU]
    for code in inhabited:
        rate = 100 * details["count"][code] / details[base_id][code]
        assert indicator["values"][code] == pytest.approx(rate, abs=1e-3)
    city = [sum(details[name][code] for code in inhabited) for name in ("count", base_id)]
    assert indicator["reference"]["value"] == pytest.approx(100 * city[0] / city[1], abs=1e-3)
    total = sum(details[total_id][code] for code in inhabited)
    assert total == {"residents": 462241, "households": 133620, "dwellings": 129806}[total_id]
    if share.answered_only:
        for code in inhabited:
            gap = 100 * (1 - details["answered"][code] / details[total_id][code])
            assert details["not-reported"][code] == pytest.approx(gap, abs=1e-3)


def test_residents_match_the_population_table() -> None:
    residents = published("population-total")["values"]
    details = {item["id"]: item for item in published("population-aged-0-14")["details"]}
    assert details["residents"]["values"] == residents


def test_age_groups_and_household_types_add_up_to_100() -> None:
    for group in ("Age groups", "Household type"):
        members = [published(share.id) for share in export.SHARES if share.group == group]
        for code in CODES:
            if code != NU_GUASU:
                total = sum(item["values"][code] for item in members)
                assert total == pytest.approx(100, abs=0.01)


def test_indicators_state_the_layer_license_and_columns() -> None:
    for share in export.SHARES:
        indicator = published(share.id)
        assert indicator["license"] == export.LICENSE
        assert share.column.upper() in indicator["source"]["table"]


def test_report_records_the_join_checks_license_and_exclusions() -> None:
    report = published_report()
    assert report["indicators"] == [share.id for share in export.SHARES]
    assert (report["join"]["rows"], report["join"]["matched"]) == (68, 68)
    assert report["join"]["layer_codes_without_boundary"] == []
    assert report["areas_without_data"] == {"uninhabited": [NU_GUASU]}
    assert report["districts_with_other_totals"] == {}
    assert all(check["ok"] for check in report["checks"])
    assert report["license"]["use_note"] == export.USE_NOTE
    assert {source["license"] for source in report["sources"][:2]} == {"public_domain"}
    assert report["variables_left_out"]


# Published national files


COUNTRY = ROOT / "public" / "data" / "paraguay" / "indicators"


@pytest.fixture(scope="module")
def national() -> dict[str, dict[str, Any]]:
    folder = COUNTRY / "values" / "neighborhood"
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8")) for path in folder.glob("*.json")
    }


@pytest.fixture(scope="module")
def country_report() -> dict[str, Any]:
    path = COUNTRY / "reports" / "ine-barrio-layer.json"
    return json.loads(path.read_text(encoding="utf-8"))


def hidden_in(indicator: dict[str, Any]) -> set[str]:
    return {code for code, text in indicator["missing"].items() if text == "small_count"}


def details_of(indicator: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["id"]: item["values"] for item in indicator["details"]}


def test_every_visible_national_rate_has_a_large_enough_base(
    national: dict[str, dict[str, Any]], country_report: dict[str, Any]
) -> None:
    for share in export.SHARES:
        indicator = national[share.id]
        details = details_of(indicator)
        base = details["answered" if share.answered_only else export.BASES[share.base][0]]
        assert len(indicator["values"]) == 7994
        for code, value in indicator["values"].items():
            if value is None:
                assert all(values[code] is None for values in details.values())
            else:
                assert base[code] >= export.MIN_RATE_BASE
                assert value == pytest.approx(100 * details["count"][code] / base[code], abs=1e-3)
        assert country_report["hidden_areas"][share.id] == len(hidden_in(indicator))


def test_areas_with_many_missing_answers_get_the_shared_caution(
    national: dict[str, dict[str, Any]],
) -> None:
    for share in export.SHARES:
        for indicator in (national[share.id], published(share.id)):
            gaps = details_of(indicator).get("not-reported", {})
            high = [value for value in gaps.values() if (value or 0) > export.NOT_REPORTED_LIMIT]
            expected = {
                "detail": "not-reported",
                "limit": export.NOT_REPORTED_LIMIT,
                "label": "More than 10% did not answer",
            }
            flagged = share.answered_only and bool(high)
            assert indicator.get("reliability") == (expected if flagged else None)


def test_no_national_file_shows_the_size_that_another_hides(
    national: dict[str, dict[str, Any]],
) -> None:
    for base in {share.base for share in export.SHARES}:
        members = [share for share in export.SHARES if share.base == base]
        size = export.BASES[base][0]
        hidden = {
            code
            for share in members
            if not share.answered_only
            for code in hidden_in(national[share.id])
        }
        for share in members:
            shown = details_of(national[share.id])[size]
            assert all(shown[code] is None for code in hidden), share.id


def test_no_district_leaves_a_single_hidden_area(national: dict[str, dict[str, Any]]) -> None:
    for share in export.SHARES:
        indicator = national[share.id]
        areas = Counter(code[:4] for code in indicator["values"])
        hidden = Counter(code[:4] for code in hidden_in(indicator))
        assert all(count > 1 or areas[district] == 1 for district, count in hidden.items())


def test_redatam_hides_the_same_areas(national: dict[str, dict[str, Any]]) -> None:
    residents = hidden_in(national["population-aged-0-14"])
    households = hidden_in(national["households-headed-by-women"])
    ages = [item for name, item in national.items() if name.startswith("share-aged-")]
    needs = [item for name, item in national.items() if name.startswith("nbi-")]
    assert ages and needs
    assert all(hidden_in(item) == residents for item in ages)
    assert all(hidden_in(item) == households for item in needs)


def test_districts_get_only_the_shares_without_a_printed_table(
    country_report: dict[str, Any],
) -> None:
    folder = COUNTRY / "values" / "district"
    added = country_report["district_indicators"]
    assert added == [share.id for share in export.SHARES if share.published is None]
    assert len(added) + len(export.DISTRICT_TABLES) == len(export.SHARES)
    for share_id, (table_id, _) in export.DISTRICT_TABLES.items():
        assert not (folder / f"{share_id}.json").exists()
        assert (folder / f"{table_id}.json").is_file()
    for share_id in added:
        indicator = json.loads((folder / f"{share_id}.json").read_text(encoding="utf-8"))
        assert len(indicator["values"]) == 263 and indicator["missing"] == {}


def test_national_report_has_the_reviewed_join(country_report: dict[str, Any]) -> None:
    join = country_report["join"]
    assert (join["rows"], join["matched"], len(join["rows_without_values"])) == (7995, 7994, 23)
    assert join["layer_codes_without_boundary"] == ["0701350"]
    assert len(country_report["districts_with_other_totals"]) == 8
    assert all(check["ok"] for check in country_report["checks"])
