"""Tests for the REDATAM census extraction. They need no network and no census files."""

from __future__ import annotations

import http.client
import io
import json
import sys
import urllib.error
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import indicator_format
from scripts.redatam import (
    areas,
    catalog,
    client,
    extract,
    geoportal,
    indicators,
    publish,
    tables,
    tidy,
    validate,
)


def frequency(name: str, dimensions: list[tuple[str, dict[int, str]]], data: list[int | None]):
    return {
        "name": name,
        "metadata": {
            "dimensions": [
                {
                    "name": label,
                    "total": len(values),
                    "values": list(values),
                    "labels": list(values.values()),
                }
                for label, values in dimensions
            ]
        },
        "data": data,
    }


ANSWERS = {1: "Sí", 6: "No", 9: "No especificado"}


# Client


class FakeService:
    def __init__(self, answers: list[Any]) -> None:
        self.answers = answers
        self.requests: list[Any] = []

    def __call__(self, request: Any, timeout: float) -> io.BytesIO:
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(json.dumps(answer).encode())


def test_client_sends_the_portal_request_and_waits_between_programs() -> None:
    executed = {"redsessionid": "abc", "outputs": [{"name": "T0", "file": "t0.json"}]}
    service = FakeService([executed, {"data": [1]}, executed, {"data": [2]}])
    waits: list[float] = []
    redatam = client.RedatamClient(pause_seconds=4, opener=service, sleep=waits.append)

    assert redatam.run("RUNDEF Job\n  TABLE T0") == {"T0": {"data": [1]}}
    assert 4 not in waits
    redatam.run("RUNDEF Job")
    assert 4 in waits
    body = json.loads(service.requests[0].data)
    assert body == {"alias": "cen22", "display": False, "spc": "RUNDEF Job TABLE T0"}
    assert service.requests[1].full_url.endswith("/files/abc/t0.json")


def test_client_does_not_repeat_a_rejected_program() -> None:
    error = urllib.error.HTTPError("url", 500, "error", {}, io.BytesIO(b"SE_0206"))  # type: ignore[arg-type]
    service = FakeService([error])
    with pytest.raises(client.RedatamError, match="SE_0206"):
        client.RedatamClient(opener=service, sleep=lambda _: None).run("bad")
    assert len(service.requests) == 1


def test_client_retries_a_lost_connection() -> None:
    lost = http.client.IncompleteRead(b"", 10)
    service = FakeService([lost, urllib.error.URLError("down"), {"redsessionid": "a", "outputs": []}])
    assert client.RedatamClient(opener=service, sleep=lambda _: None).run("x") == {}


# Catalog


def test_catalog_is_consistent() -> None:
    assert len(catalog.TABLES_BY_ID) == len(catalog.TABLES)
    themes = {theme["id"] for theme in indicator_format.THEMES}
    for table in catalog.TABLES:
        assert indicator_format.ID_PATTERN.match(table.id)
        assert table.theme in themes
        assert table.entity in catalog.ENTITIES
        assert table.universe
        for variable in table.labels:
            assert any(f"DEFINE {variable} AS" in define for define in table.defines)
        assert table.min_age is None or table.min_age in catalog.AGE_BAND_STARTS
        program = catalog.table_program(table)
        assert "SELECTION" not in program
        assert program.count("TABLE ") == 3


@pytest.mark.parametrize(
    ("label", "status"),
    [
        ("No", catalog.VALID),
        ("No tiene baño", catalog.VALID),
        ("No cocina", catalog.VALID),
        ("No especificado", catalog.NOT_REPORTED),
        ("No informó cantidad de hijos", catalog.NOT_REPORTED),
        ("Condición de actividad no informada", catalog.NOT_REPORTED),
        ("IGNORADO", catalog.NOT_REPORTED),
        ("No investigado censo indígena", catalog.NOT_INVESTIGATED),
        ("Not asked in the indigenous census", catalog.NOT_INVESTIGATED),
    ],
)
def test_category_status(label: str, status: str) -> None:
    assert catalog.category_status(label) == status


# Areas


def test_crosswalk_drops_only_the_area_digit() -> None:
    assert areas.redatam_code(1) == "0000001"
    assert areas.build_crosswalk(["00001001", "01026410"]) == {
        "0000001": "00001001",
        "0102410": "01026410",
    }


def test_crosswalk_refuses_ambiguous_codes() -> None:
    with pytest.raises(areas.CrosswalkError, match="matches both"):
        areas.build_crosswalk(["01021410", "01026410"])
    with pytest.raises(areas.CrosswalkError, match="8 digits"):
        areas.build_crosswalk(["0102410"])


def test_places_that_redatam_lacks_use_the_geoportal_population() -> None:
    assert areas.area_status(True, 3) == "populated"
    assert areas.area_status(False, 0, 0) == "no_residents"
    assert areas.area_status(False, 0, None) == "not_in_redatam"


def test_geoportal_codes_recover_their_leading_zeros() -> None:
    row = {"cod_dep": "05", "cod_dis": "1", "cod_bar_lo": "10"}
    assert geoportal.layer_code(row) == "0501010"
    assert geoportal.number("") is None
    assert geoportal.number("0.0") == 0


def test_geoportal_themes_are_only_queried_for_asuncion() -> None:
    national = extract.programs_for("national")
    assert "education-level" in national
    assert "has-internet" not in national
    assert "has-internet" in extract.programs_for("asuncion")
    assert not any(
        catalog.TABLES_BY_ID[item.table].in_geoportal for item in indicators.DEFINITIONS
    )


# Tables


def test_marginals_reveal_withheld_cells() -> None:
    barrios = {1: "A", 2: "B"}
    by_area = frequency("B", [("REDCODEN", barrios), ("P17", ANSWERS)], [5, 1, None, 7, 2, None])
    assert tables.check_marginals(by_area, frequency("O", [("P17", ANSWERS)], [12, 3, None])) == []
    problems = tables.check_marginals(by_area, frequency("O", [("P17", ANSWERS)], [12, 4, None]))
    assert len(problems) == 1


# Tidy


LABELS = {1: "Sí", 6: "No", 8: "No investigado censo indígena", 9: "No especificado"}


@pytest.mark.parametrize(
    ("counts", "status", "persons", "reason"),
    [
        ({(1,): 3}, "populated", 9, ""),
        ({}, "not_in_redatam", 0, "not_published"),
        ({}, "no_residents", 0, "uninhabited"),
        ({}, "populated", 9, "not_applicable"),
        ({(8,): 4}, "populated", 9, "not_investigated"),
        ({(9,): 4}, "populated", 9, "not_reported"),
        ({(1,): 1, (8,): 4}, "populated", 9, ""),
    ],
)
def test_missing_reasons(
    counts: dict[tuple[int, ...], int], status: str, persons: int, reason: str
) -> None:
    summary = tidy.summarize(counts, LABELS, status=status, persons=persons, entity_total=9)
    assert summary.missing_reason == reason


def test_zero_is_written_only_where_the_question_was_answered() -> None:
    counts = {"answered": Counter({(1,): 3}), "not_asked": Counter({(8,): 4})}
    summaries = {
        code: tidy.summarize(item, LABELS, status="populated", persons=9, entity_total=9)
        for code, item in counts.items()
    }
    rows = {
        (area, code): (count, reason)
        for area, code, count, reason in tidy.tidy_rows(counts, counts, [LABELS], summaries)
    }
    assert rows["answered", 6] == (0, "")
    assert rows["not_asked", 6] == ("", "not_investigated")
    assert rows["not_asked", 8] == (4, "")


def test_language_non_speakers_come_from_the_census_that_asked() -> None:
    ages = {
        "0000001": Counter({(1, 2): 5, (1, 40): 10, (2, 40): 3}),
        "0000002": Counter({(2, 40): 6}),
    }
    counts = {"0000001": Counter({(1,): 7})}
    assert tidy.add_implicit_no(counts, tidy.persons_from(ages, 3, 1)) == []
    tidy.add_not_asked(counts, tidy.persons_from(ages, 3, 2))
    assert counts["0000001"] == {(1,): 7, (0,): 3, (tidy.NOT_ASKED_CODE,): 3}
    assert counts["0000002"] == {(tidy.NOT_ASKED_CODE,): 6}


def test_implicit_no_reports_a_wrong_universe() -> None:
    assert tidy.add_implicit_no({"a": Counter({(1,): 7})}, {"a": 5})


def test_load_table_separates_codes_without_official_barrio(tmp_path: Path) -> None:
    table = catalog.TABLES_BY_ID["household-deaths"]
    barrios = {1: "A", 112000: ""}
    extract.write_gzip_json(
        tmp_path / "national" / "household-deaths.json.gz",
        {
            "tables": {
                "BYBARRIO": frequency(
                    "B", [("REDCODEN", barrios), ("V17A", ANSWERS)], [5, 1, None, 2, None, None]
                ),
                "OVERALL": frequency("O", [("V17A", ANSWERS)], [7, 1, None]),
                "UNIVERSE": frequency(
                    "U",
                    [("TIPO", {1: "N"}), ("V01", {11: "Casa"}), ("V02", {1: "P"}),
                     ("V17A", ANSWERS)],
                    [7, 1, None],
                ),
            }
        },
    )
    result = tidy.load_table(tmp_path, table, {"0000001": "00001001"}, None)
    assert result.problems == []
    assert result.counts == {"00001001": {(1,): 5, (6,): 1}}
    assert result.unmatched == {"0112000": {(1,): 2}}
    assert result.observed_universe["cases_by_v01"] == {11: 8}


def test_raw_files_are_reproducible(tmp_path: Path) -> None:
    for name in ("a", "b"):
        extract.write_gzip_json(tmp_path / name, {"ñ": [1, None]})
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()
    assert extract.read_gzip_json(tmp_path / "a") == {"ñ": [1, None]}


# Published tables


def test_published_rows_match_district_names_without_accents() -> None:
    rows = [
        (None, "Distrito", "Total"),
        (None, "Total", 12),
        (None, "Yby Yaú", 7),
        (None, "Azote'y", "-"),
        (None, "Fuente: INE.", None),
    ]
    names = {areas.plain("YBY YAÚ"): "0107", areas.plain("AZOTE'Y"): "0108"}
    assert validate.published_rows(rows, names, (2,)) == {"0107": [7.0], "0108": [0.0]}
    with pytest.raises(validate.PublishedTableError, match="official district"):
        validate.published_rows([*rows[:3], (None, "Otro", 1)], names, (2,))
    with pytest.raises(validate.PublishedTableError, match="absent"):
        validate.published_rows(rows[:3], names, (2,))
    unknown = (None, "Distrito no informado", 3)
    urban = (None, "Urbana", 12)
    found = validate.published_rows([*rows[:4], unknown, urban, (None, "Otro", 1)], names, (2,))
    assert set(found) == {"0107", "0108"}


def test_reviewed_district_spelling() -> None:
    names = {areas.plain("TTE. 1° MANUEL IRALA FERNÁNDEZ"): "1507"}
    rows = [(None, "Total", 5), (None, "Tte. 1ro Manuel Irala Fernández", 5)]
    found = validate.published_rows(rows, names, (2,), validate.DISTRICT_ALIASES)
    assert found == {"1507": [5.0]}


def test_subset_universes_are_not_rebuilt_from_ages() -> None:
    assert catalog.TABLES_BY_ID["arrival-period"].min_age is None
    assert catalog.TABLES_BY_ID["birthplace"].min_age == 0


# Indicators


def test_definitions_use_known_tables_themes_and_units() -> None:
    ids = [definition.id for definition in indicators.DEFINITIONS]
    assert len(ids) == len(set(ids))
    for definition in indicators.DEFINITIONS:
        assert indicator_format.ID_PATTERN.match(definition.id)
        assert definition.unit in indicator_format.UNITS
        positions = {*definition.part, *(definition.base or {})}
        assert max(positions, default=0) < len(catalog.TABLES_BY_ID[definition.table].variables)


def test_non_answers_are_left_out_of_the_base() -> None:
    definition = next(item for item in indicators.DEFINITIONS if item.id == "households-with-death-2021")
    statuses = {code: catalog.category_status(label) for code, label in LABELS.items()}
    item = indicators.estimate(definition, {(1,): 30, (6,): 10, (9,): 60}, statuses)
    assert (item.value, item.base, item.cases, item.not_reported) == (75, 40, 30, 60)
    assert indicators.estimate(definition, {(9,): 60}, statuses).value is None


def test_migration_counts_only_usual_residents() -> None:
    statuses = {1: catalog.VALID, 2: catalog.VALID, 3: catalog.VALID, 9: catalog.NOT_REPORTED}
    counts = {
        (1, 1): 80, (2, 1): 15, (3, 1): 5, (9, 1): 10,
        (2, 2): 300, (3, 3): 40, (9, 2): 7,
        (1, 9): 4, (9, 9): 6,
    }
    for indicator_id, cases in (
        ("born-abroad", 5), ("born-in-other-district", 15), ("moved-since-2017", 20),
    ):
        definition = next(item for item in indicators.DEFINITIONS if item.id == indicator_id)
        item = indicators.estimate(definition, counts, statuses)
        # Visitors are left out; an unknown residence is a non-answer.
        assert (item.base, item.cases, item.not_reported) == (100, cases, 20)


@pytest.mark.parametrize(
    ("indicator_id", "missing", "exact", "note"),
    [
        ("households-with-death-2021", 52, True,
         "52 households (0.04%) did not answer and are left out."),
        ("labor-force-participation", 6, True,
         "6 people (under 0.01%) did not answer and are left out."),
        ("illiteracy-15-plus", 13_000, False, "9.1% of people did not answer and are left out."),
    ],
)
def test_unanswered_cases_are_always_stated(
    indicator_id: str, missing: int, exact: bool, note: str
) -> None:
    definition = next(item for item in indicators.DEFINITIONS if item.id == indicator_id)
    entity = "households" if indicator_id.startswith("households") else "people"
    overall = indicators.Estimate(5.0, 130_000, 6_500, missing)
    assert indicators.unanswered_note(definition, overall, entity, exact) == note


def test_unemployment_uses_the_adult_labor_force() -> None:
    definition = next(item for item in indicators.DEFINITIONS if item.id == "unemployment-rate")
    statuses = {code: catalog.VALID for code in (1, 2, 3)}
    counts = {(1, 2): 90, (2, 2): 10, (3, 2): 500, (2, 1): 50}
    assert indicators.estimate(definition, counts, statuses).value == 10


@pytest.mark.parametrize(
    ("base", "cases", "sensitive", "reason"),
    [
        (49, 20, False, "small_base"),
        (50, 1, False, None),
        (99, 50, True, "small_base"),
        (100, 4, True, "few_cases"),
        (100, 0, True, None),
        (100, 5, True, None),
    ],
)
def test_minimum_count_rule(base: int, cases: int, sensitive: bool, reason: str | None) -> None:
    item = indicators.Estimate(1.0, base, cases, 0)
    assert indicators.disclosure_reason(item, sensitive) == reason


ASUNCION_CODES = indicator_format.area_codes("asuncion-neighborhood")
SOURCE = {
    "name": "INE", "table": "REDATAM", "url": indicators.QUERY_URL,
    "publication_url": client.PORTAL_URL, "last_modified": "", "sha256": "0",
}


def payload_for(
    indicator_id: str, counts: dict[str, Counter[Any]], statuses: dict[int, str]
) -> dict[str, Any]:
    definition = next(item for item in indicators.DEFINITIONS if item.id == indicator_id)
    overall = indicators.estimate(
        definition, indicators.total_counts(counts.values()), statuses
    )
    return indicators.build_payload(
        definition, "asuncion-neighborhood", counts, {ASUNCION_CODES[0]: "uninhabited"},
        statuses, SOURCE, "Asunción", overall, "2026-12-29",
    )


def test_hidden_areas_lose_every_number() -> None:
    counts = {
        code: Counter({(1,): index % 7, (2,): 90 + index})
        for index, code in enumerate(ASUNCION_CODES)
    }
    counts[ASUNCION_CODES[0]] = Counter()
    payload = payload_for(
        "indigenous-residents", counts, {1: catalog.VALID, 2: catalog.VALID}
    )
    built = indicator_format.build_indicator(**payload["build_indicator"])
    publish.check_hidden_areas(payload, built)
    hidden = {code for code, reason in built["missing"].items() if reason == "small_count"}
    small = {
        code for code, item in counts.items()
        if item and (item.total() < 100 or 0 < item[(1,)] < 5)
    }
    assert hidden == small
    assert built["missing"][ASUNCION_CODES[0]] == "uninhabited"
    assert all(detail["values"][code] is None for detail in built["details"] for code in hidden)
    assert built["reference"]["value"] == round(built["reference"]["value"], built["decimals"])
    assert any(value == 0 for value in built["values"].values())

    built["details"][0]["values"][min(hidden)] = 3
    with pytest.raises(indicator_format.IndicatorFormatError, match="reveals the hidden area"):
        indicator_format.validate_indicator(built)


def test_high_non_response_is_a_visible_warning() -> None:
    statuses = {1: catalog.VALID, 9: catalog.VALID, 99: catalog.NOT_REPORTED}
    answers = {code: Counter({(1, 2): 100, (9, 2): 100}) for code in ASUNCION_CODES[1:]}
    quiet = {ASUNCION_CODES[0]: Counter(), **answers}
    assert payload_for("elementary-occupations", quiet, statuses)["build_indicator"][
        "warning"
    ] is None
    loud = {code: item + Counter({(99, 2): 100 if item else 0}) for code, item in quiet.items()}
    arguments = payload_for("elementary-occupations", loud, statuses)["build_indicator"]
    assert "33% of employed residents aged 15 and over did not answer" in arguments["warning"]
    assert any("67 of 67 neighborhoods" in note for note in arguments["notes"])
    assert arguments["reliability"] == {
        "detail": "not-answered", "limit": 20, "label": "More than 20% did not answer",
    }
    not_answered = next(item for item in arguments["details"] if item["id"] == "not-answered")
    assert not_answered["values"][ASUNCION_CODES[1]] == 33.3


# Published files


def published_indicator(indicator_id: str) -> dict[str, Any]:
    folder = indicator_format.indicators_dir("asuncion") / "values" / "neighborhood"
    return json.loads((folder / f"{indicator_id}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("definition", indicators.DEFINITIONS, ids=lambda item: item.id)
def test_published_values_match_their_counts(definition: indicators.Definition) -> None:
    indicator = published_indicator(definition.id)
    details = {item["id"]: item["values"] for item in indicator["details"]}
    sensitive = catalog.TABLES_BY_ID[definition.table].sensitive
    for code, value in indicator["values"].items():
        if value is None:
            assert indicator["missing"][code] in {"uninhabited", "small_count"}
            assert all(values[code] is None for values in details.values())
            continue
        base = details["base"][code]
        assert base >= (100 if sensitive else 50)
        if not definition.mean:
            cases = details["cases"][code]
            assert value == pytest.approx(cases / base * 100, abs=1e-4)
            assert not sensitive or cases == 0 or cases >= 5
    assert indicator["notes"][0].startswith("Universe: ")
    assert indicator["missing"]["00001064"] == "uninhabited"


def test_city_total_does_not_reveal_the_hidden_counts() -> None:
    """Even with the exact population, the rounded city rate allows any count from 1 to 4."""
    residents = published_indicator("population-total")["values"]
    population = sum(value for value in residents.values() if value)
    checked = 0
    for definition in indicators.DEFINITIONS:
        indicator = published_indicator(definition.id)
        hidden = [code for code, reason in indicator["missing"].items() if reason == "small_count"]
        if not hidden:
            continue
        checked += 1
        cases = next(item["values"] for item in indicator["details"] if item["id"] == "cases")
        visible = sum(value for value in cases.values() if value)
        half_step = 10 ** -indicator["decimals"] / 2
        rate = indicator["reference"]["value"]
        assert (rate - half_step) / 100 * population <= visible + len(hidden)
        assert (rate + half_step) / 100 * population >= visible + 4 * len(hidden)
    assert checked == 1


def test_report_omits_city_counts_of_tables_with_hidden_areas() -> None:
    path = indicator_format.indicators_dir("asuncion") / "reports" / "redatam-asuncion.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    hidden = {item["id"] for item in report["indicators"] if item["hidden_by_small_count"]}
    tables = {item.table for item in indicators.DEFINITIONS if item.id in hidden}
    assert hidden == {"indigenous-residents"}
    assert not tables & {check["table"] for check in report["city_checks"]}


def test_only_occupation_and_industry_carry_the_warning() -> None:
    warned = {
        definition.table for definition in indicators.DEFINITIONS
        if published_indicator(definition.id).get("warning")
    }
    assert warned == {"occupation", "industry"}


@pytest.mark.parametrize(
    ("region", "level"),
    [("asuncion", "neighborhood"), ("paraguay", "neighborhood"), ("paraguay", "district")],
)
def test_every_map_with_high_non_response_has_an_open_caution(region: str, level: str) -> None:
    folder = indicator_format.indicators_dir(region) / "values" / level
    geography = f"{region}-{level}"
    cautions = 0
    for indicator_id in publish.mapped_ids(geography):
        indicator = json.loads((folder / f"{indicator_id}.json").read_text(encoding="utf-8"))
        shares = next(
            (item["values"] for item in indicator.get("details", [])
             if item["id"] == "not-answered"), {},
        )
        high = [code for code, share in shares.items() if share is not None and share > 20]
        assert bool(high) == ("reliability" in indicator), indicator_id
        if high:
            cautions += 1
            assert indicator["reliability"]["detail"] == "not-answered"
            nouns = "districts" if level == "district" else "neighborhoods"
            assert any(
                f" {len(high):,} of " in note and nouns in note for note in indicator["notes"]
            )
    assert cautions > 10


def test_migration_maps_match_the_count_of_usual_residents() -> None:
    """Checked against REDATAM by district of usual residence, for people counted at home."""
    expected = {"born-abroad": 4.6529, "born-in-other-district": 22.3416,
                "moved-since-2017": 9.5194}
    for indicator_id, value in expected.items():
        indicator = published_indicator(indicator_id)
        assert indicator["reference"]["value"] == value
        assert "usual residents" in indicator["description"]
        assert any("Visitors are left out" in note for note in indicator["notes"])


def test_deaths_map_states_the_households_left_out() -> None:
    notes = published_indicator("households-with-death-2021")["notes"]
    assert "52 households (0.04%) did not answer and are left out." in notes


def test_no_two_neighborhood_indicators_show_the_same_measure() -> None:
    """Exports from different sources must not publish one measure under two ids."""
    folder = indicator_format.indicators_dir("asuncion") / "values" / "neighborhood"
    seen: dict[tuple[Any, ...], str] = {}
    for path in sorted(folder.glob("*.json")):
        indicator = json.loads(path.read_text(encoding="utf-8"))
        key = tuple(
            None if value is None else round(value, 1)
            for _, value in sorted(indicator["values"].items())
        )
        assert key not in seen, f"{path.stem} repeats {seen.get(key)}"
        seen[key] = path.stem


# National neighborhoods and districts


def test_cover_hides_the_next_smallest_area_of_the_same_district() -> None:
    sizes = {"a1": 10, "a2": 60, "a3": 900, "b1": 20, "b2": 40, "c1": 500}
    parents = {area: area[0] for area in sizes}
    cover = indicators.cover_hidden({"a1", "b1", "b2"}, sizes, parents, indicators.enough_answers)
    assert cover == {"a2"}


def test_hidden_zeros_need_no_cover() -> None:
    sizes = {"a1": 0, "a2": 700}
    parents = dict.fromkeys(sizes, "a")
    assert not indicators.cover_hidden({"a1"}, sizes, parents, indicators.enough_cases)


@pytest.mark.parametrize(
    ("cases", "safe"),
    [
        ([3], False),
        ([1, 1], False),
        ([4, 4, 4], False),
        ([1, 3], True),
        ([0, 1], True),
    ],
)
def test_hidden_cases_must_fit_more_than_one_split(cases: list[int], safe: bool) -> None:
    assert indicators.enough_cases(cases) is safe


def test_a_lone_hidden_area_gets_cover_only_where_district_totals_are_public() -> None:
    estimates = {
        "a1": indicators.Estimate(1.0, 200, 2, 0),
        "a2": indicators.Estimate(5.0, 200, 10, 0),
        "a3": indicators.Estimate(50.0, 200, 100, 0),
    }
    assert indicators.hidden_areas(estimates, True, {}) == {"a1": "few_cases"}
    parents = dict.fromkeys(estimates, "a")
    assert indicators.hidden_areas(estimates, True, parents) == {"a1": "few_cases", "a2": "cover"}


def paraguay_indicator(level: str, indicator_id: str) -> dict[str, Any]:
    folder = indicator_format.indicators_dir("paraguay") / "values" / level
    return json.loads((folder / f"{indicator_id}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("indicator_id", publish.mapped_ids("paraguay-neighborhood"))
def test_national_neighborhoods_follow_the_minimum_count_rule(indicator_id: str) -> None:
    definition = next(item for item in indicators.DEFINITIONS if item.id == indicator_id)
    sensitive = catalog.TABLES_BY_ID[definition.table].sensitive
    indicator = paraguay_indicator("neighborhood", indicator_id)
    details = {item["id"]: item["values"] for item in indicator["details"]}
    assert len(indicator["values"]) == 7994
    hidden: Counter[str] = Counter()
    for code, value in indicator["values"].items():
        if value is None:
            assert all(values[code] is None for values in details.values())
            hidden[code[:4]] += indicator["missing"][code] == "small_count"
            continue
        assert details["base"][code] >= (100 if sensitive else 50)
        if not definition.mean:
            cases = details["cases"][code]
            assert value == pytest.approx(cases / details["base"][code] * 100, abs=1e-4)
            assert not sensitive or cases == 0 or cases >= 5
    if not sensitive:
        # The sensitive table can leave one area alone when it has zero cases.
        assert 1 not in hidden.values()


@pytest.mark.parametrize("indicator_id", publish.mapped_ids("paraguay-district"))
def test_district_files_cover_every_district(indicator_id: str) -> None:
    indicator = paraguay_indicator("district", indicator_id)
    assert len(indicator["values"]) == 263
    assert "REDATAM" in indicator["source"]["table"]
    assert any(note.startswith("Counted with INE's public REDATAM") for note in indicator["notes"])


def test_district_indigenous_rate_does_not_give_the_number_of_cases() -> None:
    indicator = paraguay_indicator("district", "indigenous-residents")
    assert [item["id"] for item in indicator["details"]] == ["base"]
    assert all(value is None or value == round(value, 1) for value in indicator["values"].values())


def test_deaths_are_not_mapped_for_national_neighborhoods() -> None:
    assert indicators.DEATHS not in publish.mapped_ids("paraguay-neighborhood")
    assert indicators.DEATHS in publish.mapped_ids("paraguay-district")
    folder = indicator_format.indicators_dir("paraguay") / "values" / "neighborhood"
    assert not [path for path in folder.glob("*.json") if "death" in path.stem]


def test_no_two_district_indicators_show_the_same_measure() -> None:
    """Two sources round differently, so near-equal maps count as the same measure."""
    folder = indicator_format.indicators_dir("paraguay") / "values" / "district"
    files = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))]
    ours = set(publish.mapped_ids("paraguay-district"))
    for indicator in (item for item in files if item["id"] in ours):
        for other in files:
            if other["id"] == indicator["id"] or other["unit"] != indicator["unit"]:
                continue
            pairs = [
                (value, other["values"].get(code))
                for code, value in indicator["values"].items() if value is not None
            ]
            differences = [abs(a - b) for a, b in pairs if b is not None]
            assert not differences or max(differences) > 0.5, (indicator["id"], other["id"])


def test_large_files_keep_one_line_per_field(tmp_path: Path) -> None:
    indicator = paraguay_indicator("neighborhood", "share-aged-00-04")
    path = tmp_path / "values" / "x.json"
    indicator_format.write_indicator(path, indicator)
    text = path.read_text(encoding="utf-8")
    assert json.loads(text) == indicator
    assert len(text.splitlines()) == len(indicator) + 2


def test_index_has_what_the_map_needs_for_tiled_areas() -> None:
    index = json.loads(
        (indicator_format.indicators_dir("paraguay") / "index.json").read_text(encoding="utf-8")
    )
    geography = next(
        item for item in index["geographies"] if item["id"] == "paraguay-neighborhood"
    )
    assert geography["vector_tiles"] == {"source_layer": "barrios", "min_zoom": 6}
    parents = {code[:4] for code in indicator_format.area_codes("paraguay-neighborhood")}
    assert parents <= set(geography["parent_names"])
    assert "area_index" not in geography
