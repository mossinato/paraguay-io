"""Check the indicator format rules and every published indicator file."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import indicator_format as fmt  # noqa: E402

REGIONS = sorted(
    path.parent.parent.name for path in fmt.PUBLIC_DATA_DIR.glob("*/indicators/index.json")
)
CODES = fmt.area_codes("paraguay-department")


def make_indicator(**changes: Any) -> dict[str, Any]:
    values: dict[str, float | None] = {code: float(i) for i, code in enumerate(CODES)}
    values[CODES[0]] = None
    arguments: dict[str, Any] = {
        "indicator_id": "test-rate",
        "label": "Test rate",
        "description": "Share of test cases.",
        "theme": "population",
        "geography": "paraguay-department",
        "unit": "percent",
        "decimals": 1,
        "year": 2022,
        "basis": "census",
        "source": {
            "name": "INE",
            "table": "Cuadro 1",
            "url": "https://www.ine.gov.py/file.xlsx",
            "publication_url": "https://www.ine.gov.py/",
            "last_modified": "",
            "sha256": "0",
        },
        "values": values,
        "missing": {CODES[0]: "not_published"},
        "breaks": [5, 10],
    }
    return fmt.build_indicator(**{**arguments, **changes})


def test_valid_indicator_keeps_missing_apart_from_zero() -> None:
    indicator = make_indicator()
    assert indicator["values"][CODES[0]] is None
    assert indicator["values"][CODES[1]] == 1


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda item: item["values"].pop(CODES[3]), "must list every area"),
        (lambda item: item["values"].update({"99": 1}), "must list every area"),
        (lambda item: item["missing"].clear(), "without a known missing reason"),
        (lambda item: item["missing"].update({CODES[1]: "suppressed"}), "both a value"),
        (lambda item: item["values"].update({CODES[1]: float("nan")}), "finite number"),
        (lambda item: item["classification"].update(breaks=[5, 5]), "must increase"),
        (lambda item: item.update(basis="model_estimate"), "must publish its intervals"),
        (lambda item: item.update(unit_suffix=" people"), "unit and unit_suffix"),
        (lambda item: item.update(theme="other"), "unknown theme"),
        (lambda item: item.update(extra=1), "unknown field"),
        (lambda item: item["source"].pop("table"), "source is missing 'table'"),
        (lambda item: item["classification"].update(labels=["Low"]), "one label for each"),
        (lambda item: item.update(unit="level", unit_suffix=""), "needs classification labels"),
    ],
)
def test_validation_rejects(edit: Any, message: str) -> None:
    indicator = copy.deepcopy(make_indicator())
    edit(indicator)
    with pytest.raises(fmt.IndicatorFormatError, match=message):
        fmt.validate_indicator(indicator)


def test_value_outside_its_interval_is_rejected() -> None:
    with pytest.raises(fmt.IndicatorFormatError, match="outside its interval"):
        make_indicator(intervals={CODES[1]: [2, 3]}, interval_label="Limits")


def test_small_areas_stay_hidden_when_the_parent_total_is_known() -> None:
    def hidden(*bases: int | None) -> set[str]:
        areas = {str(index): base for index, base in enumerate(bases)}
        return fmt.small_count_areas(areas, dict.fromkeys(areas, "01"))

    assert hidden(50, 300) == set()
    # One hidden area equals the parent total minus the rest, so hide another.
    assert hidden(49, 300, 60) == {"0", "2"}
    assert hidden(10, 12, 300, 60) == {"0", "1", "3"}
    assert hidden(30, 40, 300) == {"0", "1"}
    # Empty and unknown areas hide nothing.
    assert hidden(49, 0, None, 300) == {"0", "3"}
    assert hidden(20) == {"0"}


def test_small_areas_are_covered_inside_their_own_parent() -> None:
    areas = {"0101": 20, "0102": 90, "0201": 80, "0202": 70}
    parents = {code: code[:2] for code in areas}
    assert fmt.small_count_areas(areas, parents) == {"0101", "0102"}


def test_a_detail_must_not_reveal_a_hidden_value() -> None:
    hidden = {CODES[0]: "small_count"}
    detail = {"id": "count", "label": "Count", "unit": "people", "decimals": 0}
    counts: dict[str, int | None] = dict.fromkeys(CODES, 10)
    with pytest.raises(fmt.IndicatorFormatError, match="reveals the hidden area"):
        make_indicator(missing=hidden, details=[{**detail, "values": counts}])
    make_indicator(missing=hidden, details=[{**detail, "values": counts | {CODES[0]: None}}])


def reliable_indicator(**rule: Any) -> dict[str, Any]:
    measure = {code: None if code == CODES[0] else 25.0 for code in CODES}
    details = [{"id": "cv", "label": "CV", "unit": "percent", "decimals": 1, "values": measure}]
    base = {"detail": "cv", "limit": 20, "label": "Low reliability"}
    return make_indicator(details=details, reliability={**base, **rule})


def test_reliability_and_warning_reach_the_index(tmp_path: Path) -> None:
    indicator = {**reliable_indicator(), "warning": "Do not compare."}
    entry = fmt.publish_indicators("paraguay", [indicator], base_dir=tmp_path)["indicators"][0]
    assert entry["reliability"] == {"detail": "cv", "limit": 20, "label": "Low reliability"}
    assert entry["warning"] == "Do not compare."


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ({"detail": "other"}, "unknown detail 'other'"),
        ({"limit": None}, "limit must be a number"),
        ({"label": " "}, "label is empty"),
        ({"extra": 1}, "accepts only flag_when and applies_to"),
        ({"flag_when": "near"}, "must be above or below"),
        ({"applies_to": "other"}, "applies to unknown detail 'other'"),
    ],
)
def test_reliability_rule_is_validated(rule: dict[str, Any], message: str) -> None:
    with pytest.raises(fmt.IndicatorFormatError, match=message):
        reliable_indicator(**rule)


def test_reliability_needs_a_measure_for_every_value() -> None:
    indicator = reliable_indicator()
    indicator["details"][0]["values"][CODES[1]] = None
    with pytest.raises(fmt.IndicatorFormatError, match="no reliability measure"):
        fmt.validate_indicator(indicator)


def test_reliability_of_a_detail_needs_a_measure_where_that_detail_has_a_value() -> None:
    def values(gap: str) -> dict[str, float | None]:
        return {code: None if code in (CODES[0], gap) else 25.0 for code in CODES}

    def detail(id_: str, gap: str) -> dict[str, Any]:
        return {
            "id": id_, "label": id_, "unit": "percent", "decimals": 1, "values": values(gap)
        }

    rule = {
        "detail": "cases",
        "limit": 50,
        "label": "Few cases",
        "flag_when": "below",
        "applies_to": "mean",
    }
    gap = CODES[1]
    make_indicator(details=[detail("mean", gap), detail("cases", gap)], reliability=rule)
    with pytest.raises(fmt.IndicatorFormatError, match="no reliability measure"):
        make_indicator(details=[detail("mean", CODES[2]), detail("cases", gap)], reliability=rule)


def test_key_notes_reach_the_index_and_area_notes_do_not(tmp_path: Path) -> None:
    indicator = make_indicator(key_notes=["Approximate."], area_notes={CODES[0]: "Why."})
    entry = fmt.publish_indicators("paraguay", [indicator], base_dir=tmp_path)["indicators"][0]
    assert entry["key_notes"] == ["Approximate."]
    assert "area_notes" not in entry


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"key_notes": [" "]}, "a key note is empty"),
        ({"area_notes": {"nowhere": "Why."}}, "area_notes has unknown area nowhere"),
    ],
)
def test_bad_notes_are_rejected(fields: dict[str, Any], problem: str) -> None:
    with pytest.raises(fmt.IndicatorFormatError, match=problem):
        make_indicator(**fields)


def test_empty_warning_is_rejected() -> None:
    with pytest.raises(fmt.IndicatorFormatError, match="warning is empty"):
        make_indicator(warning="")


def test_area_notes_name_known_areas_and_stay_out_of_the_index(tmp_path: Path) -> None:
    indicator = make_indicator(area_notes={CODES[1]: "Misprinted in the source."})
    assert indicator["area_notes"] == {CODES[1]: "Misprinted in the source."}
    entry = fmt.publish_indicators("paraguay", [indicator], base_dir=tmp_path)["indicators"][0]
    assert "area_notes" not in entry
    with pytest.raises(fmt.IndicatorFormatError, match="area_notes has unknown area 99"):
        make_indicator(area_notes={"99": "Text."})
    with pytest.raises(fmt.IndicatorFormatError, match="the note of area"):
        make_indicator(area_notes={CODES[1]: " "})


def test_index_explains_the_areas_drawn_as_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = json.loads((fmt.PUBLIC_DATA_DIR / "paraguay/indicators/index.json").read_text("utf-8"))
    points = {item["id"]: item.get("point_areas") for item in index["geographies"]}
    expected = fmt.point_area_codes("paraguay-district")
    assert (points["paraguay-district"] or {}).get("codes", []) == expected
    assert points["paraguay-department"] is None

    boundary = json.loads(fmt.boundary_path("paraguay-district").read_text("utf-8"))
    for feature in boundary["features"]:
        feature["geometry"] = {"type": "Polygon", "coordinates": []}
    path = tmp_path / "districts.geojson"
    path.write_text(json.dumps(boundary), encoding="utf-8")
    monkeypatch.setattr(fmt, "boundary_path", lambda _geography_id: path)
    assert fmt.point_area_codes("paraguay-district") == []


def test_quantile_breaks_split_evenly_and_collapse_repeats() -> None:
    assert fmt.quantile_breaks(range(101), classes=5) == [20, 40, 60, 80]
    assert fmt.quantile_breaks([0, 0, 0, 0, 10], classes=5) == [2]
    assert fmt.quantile_breaks([None, 1, 2, 3], classes=2) == [2]


def test_publishing_keeps_indicators_of_other_exports(tmp_path: Path) -> None:
    fmt.publish_indicators("paraguay", [make_indicator()], base_dir=tmp_path)
    other = make_indicator(indicator_id="another-rate", theme="education")
    index = fmt.publish_indicators("paraguay", [other], base_dir=tmp_path)
    assert [item["id"] for item in index["indicators"]] == ["test-rate", "another-rate"]
    assert "values" not in index["indicators"][0]
    assert json.loads((tmp_path / "index.json").read_text(encoding="utf-8")) == index


def test_leading_groups_come_first_in_their_theme(tmp_path: Path) -> None:
    groups = ("IPM deprivations: Education", "Multidimensional poverty (IPM)", "Monetary poverty")
    indicators = [
        make_indicator(indicator_id=f"rate-{index}", theme="income-poverty", group=group)
        for index, group in enumerate(groups)
    ]
    index = fmt.publish_indicators("paraguay", indicators, base_dir=tmp_path)
    assert [item["group"] for item in index["indicators"]] == list(reversed(groups))


@pytest.mark.parametrize("region_id", REGIONS)
def test_published_index_matches_its_files(region_id: str) -> None:
    published = json.loads(
        (fmt.indicators_dir(region_id) / "index.json").read_text(encoding="utf-8")
    )
    assert fmt.build_index(region_id) == published
    assert published["indicators"]
