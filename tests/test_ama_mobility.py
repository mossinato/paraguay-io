"""Check the 2021 mobility export: sample error, zones, and small samples."""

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

import export_ama_mobility as export  # noqa: E402
from district_codes import DistrictCodes  # noqa: E402
from export_asuncion_indicators import SourceTableError  # noqa: E402

VALUES_DIR = ROOT / "public" / "data" / "paraguay" / "indicators" / "values" / "district"
REPORT = json.loads(
    (VALUES_DIR.parents[1] / "reports" / "ine-mobility-survey-2021.json").read_text("utf-8")
)
INDICATORS: list[dict[str, Any]] = [
    json.loads((VALUES_DIR / f"{item['id']}.json").read_text(encoding="utf-8"))
    for item in REPORT["indicators"]
]
ZONES = export.Zones.load()


def trip(segment: str, weight: float, purpose: int = export.WORK) -> export.Trip:
    return export.Trip(segment, 1, 141, purpose, weight)


def test_error_uses_the_spread_between_segments_of_a_stratum() -> None:
    sample = export.Sample(
        [trip("1", 10), trip("2", 20), trip("3", 7), trip("4", 7)],
        {"1": "a", "2": "a", "3": "b", "4": "b"},
    )
    estimate = sample.total(lambda _: True)
    # Stratum a: 2 / 1 * ((10 - 15)^2 + (20 - 15)^2) = 100. Stratum b: 0.
    assert (estimate.value, estimate.error, estimate.sample) == (44, 10, 4)


def test_a_segment_without_trips_still_counts() -> None:
    with_empty = export.Sample([trip("1", 10)], {"1": "a", "2": "a"}).total(lambda _: True)
    assert with_empty.error == pytest.approx(10)


def test_share_error_is_zero_when_every_segment_has_the_same_share() -> None:
    trips = [trip(s, 5, p) for s in "12" for p in (export.WORK, export.STUDY)]
    share = export.Sample(trips, {"1": "a", "2": "a"}).share(
        lambda item: item.purpose == export.WORK, lambda _: True
    )
    assert share.value == 50
    assert share.error == pytest.approx(0)
    assert share.sample == 2


def test_a_segment_in_two_strata_or_unknown_stops_the_export() -> None:
    row = {"UPM": "1", "IdZonaEstratoSEDistancia": "a"}
    with pytest.raises(SourceTableError, match="two strata"):
        export.parse_strata([row, {**row, "IdZonaEstratoSEDistancia": "b"}])
    with pytest.raises(SourceTableError, match="unknown census segments"):
        export.Sample([trip("9", 1)], {"1": "a"})


def test_zone_labels_are_the_official_districts() -> None:
    labels = DistrictCodes.load().labels
    assert len(ZONES.ids) == 16
    assert len(ZONES.labels) == 11
    assert all(labels[code] == label for code, label in ZONES.labels.items())


def test_the_file_matches_the_published_tables() -> None:
    assert all(check["ok"] for check in REPORT["checks"])
    assert REPORT["checks"][0]["computed"] == 2_470_360
    assert REPORT["checks"][1]["computed"] <= 1


def test_small_samples_are_not_published_and_weak_ones_are_flagged() -> None:
    for item in INDICATORS:
        rows = {detail["id"]: detail["values"] for detail in item["details"]}
        for code, value in item["values"].items():
            if code not in ZONES.labels:
                assert item["missing"][code] == "outside_sample"
            elif value is None:
                assert item["missing"][code] == "small_sample"
            else:
                assert rows["sample"][code] >= export.MIN_SAMPLE
                assert rows["variation"][code] is not None
        assert item["reliability"]["limit"] == 20
        assert "pandemic" in item["warning"]


def test_only_totals_are_published() -> None:
    assert {detail["unit"] for item in INDICATORS for detail in item["details"]} <= {
        "trips",
        "percent",
        "sampled_trips",
    }


def test_work_trips_are_part_of_all_trips() -> None:
    by_id = {item["id"]: item["values"] for item in INDICATORS}
    for code, value in by_id["trips-arriving-2021"].items():
        for part in ("trips-arriving-work-2021", "trips-from-other-districts-2021"):
            if by_id[part][code] is not None:
                assert by_id[part][code] < value
