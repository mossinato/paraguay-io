"""Check the point tiles export: fields, withheld texts, and tile contents.

The tiles hold single locations and are not in the repository, so the tests that
read them are skipped where they were not built.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_asuncion_points as export

META = json.loads(export.OUT_META.read_text(encoding="utf-8"))
ACTIVITIES = export.load_activity_groups()


def source_row(activity: str) -> dict[str, str]:
    return {
        "ogc_fid": "7",
        "barlocdesc": "SAJONIA",
        "desccodref": "COMERCIO",
        "descref": activity,
    }


def test_a_business_keeps_only_the_fields_the_map_shows() -> None:
    assert export.business_properties(source_row(" Farmacia "), ACTIVITIES) == {
        "sector": "commerce",
        "group": "pharmacies",
        "activity": "FARMACIA",
    }
    assert (
        export.business_properties(source_row("JOYERIA"), ACTIVITIES)["group"]
        == "other"
    )


def test_a_text_that_may_name_a_person_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hashed = export.text_hash("TIENDA DE EJEMPLO")
    monkeypatch.setattr(export, "WITHHELD_ACTIVITIES", frozenset({hashed}))
    properties = export.business_properties(
        source_row("Tienda de  ejemplo"), ACTIVITIES
    )
    assert properties == {"sector": "commerce", "group": "other"}


def test_meta_counts_match_and_hold_no_location() -> None:
    businesses = META["businesses"]
    counts = businesses["counts"]
    assert sum(sum(groups.values()) for groups in counts.values()) == 21_041
    assert businesses["count"] == 21_041
    assert businesses["activity_withheld"] == len(export.WITHHELD_ACTIVITIES)
    assert META["dwellings"]["count"] == 135_899
    assert "exclusivo para fines estadísticos" in META["use_note"]
    assert '"coordinates"' not in export.OUT_META.read_text(encoding="utf-8")


def test_single_locations_are_ignored_by_git() -> None:
    for name in ("businesses.pmtiles", "dwellings.pmtiles"):
        path = export.OUT_POINTS_DIR / name
        result = subprocess.run(
            ["git", "check-ignore", "-q", str(path)], cwd=ROOT, check=False
        )
        assert result.returncode == 0


def test_built_tiles_hold_every_point_and_no_extra_field() -> None:
    pytest.importorskip("pmtiles")
    pytest.importorskip("mapbox_vector_tile")
    businesses = export.OUT_POINTS_DIR / "businesses.pmtiles"
    dwellings = export.OUT_POINTS_DIR / "dwellings.pmtiles"
    if not businesses.is_file() or not dwellings.is_file():
        pytest.skip("The point tiles were not built on this machine")
    from vector_tiles import iter_tile_features

    export.check_tiles(businesses, "businesses", 21_041)
    export.check_tiles(dwellings, "dwellings", 135_899)
    fields: Counter[str] = Counter()
    for _, feature in iter_tile_features(businesses, export.TILE_MAX_ZOOM):
        fields.update(feature["properties"])
    assert set(fields) == {"sector", "group", "activity"}
    for _, feature in iter_tile_features(dwellings, export.TILE_MAX_ZOOM):
        assert feature["properties"] == {}
