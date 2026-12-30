"""Check the published business and dwelling tiles: fields, withheld texts, contents."""

from __future__ import annotations

import json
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


def test_meta_states_counts_source_and_use_note() -> None:
    businesses = META["businesses"]
    assert (
        sum(sum(groups.values()) for groups in businesses["counts"].values()) == 21_041
    )
    assert businesses["count"] == 21_041
    assert businesses["activity_withheld"] == len(export.WITHHELD_ACTIVITIES)
    assert META["dwellings"]["count"] == 135_899
    assert META["year"] == 2022
    assert META["location_accuracy"] == "approximate"
    assert "exclusivo para fines estadísticos" in META["use_note"]
    assert businesses["source"]["license_mark"] == "public_domain"
    # The layer of all dwellings has no license and must not be used.
    assert META["dwellings"]["source"]["layer"] == "viviendas_asuncion"


def test_manifest_lists_the_point_layers() -> None:
    manifest = json.loads(export.OUT_MANIFEST.read_text(encoding="utf-8"))
    layers = {layer["id"]: layer for layer in manifest["layers"]}
    for expected in export.MANIFEST_LAYERS:
        assert layers[expected["id"]] == expected
        assert (export.OUT_DIR / expected["path"]).is_file()


def test_published_tiles_hold_every_point_and_no_extra_field() -> None:
    pytest.importorskip("pmtiles")
    pytest.importorskip("mapbox_vector_tile")
    from pmtiles.reader import MmapSource, Reader
    from vector_tiles import iter_tile_features

    paths = {
        name: export.OUT_POINTS_DIR / f"{name}.pmtiles"
        for name in ("businesses", "dwellings")
    }
    export.check_tiles(paths["businesses"], "businesses", 21_041)
    export.check_tiles(paths["dwellings"], "dwellings", 135_899)

    fields: Counter[str] = Counter()
    for _, feature in iter_tile_features(paths["businesses"], export.TILE_MAX_ZOOM):
        fields.update(feature["properties"])
        activity = feature["properties"].get("activity", "")
        assert export.text_hash(activity) not in export.WITHHELD_ACTIVITIES
    assert set(fields) == {"sector", "group", "activity"}
    for _, feature in iter_tile_features(paths["dwellings"], export.TILE_MAX_ZOOM):
        assert feature["properties"] == {}

    for path in paths.values():
        with path.open("rb") as file:
            command = Reader(MmapSource(file)).metadata()["generator_options"]
        assert "/" not in command
