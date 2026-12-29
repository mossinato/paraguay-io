"""Validate published national data manifest and layer file references."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "public" / "data" / "paraguay"
MANIFEST_PATH = DATA_DIR / "manifest.json"

REQUIRED_TOP_LEVEL_KEYS = frozenset({"region_id", "crs", "layers", "updated_at"})
REQUIRED_LAYER_KEYS = frozenset({"id", "label", "path", "kind", "meta_path"})

EXPECTED_LAYERS = (
    {
        "id": "population-departments",
        "label": "Population by department",
        "path": "population_departments.geojson",
        "kind": "fill",
        "meta_path": "population.meta.json",
    },
    {
        "id": "population-districts",
        "label": "Population by district",
        "path": "population_districts.geojson",
        "kind": "fill",
        "meta_path": "population.meta.json",
    },
    {
        "id": "indicators",
        "label": "INE indicators",
        "path": "indicators/index.json",
        "kind": "indicators",
        "meta_path": "indicators/index.json",
    },
)


def _parse_iso8601(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    return datetime.fromisoformat(normalized)


def test_paraguay_manifest_schema_and_paths() -> None:
    assert MANIFEST_PATH.is_file(), f"Missing manifest: {MANIFEST_PATH}"

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert REQUIRED_TOP_LEVEL_KEYS <= manifest.keys()
    assert manifest["region_id"] == "paraguay"
    assert manifest["crs"] == "EPSG:4326"

    _parse_iso8601(manifest["updated_at"])

    layers = manifest["layers"]
    assert isinstance(layers, list)
    assert len(layers) >= 2

    for layer in layers:
        assert REQUIRED_LAYER_KEYS <= layer.keys()
        assert isinstance(layer["id"], str) and layer["id"]
        assert isinstance(layer["label"], str) and layer["label"]
        assert isinstance(layer["path"], str) and layer["path"]
        assert isinstance(layer["kind"], str) and layer["kind"]
        assert isinstance(layer["meta_path"], str) and layer["meta_path"]

        layer_path = DATA_DIR / layer["path"]
        assert layer_path.is_file(), f"Layer file not found: {layer_path}"

        meta_path = DATA_DIR / layer["meta_path"]
        assert meta_path.is_file(), f"Meta file not found: {meta_path}"


def test_paraguay_manifest_entries_are_unchanged() -> None:
    """Other exports may add layers, but must keep these entries as they are."""
    layers = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["layers"]
    by_id = {layer["id"]: layer for layer in layers}
    assert len(by_id) == len(layers), "Layer ids must be unique."
    for expected in EXPECTED_LAYERS:
        assert by_id.get(expected["id"]) == expected
