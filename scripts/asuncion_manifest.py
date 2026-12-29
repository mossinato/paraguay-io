"""Merge helpers for the published Asunción ``manifest.json``.

Standalone export scripts write one layer at a time. Each rewrite must keep
every other published Asunción layer already listed in the manifest.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CITY_ID = "asuncion"
PUBLICATION_CRS = "EPSG:4326"


def load_existing_manifest(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def upsert_manifest_layer(
    *,
    manifest_path: Path,
    layer: dict[str, str],
    updated_at: str,
    preferred_order: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Return a manifest that inserts or replaces ``layer`` and keeps the rest."""
    existing = load_existing_manifest(manifest_path)
    layers: list[dict[str, Any]] = []
    replaced = False
    if existing and isinstance(existing.get("layers"), list):
        for item in existing["layers"]:
            if not isinstance(item, dict):
                continue
            if item.get("id") == layer["id"]:
                layers.append(dict(layer))
                replaced = True
            else:
                layers.append(item)
    if not replaced:
        layers.append(dict(layer))

    if preferred_order:
        rank = {layer_id: index for index, layer_id in enumerate(preferred_order)}
        layers.sort(
            key=lambda item: (
                rank.get(str(item.get("id")), len(rank)),
                str(item.get("id") or ""),
            )
        )

    region_id = CITY_ID
    crs = PUBLICATION_CRS
    if existing:
        if isinstance(existing.get("region_id"), str) and existing["region_id"]:
            region_id = existing["region_id"]
        if isinstance(existing.get("crs"), str) and existing["crs"]:
            crs = existing["crs"]

    return {
        "region_id": region_id,
        "crs": crs,
        "layers": layers,
        "updated_at": updated_at,
    }
