"""Read published PMTiles vector tilesets back into features.

The cartography export uses this to find features the tile grid cannot draw, and
the tests use it to check counts, codes, and geometry in the committed files.

Requires ``pmtiles`` and ``mapbox-vector-tile`` (both in the ``dev`` group).
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mapbox_vector_tile
from pmtiles.reader import MmapSource, Reader, all_tiles


def read_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return Reader(MmapSource(handle)).header()


def read_metadata(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        metadata = Reader(MmapSource(handle)).metadata()
    return metadata if isinstance(metadata, dict) else json.loads(metadata)


def tile_sizes(path: Path) -> dict[int, list[int]]:
    """Return compressed tile sizes in bytes, grouped by zoom."""
    sizes: dict[int, list[int]] = {}
    with path.open("rb") as handle:
        for (zoom, _x, _y), data in all_tiles(MmapSource(handle)):
            sizes.setdefault(zoom, []).append(len(data))
    return sizes


def iter_tile_features(path: Path, zoom: int) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(layer, feature)`` for every feature piece in tiles at ``zoom``.

    A feature that crosses a tile edge is yielded once per tile, so callers must
    group by feature id or by code. Geometry stays in tile units.
    """
    with path.open("rb") as handle:
        for (tile_zoom, _x, _y), data in all_tiles(MmapSource(handle)):
            if tile_zoom != zoom:
                continue
            tile = mapbox_vector_tile.decode(gzip.decompress(data))
            for layer_name, layer in tile.items():
                for feature in layer["features"]:
                    yield layer_name, feature


def features_by_id(path: Path, zoom: int, layer: str) -> dict[int, dict[str, Any]]:
    """Return properties by feature id for one layer at one zoom."""
    found: dict[int, dict[str, Any]] = {}
    for layer_name, feature in iter_tile_features(path, zoom):
        if layer_name == layer:
            found[feature["id"]] = feature["properties"]
    return found
