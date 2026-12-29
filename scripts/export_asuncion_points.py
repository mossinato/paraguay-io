#!/usr/bin/env python3
"""Build vector tiles of single business and dwelling locations in Asunción.

INE states that these locations are approximate and "exclusivo para fines
estadísticos". Keep that note, the source, and the year wherever they are shown.
The tiles are written to ``public/data/asuncion/points/``:

- ``businesses.pmtiles``: sector, activity text, and activity group
- ``dwellings.pmtiles``: occupied private dwellings, with no fields at all

``points.meta.json`` holds the sources, the use note, and the counts that the
sidebar shows.

Neither layer has a field for a name, phone, or address. A few activity texts
name what may be a person or family. The business stays on the map and its
activity is left out. Those texts are listed below as hashes, so this file does
not repeat them. Every other text was reviewed, and a new text stops the export.

Dependencies (install once)::

    sudo apt install tippecanoe
    uv pip install shapely pyproj requests pmtiles mapbox-vector-tile

Reproduce::

    python scripts/export_asuncion_points.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from asuncion_manifest import upsert_manifest_layer
from export_asuncion_indicators import (
    MANIFEST_LAYER_ORDER,
    OUT_MANIFEST,
    SourceTableError,
)
from export_asuncion_segments import (
    CENSUS_YEAR,
    DEFAULT_DOWNLOAD_DIR,
    DEPARTMENT_CODE,
    METRIC_CRS,
    OUT_DIR,
    PORTAL_URL,
    PUBLICATION_CRS,
    SECTORS,
    SOURCE_NAME,
    ActivityGroups,
    Feature,
    fetch_layers,
    load_activity_groups,
    normalize_activity,
    point_of,
)
from indicator_format import write_json

OUT_POINTS_DIR = OUT_DIR / "points"
OUT_META = OUT_DIR / "points.meta.json"
TILE_MAX_ZOOM = 14
BUSINESS_MIN_ZOOM = 10
# Below street level the dwellings merge into a blot, so no tiles are made.
DWELLING_MIN_ZOOM = 14
OTHER_GROUP = "other"
MANIFEST_LAYERS = tuple(
    {
        "id": layer_id,
        "label": label,
        "path": f"points/{name}.pmtiles",
        "kind": "vector",
        "meta_path": OUT_META.name,
    }
    for layer_id, label, name in (
        ("poi-commercial", "Commercial POIs", "businesses"),
        ("occupied-dwellings", "Occupied dwellings", "dwellings"),
    )
)

# First 16 hex digits of the SHA-256 of each normalized text.
WITHHELD_ACTIVITIES = frozenset(
    {
        "3966c8876cf7a96b",
        "91d4965260bc02c7",
        "a16f3cfa4be1fc5c",
        "b557a5d701912eda",
        "d4e6f785a0c99bc4",
        "dbf7134920b8b460",
        "dedb7bd0d863cd51",
    }
)
REVIEWED_ACTIVITIES_SHA256 = (
    "9f8e91c268ecb4b84aed3f4e0c7c61aaf31ae1783db26c1477a5a94f490ad1bf"
)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def vocabulary_sha256(texts: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(set(texts))).encode()).hexdigest()


def business_properties(
    properties: Mapping[str, Any], activities: ActivityGroups
) -> dict[str, str]:
    """Keep only what the map shows. A withheld activity is simply absent."""
    activity = normalize_activity(properties["descref"])
    result = {
        "sector": SECTORS[properties["desccodref"]][0],
        "group": activities.group_of.get(activity, OTHER_GROUP),
    }
    if text_hash(activity) not in WITHHELD_ACTIVITIES:
        result["activity"] = activity
    return result


def tile_features(
    rows: Sequence[Feature], properties: Sequence[Mapping[str, str]]
) -> list[dict[str, Any]]:
    from pyproj import Transformer

    transformer = Transformer.from_crs(METRIC_CRS, PUBLICATION_CRS, always_xy=True)
    x, y = zip(*(point_of(row) for row in rows), strict=True)
    longitudes, latitudes = transformer.transform(x, y)
    return [
        {
            "type": "Feature",
            "properties": dict(item),
            "geometry": {
                "type": "Point",
                "coordinates": [round(longitude, 6), round(latitude, 6)],
            },
        }
        for longitude, latitude, item in zip(
            longitudes, latitudes, properties, strict=True
        )
    ]


def write_tiles(
    path: Path, layer: str, features: Sequence[Mapping[str, Any]], min_zoom: int
) -> dict[str, Any]:
    """Write one tileset that keeps every point at every zoom."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / f"{layer}.geojsonl"
        built = Path(folder) / path.name
        source.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in features),
            encoding="utf-8",
        )
        subprocess.run(
            [
                "tippecanoe",
                "--quiet",
                "--force",
                "--drop-rate=1",
                "--no-feature-limit",
                "--no-tile-size-limit",
                f"--minimum-zoom={min_zoom}",
                f"--maximum-zoom={TILE_MAX_ZOOM}",
                f"--layer={layer}",
                f"--name={layer}",
                # The tileset records this command, so it must not hold local paths.
                f"--output={built.name}",
                source.name,
            ],
            check=True,
            cwd=folder,
        )
        shutil.move(built, path)
    return {
        "path": path.relative_to(OUT_DIR).as_posix(),
        "tile_layer": layer,
        "points": len(features),
        "min_zoom": min_zoom,
        "max_zoom": TILE_MAX_ZOOM,
    }


def check_tiles(path: Path, layer: str, expected: int) -> int:
    """Count the points back at full zoom. Returns the largest tile in bytes."""
    from vector_tiles import iter_tile_features, tile_sizes

    # A point near a tile edge is repeated in the buffer of the next tile.
    drawn = sum(
        0 <= x < 4096 and 0 < y <= 4096
        for name, feature in iter_tile_features(path, TILE_MAX_ZOOM)
        if name == layer
        for x, y in _points(feature["geometry"])
    )
    if drawn != expected:
        raise SourceTableError(
            f"{path.name} holds {drawn} points; expected {expected}."
        )
    return max(max(sizes) for sizes in tile_sizes(path).values())


def _points(geometry: Mapping[str, Any]) -> list[tuple[int, int]]:
    coordinates = geometry["coordinates"]
    return [coordinates] if geometry["type"] == "Point" else coordinates


def build_meta(
    *,
    business_items: Sequence[Mapping[str, str]],
    dwelling_count: int,
    activities: ActivityGroups,
    sources: Mapping[str, Mapping[str, Any]],
    tiles: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    counts = Counter((item["sector"], item["group"]) for item in business_items)
    groups = [
        *({"id": group["id"], "label": group["label"]} for group in activities.groups),
        {"id": OTHER_GROUP, "label": "Other or unclear activity"},
    ]
    return {
        "year": CENSUS_YEAR,
        "source_name": SOURCE_NAME,
        "publication_url": PORTAL_URL,
        "use_note": "Las ubicaciones son aproximadas y su uso es exclusivo para fines "
        "estadísticos.",
        "location_accuracy": "approximate",
        "businesses": {
            "count": len(business_items),
            "activity_withheld": sum("activity" not in item for item in business_items),
            "sectors": [
                {"id": name, "label": label} for name, label, _ in SECTORS.values()
            ],
            "groups": groups,
            "counts": {
                name: {group["id"]: counts[name, group["id"]] for group in groups}
                for name, _, _ in SECTORS.values()
            },
            "tiles": dict(tiles["businesses"]),
            "source": dict(sources["businesses"]),
        },
        "dwellings": {
            "count": dwelling_count,
            "tiles": dict(tiles["dwellings"]),
            "source": dict(sources["dwellings"]),
        },
    }


def export_points(*, download_dir: Path, allow_network: bool) -> dict[str, Any]:
    layers, sources = fetch_layers(download_dir, allow_network=allow_network)
    activities = load_activity_groups()
    businesses = [
        row
        for row in layers["businesses"]
        if row["properties"]["dpto"] == DEPARTMENT_CODE
    ]
    vocabulary = vocabulary_sha256(
        normalize_activity(row["properties"]["descref"]) for row in businesses
    )
    if vocabulary != REVIEWED_ACTIVITIES_SHA256:
        raise SourceTableError(
            "The activity texts changed. Review the new ones for names of people, then "
            f"update WITHHELD_ACTIVITIES and REVIEWED_ACTIVITIES_SHA256 ({vocabulary})."
        )
    items = [business_properties(row["properties"], activities) for row in businesses]
    dwellings = layers["dwellings"]
    tiles: dict[str, dict[str, Any]] = {}
    for name, rows, properties, min_zoom in (
        ("businesses", businesses, items, BUSINESS_MIN_ZOOM),
        ("dwellings", dwellings, [{} for _ in dwellings], DWELLING_MIN_ZOOM),
    ):
        path = OUT_POINTS_DIR / f"{name}.pmtiles"
        tiles[name] = write_tiles(path, name, tile_features(rows, properties), min_zoom)
        tiles[name]["largest_tile_bytes"] = check_tiles(path, name, len(rows))
        tiles[name]["bytes"] = path.stat().st_size
    meta = build_meta(
        business_items=items,
        dwelling_count=len(dwellings),
        activities=activities,
        sources=sources,
        tiles=tiles,
    )
    write_json(OUT_META, meta)

    updated_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for layer in MANIFEST_LAYERS:
        manifest = upsert_manifest_layer(
            manifest_path=OUT_MANIFEST,
            layer=layer,
            updated_at=updated_at,
            preferred_order=MANIFEST_LAYER_ORDER,
        )
        OUT_MANIFEST.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=DEFAULT_DOWNLOAD_DIR,
        help="Cache shared with export_asuncion_segments.py",
    )
    parser.add_argument("--offline", action="store_true", help="Use cached layers only")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    meta = export_points(
        download_dir=args.download_dir.expanduser().resolve(),
        allow_network=not args.offline,
    )
    for name in ("businesses", "dwellings"):
        print(f"{name}: {meta[name]['count']} points, {meta[name]['tiles']}")
    print(f"activity withheld: {meta['businesses']['activity_withheld']}")


if __name__ == "__main__":
    main()
