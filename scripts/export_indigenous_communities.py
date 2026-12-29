#!/usr/bin/env python3
"""Export the outlines of indigenous communities from INE's public GeoNode.

Reads the dataset *Comunidades indígenas* (782 polygons), made by INE for the
2022 census, and writes under ``public/data/paraguay/cartography/``:

- ``indigenous-communities.pmtiles``: outlines, plus one label point each
- ``indigenous-communities.meta.json``: source, terms, counts, and known problems

It also adds the layer to ``public/data/paraguay/manifest.json``.

INE marks the dataset as public domain, but its description limits the use to
statistical purposes and says the limits are approximate and have no legal
standing. Read ``USE_NOTE`` before publishing the output anywhere public.

The layer holds names and official codes only. The export fails if INE adds a
column, so personal, census, or poverty data cannot slip into the tiles.

The download is the GeoJSON link on the dataset's public metadata page. It stays
under ``data/interim/indigenous-communities/`` (gitignored).

Dependencies and tools are those of ``export_paraguay_cartography.py``, without
``unrar``.

Reproduce::

    python scripts/export_indigenous_communities.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import requests

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from asuncion_manifest import upsert_manifest_layer  # noqa: E402
from export_paraguay_cartography import (  # noqa: E402
    METRIC_CRS,
    OUT_BARRIO_INDEX,
    OUT_DIR,
    OUT_MANIFEST,
    PUBLICATION_CRS,
    TileLayer,
    build_tiles,
    check_codes,
    check_geometry,
    find_undrawn,
    polygon_parts,
    tile_metadata,
    write_features,
)

DEFAULT_WORK_DIR = ROOT / "data" / "interim" / "indigenous-communities"
OUT_META = OUT_DIR / "indigenous-communities.meta.json"

SOURCE_NAME = "INE Comunidades indígenas (Censo 2022)"
DATASET_URL = "https://geonode.ine.gov.py/catalogue/#/dataset/458"
METADATA_URL = (
    "https://geonode.ine.gov.py/datasets/"
    "geonode_data:geonode:COMUNIDADES_INDIGENAS0/metadata_detail"
)
DOWNLOAD_URL = (
    "https://geonode.ine.gov.py/geoserver/ows?service=WFS&version=1.0.0"
    "&request=GetFeature&typename=geonode%3ACOMUNIDADES_INDIGENAS0"
    "&outputFormat=json&srs=EPSG%3A32721&srsName=EPSG%3A32721"
)
SOURCE_EPSG = 32721
SOURCE_PUBLISHED = "2024-07-05"
USE_NOTE = (
    "Los límites son aproximados, no tienen alcance legal y su uso es exclusivo "
    "para fines estadísticos"
)
USE_NOTE_ENGLISH = (
    "The limits are approximate, have no legal standing, and are for statistical use only."
)
SOURCE_COLUMNS = {
    "id",
    "fid",
    "DPTO",
    "DPTO_DESC",
    "DISTRITO",
    "DIST_DESC",
    "AREA",
    "BAR_LOC",
    "BARLO_DESC",
    "geometry",
}

COMMUNITIES = TileLayer(
    id="ine-indigenous-communities",
    label="Indigenous communities",
    kind="vector",
    source_layer="geonode:COMUNIDADES_INDIGENAS0",
    file_name="indigenous-communities.pmtiles",
    tile_layer="indigenous_communities",
    expected_count=782,
    min_zoom=5,
    max_zoom=13,
)
LABEL_TILE_LAYER = "indigenous_community_labels"
MIN_LABEL_AREA_M2 = 1.0


def fetch_source(work_dir: Path, *, allow_network: bool) -> dict[str, Any]:
    """Return the cached download, fetching it when needed."""
    path = work_dir / "downloads" / "comunidades-indigenas.geojson"
    info_path = path.with_suffix(".info.json")
    if not path.is_file() or not info_path.is_file():
        if not allow_network:
            raise FileNotFoundError(
                f"No cached file at {path} and downloads are disabled. "
                f"Official source: {METADATA_URL}"
            )
        response = requests.get(DOWNLOAD_URL, timeout=120)
        response.raise_for_status()
        features = response.json()["features"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        # The server stamps the time into every response, so hash the features only.
        canonical = json.dumps(features, sort_keys=True, ensure_ascii=False).encode()
        info = {
            "retrieved": date.today().isoformat(),
            "features_sha256": hashlib.sha256(canonical).hexdigest(),
        }
        info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return {"path": path, **json.loads(info_path.read_text(encoding="utf-8"))}


def prepare_communities(
    frame: gpd.GeoDataFrame, barrio_codes: set[str]
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    name = COMMUNITIES.source_layer
    if set(frame.columns) != SOURCE_COLUMNS:
        changed = sorted(set(frame.columns) ^ SOURCE_COLUMNS)
        raise ValueError(f"{name}: columns changed ({changed}). Review them before publishing.")
    if len(frame) != COMMUNITIES.expected_count:
        raise ValueError(
            f"{name} has {len(frame)} features; expected {COMMUNITIES.expected_count}."
        )
    if frame.crs is None or frame.crs.to_epsg() != SOURCE_EPSG:
        raise ValueError(f"{name} declares CRS {frame.crs}; expected EPSG:{SOURCE_EPSG}.")

    frame = frame.sort_values("fid").set_index("fid")
    if list(frame.index) != list(range(1, len(frame) + 1)):
        raise ValueError(f"{name}: fid is no longer 1 to {len(frame)}.")
    frame = frame.to_crs(PUBLICATION_CRS)
    repaired = int((~frame.geometry.is_valid).sum())
    clave_dist = frame["DPTO"] + frame["DISTRITO"]
    published = gpd.GeoDataFrame(
        {
            "department_code": frame["DPTO"],
            "district_code": frame["DISTRITO"],
            "clave_dist": clave_dist,
            "clave_bar": clave_dist + frame["AREA"] + frame["BAR_LOC"],
            "area_code": frame["AREA"],
            "neighborhood_code": frame["BAR_LOC"],
            "name": frame["BARLO_DESC"].str.strip(),
            "district_name": frame["DIST_DESC"].str.strip(),
            "department_name": frame["DPTO_DESC"].str.strip(),
        },
        geometry=frame.geometry.map(polygon_parts),
        crs=PUBLICATION_CRS,
    )
    check_codes(published, "clave_dist", 4, name)
    check_codes(published, "clave_bar", 8, name)
    check_geometry(published, name)
    if not bool(published["name"].str.len().gt(0).all()):
        raise ValueError(f"{name}: a community has no name.")
    if not set(published["clave_dist"]) <= {code[:4] for code in barrio_codes}:
        raise ValueError(f"{name}: a community has an unknown district code.")

    codes = published["clave_bar"]
    repeated = codes[codes.duplicated(keep=False)]
    return published, {
        "unique_codes": int(codes.nunique()),
        "repaired_geometries": repaired,
        "exact_copies": int(frame.geometry.to_wkb().duplicated().sum()),
        "repeated_codes": {
            str(code): int(count) for code, count in repeated.value_counts().sort_index().items()
        },
        "codes_not_in_barrio_layer": sorted(set(codes) - barrio_codes),
        # INE lost some accented letters and apostrophes. Names are kept as published.
        "names_with_lost_characters": sorted(
            published.loc[published["name"].str.contains("?", regex=False), "name"]
        ),
    }


def export_communities(work_dir: Path, *, allow_network: bool) -> dict[str, Any]:
    if shutil.which("tippecanoe") is None:
        raise RuntimeError("tippecanoe is not on PATH. On Ubuntu 24.04: apt install tippecanoe")
    source = fetch_source(work_dir, allow_network=allow_network)
    index = json.loads(OUT_BARRIO_INDEX.read_text(encoding="utf-8"))
    communities, checks = prepare_communities(
        gpd.read_file(source["path"]), {area["clave_bar"] for area in index["areas"]}
    )

    features_dir = work_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    outlines_path = features_dir / f"{COMMUNITIES.tile_layer}.geojsonl"
    labels_path = features_dir / f"{LABEL_TILE_LAYER}.geojsonl"
    write_features(communities, outlines_path)

    # Label each outline once: skip exact copies and slivers too small to see.
    is_copy = communities.geometry.to_wkb().duplicated()
    is_sliver = communities.to_crs(METRIC_CRS).area < MIN_LABEL_AREA_M2
    labels = communities.loc[~is_copy & ~is_sliver, ["clave_bar", "name", "geometry"]].copy()
    labels["geometry"] = labels.geometry.representative_point()
    write_features(labels, labels_path)

    tiles = build_tiles(
        COMMUNITIES,
        work_dir,
        {COMMUNITIES.tile_layer: outlines_path, LABEL_TILE_LAYER: labels_path},
        attribution=SOURCE_NAME,
    )
    undrawn = find_undrawn(communities, COMMUNITIES, tiles, "clave_bar")
    shutil.copyfile(tiles, OUT_DIR / COMMUNITIES.file_name)

    metadata = {
        "source": SOURCE_NAME,
        "source_url": DATASET_URL,
        "metadata_url": METADATA_URL,
        "download_url": DOWNLOAD_URL,
        "source_published": SOURCE_PUBLISHED,
        "source_features_sha256": source["features_sha256"],
        "license": "Public Domain, as marked by INE",
        "use_note": USE_NOTE,
        "use_note_english": USE_NOTE_ENGLISH,
        "year": 2022,
        "capture_date": source["retrieved"],
        "source_crs": f"EPSG:{SOURCE_EPSG}",
        "publication_crs": PUBLICATION_CRS,
        "layer": tile_metadata(COMMUNITIES, checks, undrawn),
    }
    OUT_META.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    manifest = upsert_manifest_layer(
        manifest_path=OUT_MANIFEST,
        layer={
            "id": COMMUNITIES.id,
            "label": COMMUNITIES.label,
            "path": f"{OUT_DIR.name}/{COMMUNITIES.file_name}",
            "kind": COMMUNITIES.kind,
            "meta_path": f"{OUT_DIR.name}/{OUT_META.name}",
        },
        updated_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    OUT_MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata["layer"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("INDIGENOUS_COMMUNITIES_WORK_DIR", DEFAULT_WORK_DIR)),
        help="Cache for the download and intermediate files",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Use the cached download and never fetch"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        summary = export_communities(
            args.work_dir.expanduser().resolve(), allow_network=not args.offline
        )
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
