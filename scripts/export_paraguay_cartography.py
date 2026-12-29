#!/usr/bin/env python3
"""Export national reference boundaries and main roads from INE cartography.

Reads the country GeoJSON package of INE *Cartografía Digital 2022*
(``territorio.rar``, about 110 MB) and publishes, under
``public/data/paraguay/cartography/``:

- ``districts.pmtiles``: 263 district polygons
- ``barrios.pmtiles``: 7,994 barrio and locality polygons, plus one label point each
- ``census-blocks.pmtiles``: census block (manzana) outlines. INE publishes no
  counts for blocks, so they must never carry a demographic fill
- ``main-roads.pmtiles``: 17,529 main-road segments (``Vías Principales``)
- ``barrios.index.json``: code, name, district, and bounds of every barrio, for
  joining indicators without reading geometry
- ``district-cities.geojson``: one city point per district
- ``cartography.meta.json``: source, counts, sizes, and known source problems

It also adds these layers to ``public/data/paraguay/manifest.json`` and keeps
every other entry. It does not touch ``public/data/asuncion/``.

The polygons and roads total more than 280 MB as GeoJSON. PMTiles keeps each
layer in one static file, and the browser reads only the tiles in view with HTTP
range requests, so no tile server is needed.

Official codes, as strings with leading zeros:

- ``clave_dist``: department + district (4 digits), on every feature
- ``clave_bar``: department + district + area + barrio (8 digits), on barrios and blocks
- ``clave_manz``: INE ``CLAVE`` of the block. A few are repeated in the source

Blocks and road segments have no unique official code. Their numeric feature id
is the 1-based row in the source layer, so it is stable only for this edition.

Source coordinates are SIRGAS 2000 (EPSG:4674). Output is EPSG:4326. Areas are
measured in EPSG:32721. Downloads and intermediate files stay under
``data/interim/ine-national/`` (gitignored).

Dependencies (install once)::

    uv pip install geopandas pyogrio shapely requests rarfile pmtiles mapbox-vector-tile

Also requires ``unrar`` (or ``UNRAR_TOOL``) and ``tippecanoe`` 2.17 or later on
``PATH``. On Ubuntu 24.04: ``apt install unrar tippecanoe``.

Reproduce::

    python scripts/export_paraguay_cartography.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import requests
from shapely import make_valid
from shapely.geometry import MultiPolygon
from shapely.geometry.base import BaseGeometry

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from asuncion_manifest import upsert_manifest_layer  # noqa: E402
from prepare_ine_boundaries import extract_archive_member  # noqa: E402
from vector_tiles import features_by_id, tile_sizes  # noqa: E402

DEFAULT_WORK_DIR = ROOT / "data" / "interim" / "ine-national"
REGION_DIR = ROOT / "public" / "data" / "paraguay"
OUT_DIR = REGION_DIR / "cartography"
OUT_META = OUT_DIR / "cartography.meta.json"
OUT_CITIES = OUT_DIR / "district-cities.geojson"
OUT_BARRIO_INDEX = OUT_DIR / "barrios.index.json"
OUT_MANIFEST = REGION_DIR / "manifest.json"

PUBLICATION_URL = "https://www.ine.gov.py/microdatos/cartografia-digital-2022.php"
LICENSE_URL = "https://www.ine.gov.py/microdatos/license.php"
SOURCE_URL = (
    "https://www.ine.gov.py/microdatos/register/CARTOGRAFIA%20CENSAL%202022/"
    "CARTOGRAFIA%20CENSAL_GeoJSON/territorio.rar"
)
ARCHIVE_NAME = "territorio.geojson.rar"
ARCHIVE_FOLDER = "TOTAL PAIS"
SOURCE_NAME = "INE Cartografía Digital 2022"

SOURCE_EPSG = 4674
PUBLICATION_CRS = "EPSG:4326"
METRIC_CRS = "EPSG:32721"
COORD_PRECISION = 6
BOUNDS_PRECISION = 5
PARAGUAY_BOUNDS = (-63.0, -28.0, -54.0, -19.0)
MAX_TOTAL_BYTES = 100 * 1024 * 1024
MAX_TILE_BYTES = 500 * 1024
# The finest tile grid is about 1 m, so slivers in the source collapse to nothing.
MAX_UNDRAWN_SIZE = {"area_m2": 10.0, "length_m": 2.0}
BARRIO_LABEL_MIN_ZOOM = 10

# San Joaquín codes its CENTRO blocks as barrio 001, but the barrio layer and the
# INE code list publish CENTRO as 002. All 103 blocks lie inside 05091002.
BLOCK_BARRIO_CORRECTIONS = {"0509001": "05091002"}

SURFACES = {
    "1": "Asfalto",
    "2": "Hormigón",
    "3": "Adoquinado",
    "4": "Empedrado",
    "5": "Ripio",
    "6": "Tierra",
}

TIPPECANOE_OPTIONS = (
    "--force",
    "--quiet",
    "--no-feature-limit",
    "--no-tile-size-limit",
    "--no-tile-stats",
    # Keep every label point. A per-feature minzoom drops most of them, so a
    # filter sets the first zoom of the labels instead.
    "--drop-rate=1",
    f'--feature-filter={{"barrio_labels": [">=", "$zoom", {BARRIO_LABEL_MIN_ZOOM}]}}',
    "--no-tiny-polygon-reduction",
    "--simplify-only-low-zooms",
    "--no-simplification-of-shared-nodes",
)


@dataclass(frozen=True)
class TileLayer:
    id: str
    label: str
    kind: str
    source_layer: str
    file_name: str
    tile_layer: str
    expected_count: int
    min_zoom: int
    max_zoom: int


DISTRICTS = TileLayer(
    id="ine-districts",
    label="District boundaries",
    kind="vector",
    source_layer="Distritos Paraguay_2022",
    file_name="districts.pmtiles",
    tile_layer="districts",
    expected_count=263,
    min_zoom=4,
    max_zoom=12,
)
BARRIOS = TileLayer(
    id="ine-barrios",
    label="Barrios and localities",
    kind="vector",
    source_layer="Barrios Localidades Paraguay_2022",
    file_name="barrios.pmtiles",
    tile_layer="barrios",
    expected_count=7_994,
    min_zoom=6,
    max_zoom=12,
)
BLOCKS = TileLayer(
    id="ine-census-blocks",
    label="Census blocks",
    kind="vector",
    source_layer="Manzanas Paraguay_2022",
    file_name="census-blocks.pmtiles",
    tile_layer="census_blocks",
    expected_count=106_535,
    min_zoom=11,
    max_zoom=13,
)
MAIN_ROADS = TileLayer(
    id="ine-main-roads",
    label="Main roads",
    kind="vector",
    source_layer="Vías Principales_2022",
    file_name="main-roads.pmtiles",
    tile_layer="main_roads",
    expected_count=17_529,
    min_zoom=5,
    max_zoom=13,
)
TILE_LAYERS = (DISTRICTS, BARRIOS, BLOCKS, MAIN_ROADS)

CITIES_LAYER_ID = "ine-district-cities"
CITIES_LABEL = "District cities"
CITIES_SOURCE_LAYER = "Ciudades Paraguay_2022"
CITIES_EXPECTED_COUNT = 263


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_archive(work_dir: Path, *, allow_network: bool) -> dict[str, Any]:
    """Return the cached country package, downloading it when needed."""
    archive = work_dir / "downloads" / ARCHIVE_NAME
    info_path = archive.with_suffix(".json")
    if not archive.is_file():
        if not allow_network:
            raise FileNotFoundError(
                f"No cached file at {archive} and downloads are disabled. "
                f"Official source: {SOURCE_URL}"
            )
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(".part")
        with requests.get(SOURCE_URL, stream=True, timeout=120) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_content(1024 * 1024):
                    handle.write(chunk)
            expected = int(response.headers.get("Content-Length", 0))
        if expected and partial.stat().st_size != expected:
            raise RuntimeError(
                f"Incomplete download from {SOURCE_URL}: got "
                f"{partial.stat().st_size} of {expected} bytes."
            )
        partial.replace(archive)
        info_path.unlink(missing_ok=True)

    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
    else:
        last_modified = ""
        if allow_network:
            head = requests.head(SOURCE_URL, timeout=60)
            head.raise_for_status()
            header = head.headers.get("Last-Modified")
            if header:
                last_modified = parsedate_to_datetime(header).date().isoformat()
        info = {
            "last_modified": last_modified,
            "retrieved": date.today().isoformat(),
            "sha256": sha256_of(archive),
            "bytes": archive.stat().st_size,
        }
        info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return {"path": archive, **info}


def read_layer(archive: Path, work_dir: Path, name: str, expected: int) -> gpd.GeoDataFrame:
    member = f"{ARCHIVE_FOLDER}/{name}.geojson"
    extracted = work_dir / "extracted" / member
    if not extracted.is_file() or extracted.stat().st_mtime < archive.stat().st_mtime:
        extract_archive_member(archive, member, work_dir / "extracted")
        extracted.touch()
    frame = gpd.read_file(extracted)
    if len(frame) != expected:
        raise ValueError(f"{name} has {len(frame)} features; expected {expected}.")
    if frame.crs is None or frame.crs.to_epsg() != SOURCE_EPSG:
        raise ValueError(f"{name} declares CRS {frame.crs}; expected EPSG:{SOURCE_EPSG}.")
    return frame.to_crs(PUBLICATION_CRS)


def polygon_parts(geometry: BaseGeometry | None) -> BaseGeometry | None:
    """Repair a polygon and drop the line or point leftovers of the repair."""
    if geometry is None or geometry.is_empty:
        return None
    repaired = geometry if geometry.is_valid else make_valid(geometry)
    if repaired.geom_type in {"Polygon", "MultiPolygon"}:
        return repaired
    polygons = [
        polygon
        for part in getattr(repaired, "geoms", [])
        for polygon in getattr(part, "geoms", [part])
        if polygon.geom_type == "Polygon" and not polygon.is_empty
    ]
    return MultiPolygon(polygons) if polygons else None


def check_codes(frame: gpd.GeoDataFrame, column: str, length: int, name: str) -> None:
    codes = frame[column]
    if not bool(codes.str.fullmatch(rf"\d{{{length}}}").all()):
        raise ValueError(f"{name}: {column} must be {length} digits on every feature.")


def check_unique(frame: gpd.GeoDataFrame, column: str, name: str) -> None:
    repeated = frame.loc[frame[column].duplicated(), column].tolist()
    if repeated:
        raise ValueError(f"{name}: {column} is repeated for {repeated[:5]}.")


def check_geometry(frame: gpd.GeoDataFrame, name: str) -> None:
    if not bool(frame.geometry.is_valid.all()) or bool(frame.geometry.is_empty.any()):
        raise ValueError(f"{name}: invalid or empty geometry after repair.")
    west, south, east, north = PARAGUAY_BOUNDS
    minx, miny, maxx, maxy = frame.total_bounds
    if minx < west or miny < south or maxx > east or maxy > north:
        raise ValueError(f"{name}: bounds {frame.total_bounds} fall outside Paraguay.")


def geometry_types(frame: gpd.GeoDataFrame) -> set[str]:
    return {str(value) for value in frame.geometry.geom_type.unique()}


def _codes(frame: gpd.GeoDataFrame) -> dict[str, Any]:
    return {
        "department_code": frame["DPTO"],
        "district_code": frame["DISTRITO"],
        "clave_dist": frame["DPTO"] + frame["DISTRITO"],
    }


def _published(
    frame: gpd.GeoDataFrame, columns: dict[str, Any], name: str
) -> gpd.GeoDataFrame:
    published = gpd.GeoDataFrame(columns, geometry=frame.geometry, crs=frame.crs)
    published.index = pd.RangeIndex(1, len(published) + 1)
    check_codes(published, "clave_dist", 4, name)
    return published


def prepare_districts(frame: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    name = DISTRICTS.source_layer
    repaired = int((~frame.geometry.is_valid).sum())
    frame = frame.set_geometry(frame.geometry.map(polygon_parts))
    published = _published(
        frame,
        {
            **_codes(frame),
            "name": frame["DIST_DESC_"].str.strip(),
            "department_name": frame["DPTO_DESC"].str.strip(),
        },
        name,
    )
    if not bool((published["clave_dist"].values == frame["CLAVE"].values).all()):
        raise ValueError(f"{name}: CLAVE does not equal department + district.")
    check_unique(published, "clave_dist", name)
    check_geometry(published, name)
    return published, {"unique_codes": len(published), "repaired_geometries": repaired}


def prepare_barrios(
    frame: gpd.GeoDataFrame, district_codes: set[str]
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    name = BARRIOS.source_layer
    repaired = int((~frame.geometry.is_valid).sum())
    frame = frame.set_geometry(frame.geometry.map(polygon_parts))
    published = _published(
        frame,
        {
            **_codes(frame),
            "clave_bar": frame["CLAVE_BAR"],
            "area_code": frame["AREA"],
            "neighborhood_code": frame["BAR_LOC"],
            "name": frame["BARLO_DESC"].str.strip(),
            "district_name": frame["DIST_DESC_"].str.strip(),
        },
        name,
    )
    composed = published["clave_dist"] + published["area_code"] + published["neighborhood_code"]
    if not bool((published["clave_bar"] == composed).all()):
        raise ValueError(f"{name}: CLAVE_BAR does not match its component codes.")
    check_codes(published, "clave_bar", 8, name)
    check_unique(published, "clave_bar", name)
    if set(published["clave_dist"]) != district_codes:
        raise ValueError(f"{name}: district codes differ from the district layer.")
    check_geometry(published, name)
    return published, {
        "unique_codes": len(published),
        "repaired_geometries": repaired,
        "area_codes": dict(sorted(Counter(published["area_code"]).items())),
    }


def block_barrio_codes(blocks: gpd.GeoDataFrame, barrios: gpd.GeoDataFrame) -> pd.Series:
    """Return the ``clave_bar`` of each block.

    Every block says area 1, even in barrios coded as area 3, so a code composed
    from the block's own fields misses those barrios. Department, district, and
    barrio number already identify a barrio, so the lookup leaves the area out.
    """
    keys = barrios["clave_dist"] + barrios["neighborhood_code"]
    if keys.duplicated().any():
        raise ValueError("Department, district, and barrio number no longer identify a barrio.")
    lookup = dict(zip(keys, barrios["clave_bar"], strict=True)) | BLOCK_BARRIO_CORRECTIONS
    codes = (blocks["DPTO"] + blocks["DISTRITO"] + blocks["BAR_LOC"]).map(lookup)
    if codes.isna().any():
        missing = blocks.loc[codes.isna(), "CLAVE"].tolist()
        raise ValueError(f"{len(missing)} blocks match no barrio, such as {missing[:5]}.")
    return codes


def prepare_blocks(
    frame: gpd.GeoDataFrame, barrios: gpd.GeoDataFrame
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Return every source block, with ``None`` geometry where nothing can be drawn."""
    name = BLOCKS.source_layer
    without_geometry = frame.geometry.isna() | frame.geometry.is_empty
    repaired = int((~frame.geometry.is_valid & ~without_geometry).sum())
    area_mismatch = int(
        (~(frame["DPTO"] + frame["DISTRITO"] + frame["AREA"] + frame["BAR_LOC"]).isin(
            barrios["clave_bar"]
        )).sum()
    )
    composed = frame["DPTO"] + frame["DISTRITO"] + frame["BAR_LOC"] + frame["MANZANA"]
    if not bool((frame["CLAVE"] == composed).all()):
        raise ValueError(f"{name}: CLAVE does not match its component codes.")

    # Compare before repair, so only true copies count as copies.
    rows = pd.DataFrame({"code": frame["CLAVE"], "shape": frame.geometry.to_wkb()})
    rows = rows[~without_geometry]
    repeated = frame["CLAVE"].duplicated(keep=False)
    exact_copies = int(rows.duplicated().sum())
    shapes_per_code = rows.groupby("code")["shape"].nunique()

    clave_bar = block_barrio_codes(frame, barrios)
    frame = frame.set_geometry(frame.geometry.map(polygon_parts))
    published = _published(
        frame, {**_codes(frame), "clave_bar": clave_bar, "clave_manz": frame["CLAVE"]}, name
    )
    check_geometry(published[published.geometry.notna()], name)
    return published, {
        "unique_codes": int(frame["CLAVE"].nunique()),
        "repaired_geometries": repaired,
        "source_rows_without_geometry": int(without_geometry.sum()),
        "short_codes_11_digits": int((frame["CLAVE"].str.len() == 11).sum()),
        "repeated_codes": {
            "codes": int(frame.loc[repeated, "CLAVE"].nunique()),
            "features": int(repeated.sum()),
            "exact_copies": exact_copies,
            "codes_shared_by_different_shapes": int((shapes_per_code > 1).sum()),
        },
        "barrio_code_corrections": {
            "area_code_differs_from_barrio_layer": area_mismatch,
            "reassigned_barrio_number": int(
                (frame["DPTO"] + frame["DISTRITO"] + frame["BAR_LOC"])
                .isin(BLOCK_BARRIO_CORRECTIONS)
                .sum()
            ),
        },
    }


def blocks_outside_their_barrio(
    blocks: gpd.GeoDataFrame, barrios: gpd.GeoDataFrame
) -> dict[str, Any]:
    """Count blocks drawn in a different barrio from the one in their INE code.

    Each block is placed by a point inside its shape. The codes stay as INE
    published them, so counts by ``clave_bar`` and counts by location differ.
    """
    points = blocks[["clave_bar"]].set_geometry(
        blocks.to_crs(METRIC_CRS).representative_point()
    )
    areas = barrios[["clave_bar", "geometry"]].rename(columns={"clave_bar": "location"})
    placed = gpd.sjoin(points, areas.to_crs(METRIC_CRS), predicate="within")
    matches = placed["clave_bar"] == placed["location"]
    in_own_barrio = placed.index[matches]
    outside = placed[~placed.index.isin(in_own_barrio)]
    outside = outside[~outside.index.duplicated()]
    pairs = Counter(zip(outside["clave_bar"], outside["location"], strict=True))
    return {
        "features": len(outside),
        "in_another_district": int(
            (outside["clave_bar"].str[:4] != outside["location"].str[:4]).sum()
        ),
        "pairs": [
            {"clave_bar": code, "located_in": location, "features": count}
            for (code, location), count in sorted(
                pairs.items(), key=lambda item: (-item[1], item[0])
            )
        ],
    }


def prepare_main_roads(
    frame: gpd.GeoDataFrame, district_codes: set[str]
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    name = MAIN_ROADS.source_layer
    names = frame["NOMBRE"].str.strip().replace("", None)
    published = _published(
        frame,
        {
            **_codes(frame),
            "area_code": frame["AREA"],
            "name": names,
            # Same property names as public/data/asuncion/road-network.geojson.
            "road_type_code": frame["TIPO_VIA"],
            "road_type": frame["DesTipoVia"],
            "surface_code": frame["RODA_VIA"],
            "surface": frame["DesRodaVia"],
            "length_m": frame["Long_Metro"],
        },
        name,
    )
    required = ["road_type_code", "road_type", "surface_code", "surface", "length_m"]
    if bool(published[required].isna().any(axis=None)):
        raise ValueError(f"{name}: a segment is missing its type, surface, or length.")
    if not set(published["clave_dist"]) <= district_codes:
        raise ValueError(f"{name}: a segment has an unknown district code.")
    if not geometry_types(published) <= {"LineString", "MultiLineString"}:
        raise ValueError(f"{name}: expected line geometry.")
    check_geometry(published, name)
    return published, {
        "unique_codes": None,
        "features_without_name": int(names.isna().sum()),
        "features_with_repeated_geometry": int(published.geometry.to_wkb().duplicated().sum()),
        # INE codes four asphalt segments as 5, the gravel code. Both are kept as published.
        "surface_code_label_mismatches": int(
            (published["surface_code"].map(SURFACES) != published["surface"]).sum()
        ),
        "road_types": dict(Counter(published["road_type"]).most_common()),
        "surfaces": dict(Counter(published["surface"]).most_common()),
    }


def prepare_cities(frame: gpd.GeoDataFrame, districts: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    name = CITIES_SOURCE_LAYER
    published = _published(
        frame,
        {
            **_codes(frame),
            "name": frame["DIST_DESC_"].str.strip(),
            "department_name": frame["DPTO_DESC"].str.strip(),
        },
        name,
    )
    check_unique(published, "clave_dist", name)
    check_geometry(published, name)
    if geometry_types(published) != {"Point"}:
        raise ValueError(f"{name}: expected point geometry.")
    polygons = districts.set_index("clave_dist").geometry.reindex(published["clave_dist"])
    if not bool(polygons.reset_index(drop=True).covers(published.geometry.reset_index(drop=True)).all()):
        raise ValueError(f"{name}: a city point lies outside its own district.")
    return published.sort_values("clave_dist")


def _feature(row: dict[str, Any], geometry: Any, feature_id: int | None = None) -> dict[str, Any]:
    feature: dict[str, Any] = {"type": "Feature"}
    if feature_id is not None:
        feature["id"] = feature_id
    feature["properties"] = {key: value for key, value in row.items() if not pd.isna(value)}
    feature["geometry"] = geometry
    return feature


def write_features(frame: gpd.GeoDataFrame, path: Path) -> None:
    drawable = frame[frame.geometry.notna()]
    rows = drawable.drop(columns="geometry").to_dict("records")
    with path.open("w", encoding="utf-8") as handle:
        for feature_id, row, geometry in zip(drawable.index, rows, drawable.geometry, strict=True):
            feature = _feature(row, geometry.__geo_interface__, int(feature_id))
            handle.write(json.dumps(feature, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_tiles(
    layer: TileLayer,
    work_dir: Path,
    inputs: dict[str, Path],
    *,
    attribution: str = SOURCE_NAME,
) -> Path:
    # Relative paths keep machine paths out of the metadata tippecanoe stores.
    output = work_dir / "tiles" / layer.file_name
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "tippecanoe",
        *TIPPECANOE_OPTIONS,
        f"--minimum-zoom={layer.min_zoom}",
        f"--maximum-zoom={layer.max_zoom}",
        f"--name={layer.label}",
        f"--attribution={attribution}",
        f"--output={output.relative_to(work_dir)}",
        *(f"--named-layer={name}:{path.relative_to(work_dir)}" for name, path in inputs.items()),
    ]
    subprocess.run(command, cwd=work_dir, check=True)
    return output


def find_undrawn(
    frame: gpd.GeoDataFrame, layer: TileLayer, tiles: Path, code: str
) -> list[dict[str, Any]]:
    """List source features that have no shape in the most detailed tiles."""
    drawn = features_by_id(tiles, layer.max_zoom, layer.tile_layer)
    undrawn = frame[~frame.index.isin(drawn)]
    has_shape = undrawn.geometry.notna()
    metric = undrawn.to_crs(METRIC_CRS).geometry
    unit, sizes = ("length_m", metric.length) if layer is MAIN_ROADS else ("area_m2", metric.area)
    limit = MAX_UNDRAWN_SIZE[unit]
    found: list[dict[str, Any]] = []
    for feature_id, row in undrawn.iterrows():
        size = round(float(sizes[feature_id]), 2) if has_shape[feature_id] else None
        if size is not None and size > limit:
            raise ValueError(
                f"{layer.file_name}: {row[code]} is missing from the tiles but measures "
                f"{size} ({unit}, limit {limit})."
            )
        found.append(
            {
                "id": int(str(feature_id)),
                code: row[code],
                "reason": "no_shape_in_source" if size is None else "smaller_than_tile_grid",
                unit: size,
            }
        )
    return found


def write_cities(cities: gpd.GeoDataFrame) -> None:
    rows = cities.drop(columns="geometry").to_dict("records")
    features = [
        _feature(
            row,
            {
                "type": "Point",
                "coordinates": [round(point.x, COORD_PRECISION), round(point.y, COORD_PRECISION)],
            },
        )
        for row, point in zip(rows, cities.geometry, strict=True)
    ]
    collection = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": PUBLICATION_CRS}},
        "features": features,
    }
    OUT_CITIES.write_text(
        json.dumps(collection, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def outward_bounds(bounds: Any) -> list[float]:
    """Round west and south down, and east and north up."""
    scale = 10**BOUNDS_PRECISION
    west, south, east, north = (float(value) * scale for value in bounds)
    return [
        math.floor(west) / scale,
        math.floor(south) / scale,
        math.ceil(east) / scale,
        math.ceil(north) / scale,
    ]


def write_barrio_index(barrios: gpd.GeoDataFrame, districts: gpd.GeoDataFrame) -> None:
    ordered = barrios.sort_values("clave_bar")
    areas = [
        {
            "clave_bar": code,
            "name": name,
            "clave_dist": district,
            "bounds": outward_bounds(bounds),
        }
        for code, name, district, bounds in zip(
            ordered["clave_bar"],
            ordered["name"],
            ordered["clave_dist"],
            ordered.geometry.bounds.to_numpy(),
            strict=True,
        )
    ]
    header = {
        "source": SOURCE_NAME,
        "crs": PUBLICATION_CRS,
        "tiles": {
            "url": f"/data/paraguay/{OUT_DIR.name}/{BARRIOS.file_name}",
            "source_layer": BARRIOS.tile_layer,
            "label_source_layer": "barrio_labels",
            "code_property": "clave_bar",
            "min_zoom": BARRIOS.min_zoom,
            "max_zoom": BARRIOS.max_zoom,
        },
        "area_count": len(areas),
        "bounds": outward_bounds(barrios.total_bounds),
        "district_names": dict(
            sorted(zip(districts["clave_dist"], districts["name"], strict=True))
        ),
    }
    # One area per line keeps the file small and its diffs readable.
    head = json.dumps(header, ensure_ascii=False, separators=(",", ":"))[:-1]
    lines = ",\n".join(
        json.dumps(area, ensure_ascii=False, separators=(",", ":")) for area in areas
    )
    OUT_BARRIO_INDEX.write_text(f'{head},"areas":[\n{lines}\n]}}\n', encoding="utf-8")


def tile_metadata(layer: TileLayer, checks: dict[str, Any], undrawn: list[dict[str, Any]]) -> dict[str, Any]:
    path = OUT_DIR / layer.file_name
    sizes = tile_sizes(path)
    largest = max(max(values) for values in sizes.values())
    if largest > MAX_TILE_BYTES:
        raise ValueError(f"{layer.file_name}: a tile has {largest} bytes; limit {MAX_TILE_BYTES}.")
    return {
        "source_layer": layer.source_layer,
        "path": layer.file_name,
        "tile_layer": layer.tile_layer,
        "min_zoom": layer.min_zoom,
        "max_zoom": layer.max_zoom,
        "bytes": path.stat().st_size,
        "largest_tile_bytes": largest,
        "source_feature_count": layer.expected_count,
        "drawn_feature_count": layer.expected_count - len(undrawn),
        "undrawn_features": undrawn,
        **checks,
    }


def write_manifest(updated_at: str) -> None:
    entries = [
        {"id": layer.id, "label": layer.label, "path": f"{OUT_DIR.name}/{layer.file_name}", "kind": layer.kind}
        for layer in TILE_LAYERS
    ]
    entries.append(
        {
            "id": CITIES_LAYER_ID,
            "label": CITIES_LABEL,
            "path": f"{OUT_DIR.name}/{OUT_CITIES.name}",
            "kind": "circle",
        }
    )
    for entry in entries:
        manifest = upsert_manifest_layer(
            manifest_path=OUT_MANIFEST,
            layer={**entry, "meta_path": f"{OUT_DIR.name}/{OUT_META.name}"},
            updated_at=updated_at,
        )
        OUT_MANIFEST.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


def export_cartography(work_dir: Path, *, allow_network: bool) -> dict[str, Any]:
    if shutil.which("tippecanoe") is None:
        raise RuntimeError("tippecanoe is not on PATH. On Ubuntu 24.04: apt install tippecanoe")
    archive = fetch_archive(work_dir, allow_network=allow_network)

    def load(name: str, expected: int) -> gpd.GeoDataFrame:
        return read_layer(archive["path"], work_dir, name, expected)

    districts, district_checks = prepare_districts(
        load(DISTRICTS.source_layer, DISTRICTS.expected_count)
    )
    district_codes = set(districts["clave_dist"])
    barrios, barrio_checks = prepare_barrios(
        load(BARRIOS.source_layer, BARRIOS.expected_count), district_codes
    )
    blocks, block_checks = prepare_blocks(load(BLOCKS.source_layer, BLOCKS.expected_count), barrios)
    roads, road_checks = prepare_main_roads(
        load(MAIN_ROADS.source_layer, MAIN_ROADS.expected_count), district_codes
    )
    cities = prepare_cities(load(CITIES_SOURCE_LAYER, CITIES_EXPECTED_COUNT), districts)

    features_dir = work_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    labels = barrios[["clave_dist", "clave_bar", "name", "geometry"]].copy()
    labels["geometry"] = labels.geometry.representative_point()
    labels_path = features_dir / "barrio_labels.geojsonl"
    write_features(labels, labels_path)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    layers: dict[str, Any] = {}
    for layer, frame, checks, code in (
        (DISTRICTS, districts, district_checks, "clave_dist"),
        (BARRIOS, barrios, barrio_checks, "clave_bar"),
        (BLOCKS, blocks, block_checks, "clave_manz"),
        (MAIN_ROADS, roads, road_checks, "clave_dist"),
    ):
        path = features_dir / f"{layer.tile_layer}.geojsonl"
        write_features(frame, path)
        inputs = {layer.tile_layer: path}
        if layer is BARRIOS:
            inputs["barrio_labels"] = labels_path
        tiles = build_tiles(layer, work_dir, inputs)
        undrawn = find_undrawn(frame, layer, tiles, code)
        if layer is BLOCKS:
            drawn = frame[~frame.index.isin([item["id"] for item in undrawn])]
            checks["blocks_outside_their_barrio"] = blocks_outside_their_barrio(drawn, barrios)
        if undrawn and layer in (DISTRICTS, BARRIOS):
            raise ValueError(f"{layer.file_name}: {len(undrawn)} features are missing from tiles.")
        shutil.copyfile(tiles, OUT_DIR / layer.file_name)
        layers[layer.id] = tile_metadata(layer, checks, undrawn)

    write_barrio_index(barrios, districts)
    layers[BARRIOS.id]["index"] = {
        "path": OUT_BARRIO_INDEX.name,
        "bytes": OUT_BARRIO_INDEX.stat().st_size,
    }
    write_cities(cities)
    layers[CITIES_LAYER_ID] = {
        "source_layer": CITIES_SOURCE_LAYER,
        "path": OUT_CITIES.name,
        "bytes": OUT_CITIES.stat().st_size,
        "source_feature_count": CITIES_EXPECTED_COUNT,
        "drawn_feature_count": len(cities),
        "unique_codes": int(cities["clave_dist"].nunique()),
    }
    total = sum(entry["bytes"] for entry in layers.values())
    if total > MAX_TOTAL_BYTES:
        raise ValueError(f"Published cartography has {total} bytes; limit {MAX_TOTAL_BYTES}.")

    metadata = {
        "source": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "source_last_modified": archive["last_modified"],
        "source_sha256": archive["sha256"],
        "publication_url": PUBLICATION_URL,
        "license_url": LICENSE_URL,
        "year": 2022,
        "capture_date": archive["retrieved"],
        "source_crs": f"EPSG:{SOURCE_EPSG}",
        "publication_crs": PUBLICATION_CRS,
        "metric_crs": METRIC_CRS,
        "notes": [
            "INE describes these boundaries as referential.",
            "Census blocks carry no population, dwelling, or household counts.",
        ],
        "total_bytes": total,
        "layers": layers,
    }
    OUT_META.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_manifest(datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    return {
        "total_bytes": total,
        "layers": {
            layer_id: {
                key: entry.get(key)
                for key in ("bytes", "source_feature_count", "drawn_feature_count", "largest_tile_bytes")
            }
            for layer_id, entry in layers.items()
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("PARAGUAY_INE_NATIONAL_WORK_DIR", DEFAULT_WORK_DIR)),
        help="Cache for the download and intermediate files",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Use the cached package and never download"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        summary = export_cartography(
            args.work_dir.expanduser().resolve(), allow_network=not args.offline
        )
    except (
        OSError,
        RuntimeError,
        ValueError,
        ImportError,
        KeyError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
