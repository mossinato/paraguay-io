#!/usr/bin/env python3
"""Export Asunción street lines from INE Cartografía Digital 2022.

Reads the street layer ``Vías_Asuncion`` for department ``00``. The export keeps
all 14,791 line features. It never substitutes ``Vías Principales_Asuncion`` /
``Vías principales_Asuncion``, ``Manzanas_Asuncion``, ``Distrito_Asuncion``,
``Ciudades_Asuncion``, or ``Barrios Localidades_Asuncion``.

Prefer the official GeoJSON package. If that extract fails, use the KML package,
which publishes the same street geometry. Downloads are cached under
``data/interim/asuncion-road-network/`` (gitignored). The same official archive
may also be reused from ``data/interim/asuncion-neighborhoods/downloads/`` or
``data/interim/asuncion-city-boundary/downloads/``. If ``data/raw/`` already
holds a ``00 ASUNCION`` ZIP, KMZ, or RAR, the script may read that copy and
never writes into ``data/raw/``. Raw archives are not committed.

Source coordinates are treated as geographic. The INE GeoJSON file declares
``urn:ogc:def:crs:EPSG::4674``. Validity repair and any metric work use
EPSG:32721. Published GeoJSON uses EPSG:4326 with ``[longitude, latitude]``.
Street names may be null. The published file is written as compact JSON so it
stays under 10 MB; pretty-printed output of this layer exceeds that limit.

Writes committed artifacts under ``public/data/asuncion/``:

- ``road-network.geojson``
- ``road-network.meta.json``
- ``manifest.json`` (keeps the existing ``city-boundary``, ``neighborhoods``, and ``satellite`` entries)

Dependencies (install once)::

    uv pip install geopandas pyogrio shapely pyproj requests rarfile

RAR archives require an ``unrar`` binary on ``PATH`` or ``UNRAR_TOOL`` pointing
to it.

Reproduce::

    python scripts/export_asuncion_road_network.py

Configure directories with ``--raw-dir`` or ``--download-dir``, or environment
variables ``PARAGUAY_INE_RAW_DIR`` and
``PARAGUAY_ASUNCION_ROAD_NETWORK_DOWNLOAD_DIR``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import geopandas as gpd
import requests
from shapely import make_valid
from shapely.geometry import MultiLineString, mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform, unary_union

try:
    import rarfile
except ImportError:  # pragma: no cover - optional until pip install
    rarfile = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from asuncion_manifest import upsert_manifest_layer  # noqa: E402

DEFAULT_RAW_DIR = ROOT / "data" / "raw"
DEFAULT_DOWNLOAD_DIR = ROOT / "data" / "interim" / "asuncion-road-network" / "downloads"
NEIGHBORHOODS_DOWNLOAD_DIR = (
    ROOT / "data" / "interim" / "asuncion-neighborhoods" / "downloads"
)
CITY_BOUNDARY_DOWNLOAD_DIR = (
    ROOT / "data" / "interim" / "asuncion-city-boundary" / "downloads"
)
OUT_DIR = ROOT / "public" / "data" / "asuncion"

OUT_GEOJSON = OUT_DIR / "road-network.geojson"
OUT_META = OUT_DIR / "road-network.meta.json"
OUT_MANIFEST = OUT_DIR / "manifest.json"
CITY_BOUNDARY_GEOJSON = OUT_DIR / "city-boundary.geojson"
CITY_BOUNDARY_META = OUT_DIR / "city-boundary.meta.json"
NEIGHBORHOODS_GEOJSON = OUT_DIR / "neighborhoods.geojson"
NEIGHBORHOODS_META = OUT_DIR / "neighborhoods.meta.json"

INE_CARTOGRAPHY_PAGE_URL = (
    "https://www.ine.gov.py/microdatos/cartografia-digital-2022.php"
)
INE_GEOJSON_DOWNLOAD_BASE = (
    "https://www.ine.gov.py/microdatos/register/"
    "CARTOGRAFIA%20CENSAL%202022/CARTOGRAFIA%20CENSAL_GeoJSON"
)
INE_KML_DOWNLOAD_BASE = (
    "https://www.ine.gov.py/microdatos/register/"
    "CARTOGRAFIA%20CENSAL%202022/CARTOGRAFIA%20CENSAL_KML"
)
ASUNCION_RAR_NAME = "00 ASUNCION.rar"
GEOJSON_CACHE_NAME = "00 ASUNCION.geojson.rar"
KML_CACHE_NAME = "00 ASUNCION.kml.rar"

SOURCE_GEOJSON_CRS = "EPSG:4674"
METRIC_CRS = "EPSG:32721"
PUBLICATION_CRS = "EPSG:4326"
COORD_PRECISION = 6
MAX_BYTES = 10 * 1024 * 1024
EXPECTED_FEATURE_COUNT = 14_791
JSON_ENCODING = "compact"

CITY_ID = "asuncion"
DEPARTMENT_CODE = "00"
DISTRICT_CODE = "00"
SOURCE_NAME = "INE Cartografía Digital 2022"
SOURCE_LAYER = "Vías_Asuncion"
REJECTED_LAYERS = (
    "Vías Principales_Asuncion",
    "Vías principales_Asuncion",
    "Manzanas_Asuncion",
    "Distrito_Asuncion",
    "Ciudades_Asuncion",
    "Barrios Localidades_Asuncion",
)

ASUNCION_MIN_LON = -58.0
ASUNCION_MAX_LON = -57.0
ASUNCION_MIN_LAT = -26.0
ASUNCION_MAX_LAT = -25.0

ROAD_GEOJSON_PATTERN = re.compile(
    r"(^|/)Vías_Asuncion\.geojson$",
    re.IGNORECASE,
)
ROAD_KML_PATTERN = re.compile(
    r"(^|/)Vías_Asuncion\.kml$",
    re.IGNORECASE,
)
REJECTED_LAYER_PATTERN = re.compile(
    r"(Vías Principales_Asuncion|Vías principales_Asuncion|Manzanas_Asuncion|"
    r"Distrito_Asuncion|Ciudades_Asuncion|Barrios Localidades_Asuncion)",
    re.IGNORECASE,
)
RAW_ARCHIVE_PATTERNS = (
    "00 ASUNCION*.ZIP",
    "00 ASUNCION*.zip",
    "00 ASUNCION*.KMZ",
    "00 ASUNCION*.kmz",
    "00 ASUNCION*.RAR",
    "00 ASUNCION*.rar",
    "00_ASUNCION*.ZIP",
    "00_ASUNCION*.zip",
    "00_ASUNCION*.KMZ",
    "00_ASUNCION*.kmz",
    "00_ASUNCION*.RAR",
    "00_ASUNCION*.rar",
)
MANIFEST_LAYER_ORDER = ("city-boundary", "neighborhoods", "road-network", "satellite")
CITY_BOUNDARY_MANIFEST_LAYER = {
    "id": "city-boundary",
    "label": "City boundary",
    "path": CITY_BOUNDARY_GEOJSON.name,
    "kind": "line",
    "meta_path": CITY_BOUNDARY_META.name,
}
NEIGHBORHOODS_MANIFEST_LAYER = {
    "id": "neighborhoods",
    "label": "Neighborhoods",
    "path": NEIGHBORHOODS_GEOJSON.name,
    "kind": "fill",
    "meta_path": NEIGHBORHOODS_META.name,
}
ROAD_NETWORK_MANIFEST_LAYER = {
    "id": "road-network",
    "label": "Road network",
    "path": OUT_GEOJSON.name,
    "kind": "line",
    "meta_path": OUT_META.name,
}


@dataclass(frozen=True)
class SourceExtract:
    archive_path: Path
    member: str
    source_url: str
    origin: str
    package: str
    source_crs: str


def configure_unrar() -> None:
    if rarfile is None:
        return
    for candidate in (
        os.environ.get("UNRAR_TOOL"),
        shutil.which("unrar"),
        shutil.which("unrar-free"),
    ):
        if candidate and Path(candidate).is_file():
            rarfile.UNRAR_TOOL = candidate
            return


def _archive_kind(path: Path) -> str:
    if zipfile.is_zipfile(path):
        return "zip"
    if rarfile is not None and rarfile.is_rarfile(path):
        return "rar"
    msg = (
        f"Unsupported or corrupt INE cartography archive: {path.name}. "
        "Expected a ZIP, KMZ, or RAR package from INE Cartografía Digital 2022."
    )
    raise ValueError(msg)


def list_archive_members(path: Path) -> list[str]:
    kind = _archive_kind(path)
    if kind == "zip":
        with zipfile.ZipFile(path) as archive:
            return archive.namelist()
    configure_unrar()
    if rarfile is None:
        msg = "RAR archive requires the rarfile package (uv pip install rarfile)."
        raise ImportError(msg)
    with rarfile.RarFile(path) as archive:
        return archive.namelist()


def extract_archive_member(path: Path, member: str, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    kind = _archive_kind(path)
    if kind == "zip":
        with zipfile.ZipFile(path) as archive:
            archive.extract(member, destination)
    else:
        configure_unrar()
        if rarfile is None:
            raise ImportError(
                "RAR archive requires the rarfile package (uv pip install rarfile)."
            )
        try:
            with rarfile.RarFile(path) as archive:
                archive.extract(member, destination)
        except rarfile.RarCannotExec as exc:
            msg = (
                f"Cannot extract {member} from {path.name}: no working unrar binary. "
                "Install unrar or set UNRAR_TOOL to its path."
            )
            raise RuntimeError(msg) from exc
    target = destination / member
    if not target.is_file():
        msg = f"Expected extracted layer at {target}."
        raise FileNotFoundError(msg)
    return target


def _pick_member(names: list[str], pattern: re.Pattern[str]) -> str | None:
    matches = [
        name
        for name in names
        if pattern.search(name.replace("\\", "/"))
        and not REJECTED_LAYER_PATTERN.search(name)
    ]
    if not matches:
        return None
    return min(matches, key=len)


def find_road_member(path: Path) -> tuple[str, str] | None:
    """Return (member, package) for Vías_Asuncion, preferring GeoJSON."""
    names = list_archive_members(path)
    geojson_member = _pick_member(names, ROAD_GEOJSON_PATTERN)
    if geojson_member:
        return geojson_member, "geojson"
    kml_member = _pick_member(names, ROAD_KML_PATTERN)
    if kml_member:
        return kml_member, "kml"
    return None


def download_url(package: str) -> str:
    base = INE_GEOJSON_DOWNLOAD_BASE if package == "geojson" else INE_KML_DOWNLOAD_BASE
    return f"{base}/{quote(ASUNCION_RAR_NAME)}"


def cache_name_for_package(package: str) -> str:
    return GEOJSON_CACHE_NAME if package == "geojson" else KML_CACHE_NAME


def _cached_archive(download_dir: Path, package: str) -> Path | None:
    cached = download_dir / cache_name_for_package(package)
    if cached.is_file() and cached.stat().st_size > 1024:
        return cached
    return None


def download_package(
    package: str,
    download_dir: Path,
    *,
    allow_network: bool,
) -> tuple[Path, str]:
    download_dir.mkdir(parents=True, exist_ok=True)
    url = download_url(package)
    cached = _cached_archive(download_dir, package)
    if cached is not None:
        return cached, url

    for reuse_dir in (NEIGHBORHOODS_DOWNLOAD_DIR, CITY_BOUNDARY_DOWNLOAD_DIR):
        reused = _cached_archive(reuse_dir, package)
        if reused is not None:
            destination = download_dir / cache_name_for_package(package)
            shutil.copy2(reused, destination)
            return destination, url

    if not allow_network:
        msg = (
            f"Cannot obtain INE {package} cartography for Asunción: no cached file "
            f"at {download_dir / cache_name_for_package(package)} and network "
            f"downloads are disabled. Official source: {url}"
        )
        raise FileNotFoundError(msg)

    try:
        response = requests.get(url, timeout=120)
        response.raise_for_status()
    except requests.RequestException as exc:
        msg = f"Failed to download INE Asunción {package} package from {url}: {exc}"
        raise RuntimeError(msg) from exc

    if len(response.content) < 1024:
        msg = (
            f"Download of Asunción {package} package from {url} returned only "
            f"{len(response.content)} bytes."
        )
        raise RuntimeError(msg)

    cached_path = download_dir / cache_name_for_package(package)
    cached_path.write_bytes(response.content)
    return cached_path, url


def raw_archive_candidates(raw_dir: Path) -> list[Path]:
    if not raw_dir.is_dir():
        return []
    found: list[Path] = []
    for pattern in RAW_ARCHIVE_PATTERNS:
        found.extend(raw_dir.glob(pattern))
    return sorted({path.resolve() for path in found if path.is_file()})


def _source_crs_for_package(package: str, frame: gpd.GeoDataFrame) -> str:
    if frame.crs is not None:
        epsg = frame.crs.to_epsg()
        if epsg is not None:
            return f"EPSG:{epsg}"
        return str(frame.crs)
    if package == "geojson":
        return SOURCE_GEOJSON_CRS
    return PUBLICATION_CRS


def _declared_geojson_crs(path: Path) -> str | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    crs = payload.get("crs")
    if not isinstance(crs, dict):
        return None
    name = crs.get("properties", {}).get("name")
    if not isinstance(name, str) or not name:
        return None
    match = re.search(r"EPSG:+(\d+)", name, re.IGNORECASE)
    if match:
        return f"EPSG:{match.group(1)}"
    return name


def load_road_frame(archive_path: Path, member: str, package: str) -> gpd.GeoDataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        extracted = extract_archive_member(archive_path, member, Path(tmp))
        if package == "kml":
            frame = gpd.read_file(extracted, driver="KML")
        else:
            declared = _declared_geojson_crs(extracted)
            frame = gpd.read_file(extracted)
            if declared and frame.crs is None:
                frame = frame.set_crs(declared)
    if frame.empty:
        msg = f"{SOURCE_LAYER} in {archive_path.name} is empty."
        raise ValueError(msg)
    source_crs = _source_crs_for_package(package, frame)
    if frame.crs is None:
        frame = frame.set_crs(source_crs)
    return frame


def _column_lookup(frame: gpd.GeoDataFrame, *candidates: str) -> str:
    lowered = {str(column).strip().lower(): column for column in frame.columns}
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
        match = lowered.get(candidate.lower())
        if match is not None:
            return str(match)
    msg = (
        f"{SOURCE_LAYER} is missing required columns {candidates}. "
        f"Found: {list(frame.columns)}."
    )
    raise KeyError(msg)


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _optional_name(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return text


def _as_length_m(value: Any) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        msg = f"{SOURCE_LAYER} has a street segment with a missing Long_Metro value."
        raise ValueError(msg)
    length = float(value)
    if not math.isfinite(length):
        msg = f"{SOURCE_LAYER} has a non-finite Long_Metro value: {value!r}."
        raise ValueError(msg)
    if length.is_integer():
        return float(int(length))
    return length


def _finite_coords(geometry: BaseGeometry) -> bool:
    def _walk(coords: Any) -> bool:
        if not coords:
            return True
        if isinstance(coords[0], (int, float)):
            return all(math.isfinite(float(value)) for value in coords[:2])
        return all(_walk(part) for part in coords)

    return _walk(mapping(geometry)["coordinates"])


def _asuncion_bounds_ok(geometry: BaseGeometry) -> bool:
    if geometry.is_empty:
        return False
    minx, miny, maxx, maxy = geometry.bounds
    return (
        minx >= ASUNCION_MIN_LON
        and maxx <= ASUNCION_MAX_LON
        and miny >= ASUNCION_MIN_LAT
        and maxy <= ASUNCION_MAX_LAT
    )


def round_coordinates(geometry: BaseGeometry, precision: int) -> BaseGeometry:
    def _round(x: float, y: float, z: float | None = None) -> tuple[float, float]:
        return (round(x, precision), round(y, precision))

    return shapely_transform(_round, geometry)


def _line_parts(geometry: BaseGeometry) -> list[BaseGeometry]:
    if geometry.is_empty:
        return []
    if geometry.geom_type == "LineString":
        return [geometry]
    if geometry.geom_type == "MultiLineString":
        return [part for part in geometry.geoms if not part.is_empty]
    if geometry.geom_type == "GeometryCollection":
        parts: list[BaseGeometry] = []
        for part in geometry.geoms:
            parts.extend(_line_parts(part))
        return parts
    return []


def _as_linear(geometry: BaseGeometry) -> BaseGeometry:
    repaired = make_valid(geometry)
    if repaired.geom_type in {"LineString", "MultiLineString"} and not repaired.is_empty:
        return repaired
    parts = _line_parts(repaired)
    if not parts:
        msg = (
            f"{SOURCE_LAYER} geometry type is {repaired.geom_type}; expected "
            "LineString or MultiLineString."
        )
        raise ValueError(msg)
    if len(parts) == 1:
        return parts[0]
    merged = unary_union(parts)
    if merged.geom_type in {"LineString", "MultiLineString"}:
        return merged
    line_parts = _line_parts(merged)
    if not line_parts:
        msg = (
            f"{SOURCE_LAYER} repaired geometry type is {merged.geom_type}; "
            "expected LineString or MultiLineString."
        )
        raise ValueError(msg)
    if len(line_parts) == 1:
        return line_parts[0]
    return MultiLineString(line_parts)


def prepare_roads(
    frame: gpd.GeoDataFrame,
) -> tuple[list[dict[str, Any]], str, BaseGeometry]:
    source_crs = (
        f"EPSG:{frame.crs.to_epsg()}"
        if frame.crs is not None and frame.crs.to_epsg() is not None
        else (str(frame.crs) if frame.crs is not None else SOURCE_GEOJSON_CRS)
    )
    name_col = _column_lookup(frame, "NOMBRE", "Name", "name")
    type_code_col = _column_lookup(frame, "TIPO_VIA")
    type_col = _column_lookup(frame, "DesTipoVia")
    surface_code_col = _column_lookup(frame, "RODA_VIA")
    surface_col = _column_lookup(frame, "DesRodaVia")
    length_col = _column_lookup(frame, "Long_Metro")

    geographic = frame.to_crs(PUBLICATION_CRS)
    geographic["geometry"] = geographic.geometry.map(
        lambda geom: _as_linear(geom) if geom is not None else geom
    )
    metric = geographic.to_crs(METRIC_CRS)
    metric["geometry"] = metric.geometry.map(
        lambda geom: _as_linear(geom) if geom is not None else geom
    )
    published = metric.to_crs(PUBLICATION_CRS)

    features: list[dict[str, Any]] = []
    geometries: list[BaseGeometry] = []
    for index, row in published.iterrows():
        geometry = row.geometry
        if geometry is None or geometry.is_empty:
            msg = f"{SOURCE_LAYER} contains an empty street geometry."
            raise ValueError(msg)
        geometry = round_coordinates(_as_linear(geometry), COORD_PRECISION)
        geometry = _as_linear(geometry)
        name = _optional_name(row[name_col])
        road_type_code = _as_text(row[type_code_col])
        road_type = _as_text(row[type_col])
        surface_code = _as_text(row[surface_code_col])
        surface = _as_text(row[surface_col])
        length_m = _as_length_m(row[length_col])
        if not road_type_code or not road_type or not surface_code or not surface:
            msg = (
                f"{SOURCE_LAYER} feature {index!r} is missing TIPO_VIA, DesTipoVia, "
                "RODA_VIA, or DesRodaVia."
            )
            raise ValueError(msg)
        if geometry.geom_type not in {"LineString", "MultiLineString"}:
            msg = (
                f"{SOURCE_LAYER} feature {index!r} geometry type is "
                f"{geometry.geom_type}; expected LineString or MultiLineString."
            )
            raise ValueError(msg)
        if not geometry.is_valid or geometry.is_empty:
            msg = f"{SOURCE_LAYER} feature {index!r} is invalid or empty after repair."
            raise ValueError(msg)
        if not _finite_coords(geometry):
            msg = f"{SOURCE_LAYER} feature {index!r} contains non-finite coordinates."
            raise ValueError(msg)
        if not _asuncion_bounds_ok(geometry):
            msg = (
                f"{SOURCE_LAYER} feature {index!r} bounds {geometry.bounds} fall "
                f"outside the Asunción window (lon {ASUNCION_MIN_LON}.."
                f"{ASUNCION_MAX_LON}, lat {ASUNCION_MIN_LAT}..{ASUNCION_MAX_LAT})."
            )
            raise ValueError(msg)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "city_id": CITY_ID,
                    "name": name,
                    "road_type_code": road_type_code,
                    "road_type": road_type,
                    "surface_code": surface_code,
                    "surface": surface,
                    "length_m": int(length_m) if length_m.is_integer() else length_m,
                    "department_code": DEPARTMENT_CODE,
                    "district_code": DISTRICT_CODE,
                    "source": SOURCE_NAME,
                    "source_layer": SOURCE_LAYER,
                },
                "geometry": mapping(geometry),
            }
        )
        geometries.append(geometry)

    if len(features) != EXPECTED_FEATURE_COUNT:
        msg = (
            f"{SOURCE_LAYER} produced {len(features)} lines; expected "
            f"{EXPECTED_FEATURE_COUNT} Asunción street segments. Do not substitute "
            f"{', '.join(REJECTED_LAYERS)}."
        )
        raise ValueError(msg)

    features.sort(
        key=lambda feature: (
            feature["properties"]["name"] is None,
            feature["properties"]["name"] or "",
            feature["properties"]["road_type_code"],
            feature["properties"]["surface_code"],
            feature["properties"]["length_m"],
        )
    )
    combined = unary_union(geometries)
    return features, source_crs, combined


def serialize_feature_collection(features: list[dict[str, Any]]) -> bytes:
    collection = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": PUBLICATION_CRS}},
        "features": features,
    }
    payload = (
        json.dumps(
            collection,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )
    if len(payload) > MAX_BYTES:
        msg = f"Published road network exceeds {MAX_BYTES} bytes ({len(payload)})."
        raise ValueError(msg)
    return payload


def build_metadata(
    *,
    source: SourceExtract,
    source_crs: str,
    combined: BaseGeometry,
    payload_bytes: int,
    feature_count: int,
    null_name_count: int,
    capture_date: str,
) -> dict[str, Any]:
    minx, miny, maxx, maxy = combined.bounds
    return {
        "source_url": source.source_url,
        "publication_url": INE_CARTOGRAPHY_PAGE_URL,
        "capture_date": capture_date,
        "source_layer": SOURCE_LAYER,
        "source_package": source.package,
        "source_archive_member": source.member,
        "source_origin": source.origin,
        "source_crs": source_crs,
        "metric_crs": METRIC_CRS,
        "publication_crs": PUBLICATION_CRS,
        "coordinate_decimal_places": COORD_PRECISION,
        "feature_count": feature_count,
        "null_name_count": null_name_count,
        "geometry_type": combined.geom_type,
        "bbox": [minx, miny, maxx, maxy],
        "simplification": None,
        "json_encoding": JSON_ENCODING,
        "files": {
            OUT_GEOJSON.name: {
                "bytes": payload_bytes,
                "feature_count": feature_count,
                "json_encoding": JSON_ENCODING,
            }
        },
    }


def _ensure_published_layers(manifest: dict[str, Any]) -> dict[str, Any]:
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        layers = []
        manifest["layers"] = layers
    layer_ids = {item.get("id") for item in layers if isinstance(item, dict)}
    if (
        "city-boundary" not in layer_ids
        and CITY_BOUNDARY_GEOJSON.is_file()
        and CITY_BOUNDARY_META.is_file()
    ):
        layers.append(dict(CITY_BOUNDARY_MANIFEST_LAYER))
    if (
        "neighborhoods" not in layer_ids
        and NEIGHBORHOODS_GEOJSON.is_file()
        and NEIGHBORHOODS_META.is_file()
    ):
        layers.append(dict(NEIGHBORHOODS_MANIFEST_LAYER))
    rank = {layer_id: index for index, layer_id in enumerate(MANIFEST_LAYER_ORDER)}
    layers.sort(
        key=lambda item: (
            rank.get(str(item.get("id")), len(rank)),
            str(item.get("id") or ""),
        )
    )
    manifest["layers"] = layers
    return manifest


def build_manifest(*, updated_at: str) -> dict[str, Any]:
    manifest = upsert_manifest_layer(
        manifest_path=OUT_MANIFEST,
        layer=ROAD_NETWORK_MANIFEST_LAYER,
        updated_at=updated_at,
        preferred_order=MANIFEST_LAYER_ORDER,
    )
    return _ensure_published_layers(manifest)


def try_load_from_archive(
    archive_path: Path,
    *,
    source_url: str,
    origin: str,
    preferred_package: str | None = None,
) -> tuple[gpd.GeoDataFrame, SourceExtract] | None:
    found = find_road_member(archive_path)
    if found is None:
        return None
    member, package = found
    if preferred_package and package != preferred_package:
        return None
    frame = load_road_frame(archive_path, member, package)
    source_crs = _source_crs_for_package(package, frame)
    extract = SourceExtract(
        archive_path=archive_path,
        member=member,
        source_url=source_url,
        origin=origin,
        package=package,
        source_crs=source_crs,
    )
    return frame, extract


def resolve_source(
    *,
    raw_dir: Path,
    download_dir: Path,
    allow_network: bool,
) -> tuple[gpd.GeoDataFrame, SourceExtract]:
    errors: list[str] = []

    for archive in raw_archive_candidates(raw_dir):
        try:
            loaded = try_load_from_archive(
                archive,
                source_url=INE_CARTOGRAPHY_PAGE_URL,
                origin="raw",
            )
        except (OSError, ValueError, ImportError, RuntimeError, KeyError) as exc:
            errors.append(f"raw {archive.name}: {exc}")
            continue
        if loaded is not None:
            return loaded
        errors.append(
            f"raw {archive.name}: no {SOURCE_LAYER} GeoJSON or KML layer "
            f"(refusing {', '.join(REJECTED_LAYERS)})."
        )

    for package in ("geojson", "kml"):
        try:
            archive_path, url = download_package(
                package,
                download_dir,
                allow_network=allow_network,
            )
            loaded = try_load_from_archive(
                archive_path,
                source_url=url,
                origin="download",
                preferred_package=package,
            )
        except (
            OSError,
            ValueError,
            ImportError,
            RuntimeError,
            FileNotFoundError,
            KeyError,
        ) as exc:
            errors.append(f"{package} package: {exc}")
            continue
        if loaded is not None:
            return loaded
        errors.append(
            f"{package} package {archive_path.name}: no {SOURCE_LAYER} layer found."
        )

    detail = "\n".join(f"  - {item}" for item in errors) or "  - no archives found"
    msg = (
        f"Could not read {SOURCE_LAYER} for Asunción from local raw archives or "
        f"the official INE packages.\n{detail}"
    )
    raise FileNotFoundError(msg)


def export_road_network(
    *,
    raw_dir: Path,
    download_dir: Path,
    allow_network: bool,
) -> dict[str, Any]:
    frame, source = resolve_source(
        raw_dir=raw_dir,
        download_dir=download_dir,
        allow_network=allow_network,
    )
    features, source_crs, combined = prepare_roads(frame)
    payload = serialize_feature_collection(features)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_GEOJSON.write_bytes(payload)

    capture_date = date.today().isoformat()
    null_name_count = sum(
        1 for feature in features if feature["properties"]["name"] is None
    )
    meta = build_metadata(
        source=source,
        source_crs=source_crs,
        combined=combined,
        payload_bytes=len(payload),
        feature_count=len(features),
        null_name_count=null_name_count,
        capture_date=capture_date,
    )
    OUT_META.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    updated_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = build_manifest(updated_at=updated_at)
    OUT_MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "geojson": str(OUT_GEOJSON.relative_to(ROOT)),
        "metadata": str(OUT_META.relative_to(ROOT)),
        "manifest": str(OUT_MANIFEST.relative_to(ROOT)),
        "source_layer": SOURCE_LAYER,
        "source_package": source.package,
        "feature_count": len(features),
        "null_name_count": null_name_count,
        "bytes": len(payload),
        "json_encoding": JSON_ENCODING,
        "bbox": meta["bbox"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(os.environ.get("PARAGUAY_INE_RAW_DIR", DEFAULT_RAW_DIR)),
        help="Read-only INE cartography directory that may hold 00 ASUNCION archives",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "PARAGUAY_ASUNCION_ROAD_NETWORK_DOWNLOAD_DIR",
                DEFAULT_DOWNLOAD_DIR,
            )
        ),
        help="Cache for downloaded Asunción cartography archives",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not download missing Asunción cartography packages",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        summary = export_road_network(
            raw_dir=args.raw_dir.expanduser().resolve(),
            download_dir=args.download_dir.expanduser().resolve(),
            allow_network=not args.offline,
        )
    except (FileNotFoundError, RuntimeError, ValueError, ImportError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
