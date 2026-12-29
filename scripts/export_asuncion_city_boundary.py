#!/usr/bin/env python3
"""Export the Asunción city boundary from INE Cartografía Digital 2022.

Reads the district polygon layer ``Distrito_Asuncion`` for department ``00``.
The ``Ciudades_Asuncion`` point is never used: a line overlay needs a closed
polygon, and Asunción is one district whose outline is the city.

Prefer the official GeoJSON package. If that extract fails, use the KML package,
which publishes the same district geometry. Downloads are cached under
``data/interim/asuncion-city-boundary/`` (gitignored). If ``data/raw/`` already
holds a ``00 ASUNCION`` ZIP, KMZ, or RAR, the script may read that copy and
never writes into ``data/raw/``. Raw archives are not committed.

Source coordinates are treated as geographic. The INE GeoJSON file declares
``urn:ogc:def:crs:EPSG::4674``. Validity repair and any metric work use
EPSG:32721. Published GeoJSON uses EPSG:4326 with ``[longitude, latitude]``.
The source district file is about 41 KB, so the export does not simplify it.

Writes committed artifacts under ``public/data/asuncion/``:

- ``city-boundary.geojson``
- ``city-boundary.meta.json``
- ``manifest.json`` (merged so other published Asunción layers, including
  ``neighborhoods``, ``road-network``, and ``satellite``, stay listed)

Dependencies (install once)::

    uv pip install geopandas pyogrio shapely pyproj requests rarfile

RAR archives require an ``unrar`` binary on ``PATH`` or ``UNRAR_TOOL`` pointing
to it.

Reproduce::

    python scripts/export_asuncion_city_boundary.py

Configure directories with ``--raw-dir`` or ``--download-dir``, or environment
variables ``PARAGUAY_INE_RAW_DIR`` and ``PARAGUAY_ASUNCION_CITY_BOUNDARY_DOWNLOAD_DIR``.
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
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform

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
DEFAULT_DOWNLOAD_DIR = ROOT / "data" / "interim" / "asuncion-city-boundary" / "downloads"
OUT_DIR = ROOT / "public" / "data" / "asuncion"

OUT_GEOJSON = OUT_DIR / "city-boundary.geojson"
OUT_META = OUT_DIR / "city-boundary.meta.json"
OUT_MANIFEST = OUT_DIR / "manifest.json"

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

CITY_ID = "asuncion"
CITY_NAME = "Asunción"
DEPARTMENT_CODE = "00"
DISTRICT_CODE = "00"
SOURCE_NAME = "INE Cartografía Digital 2022"
SOURCE_LAYER = "Distrito_Asuncion"
REJECTED_POINT_LAYER = "Ciudades_Asuncion"

ASUNCION_MIN_LON = -58.0
ASUNCION_MAX_LON = -57.0
ASUNCION_MIN_LAT = -26.0
ASUNCION_MAX_LAT = -25.0

DISTRICT_GEOJSON_PATTERN = re.compile(
    r"(^|/)Distrito_Asuncion\.geojson$",
    re.IGNORECASE,
)
DISTRICT_KML_PATTERN = re.compile(
    r"(^|/)Distrito_Asuncion\.kml$",
    re.IGNORECASE,
)
POINT_LAYER_PATTERN = re.compile(r"Ciudades_Asuncion", re.IGNORECASE)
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
        and not POINT_LAYER_PATTERN.search(name)
    ]
    if not matches:
        return None
    return min(matches, key=len)


def find_district_member(path: Path) -> tuple[str, str] | None:
    """Return (member, package) for Distrito_Asuncion, preferring GeoJSON."""
    names = list_archive_members(path)
    geojson_member = _pick_member(names, DISTRICT_GEOJSON_PATTERN)
    if geojson_member:
        return geojson_member, "geojson"
    kml_member = _pick_member(names, DISTRICT_KML_PATTERN)
    if kml_member:
        return kml_member, "kml"
    return None


def download_url(package: str) -> str:
    base = INE_GEOJSON_DOWNLOAD_BASE if package == "geojson" else INE_KML_DOWNLOAD_BASE
    return f"{base}/{quote(ASUNCION_RAR_NAME)}"


def cache_name_for_package(package: str) -> str:
    return GEOJSON_CACHE_NAME if package == "geojson" else KML_CACHE_NAME


def download_package(
    package: str,
    download_dir: Path,
    *,
    allow_network: bool,
) -> tuple[Path, str]:
    download_dir.mkdir(parents=True, exist_ok=True)
    cached = download_dir / cache_name_for_package(package)
    url = download_url(package)
    if cached.is_file() and cached.stat().st_size > 1024:
        return cached, url

    if not allow_network:
        msg = (
            f"Cannot obtain INE {package} cartography for Asunción: no cached file "
            f"at {cached} and network downloads are disabled. Official source: {url}"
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

    cached.write_bytes(response.content)
    return cached, url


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


def load_district_frame(archive_path: Path, member: str, package: str) -> gpd.GeoDataFrame:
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


def prepare_boundary(frame: gpd.GeoDataFrame) -> tuple[BaseGeometry, str]:
    source_crs = (
        f"EPSG:{frame.crs.to_epsg()}"
        if frame.crs is not None and frame.crs.to_epsg() is not None
        else (str(frame.crs) if frame.crs is not None else SOURCE_GEOJSON_CRS)
    )
    geographic = frame.to_crs(PUBLICATION_CRS)
    geographic["geometry"] = geographic.geometry.map(make_valid)
    metric = geographic.to_crs(METRIC_CRS)
    metric["geometry"] = metric.geometry.map(make_valid)
    published = metric.to_crs(PUBLICATION_CRS)
    published["geometry"] = published.geometry.map(
        lambda geom: round_coordinates(make_valid(geom), COORD_PRECISION)
    )

    geometries = [geom for geom in published.geometry if geom is not None and not geom.is_empty]
    if not geometries:
        msg = f"{SOURCE_LAYER} produced no valid polygon."
        raise ValueError(msg)
    if len(geometries) > 1:
        msg = (
            f"{SOURCE_LAYER} has {len(geometries)} features; expected one district "
            "polygon for Asunción."
        )
        raise ValueError(msg)

    geometry = make_valid(geometries[0])
    if geometry.geom_type not in {"Polygon", "MultiPolygon"}:
        msg = (
            f"{SOURCE_LAYER} geometry type is {geometry.geom_type}; expected Polygon "
            f"or MultiPolygon. Do not publish the {REJECTED_POINT_LAYER} point."
        )
        raise ValueError(msg)
    if not geometry.is_valid or geometry.is_empty:
        msg = f"{SOURCE_LAYER} geometry is invalid or empty after repair."
        raise ValueError(msg)
    if not _finite_coords(geometry):
        msg = f"{SOURCE_LAYER} contains non-finite coordinates."
        raise ValueError(msg)
    if not _asuncion_bounds_ok(geometry):
        msg = (
            f"{SOURCE_LAYER} bounds {geometry.bounds} fall outside the Asunción "
            f"window (lon {ASUNCION_MIN_LON}..{ASUNCION_MAX_LON}, "
            f"lat {ASUNCION_MIN_LAT}..{ASUNCION_MAX_LAT})."
        )
        raise ValueError(msg)
    return geometry, source_crs


def feature_properties() -> dict[str, str]:
    return {
        "city_id": CITY_ID,
        "name": CITY_NAME,
        "department_code": DEPARTMENT_CODE,
        "district_code": DISTRICT_CODE,
        "source": SOURCE_NAME,
        "source_layer": SOURCE_LAYER,
    }


def serialize_feature_collection(geometry: BaseGeometry) -> bytes:
    collection = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": PUBLICATION_CRS}},
        "features": [
            {
                "type": "Feature",
                "properties": feature_properties(),
                "geometry": mapping(geometry),
            }
        ],
    }
    payload = json.dumps(collection, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
    if len(payload) > MAX_BYTES:
        msg = f"Published city boundary exceeds {MAX_BYTES} bytes ({len(payload)})."
        raise ValueError(msg)
    return payload


def build_metadata(
    *,
    source: SourceExtract,
    source_crs: str,
    geometry: BaseGeometry,
    payload_bytes: int,
    capture_date: str,
) -> dict[str, Any]:
    minx, miny, maxx, maxy = geometry.bounds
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
        "feature_count": 1,
        "geometry_type": geometry.geom_type,
        "bbox": [minx, miny, maxx, maxy],
        "simplification": None,
        "files": {
            OUT_GEOJSON.name: {
                "bytes": payload_bytes,
                "feature_count": 1,
            }
        },
    }


CITY_BOUNDARY_MANIFEST_LAYER = {
    "id": "city-boundary",
    "label": "City boundary",
    "path": OUT_GEOJSON.name,
    "kind": "line",
    "meta_path": OUT_META.name,
}
MANIFEST_LAYER_ORDER = ("city-boundary", "neighborhoods", "road-network", "satellite")


def build_manifest(*, updated_at: str) -> dict[str, Any]:
    """Upsert the city-boundary entry and keep any other published layers."""
    return upsert_manifest_layer(
        manifest_path=OUT_MANIFEST,
        layer=CITY_BOUNDARY_MANIFEST_LAYER,
        updated_at=updated_at,
        preferred_order=MANIFEST_LAYER_ORDER,
    )


def try_load_from_archive(
    archive_path: Path,
    *,
    source_url: str,
    origin: str,
    preferred_package: str | None = None,
) -> tuple[gpd.GeoDataFrame, SourceExtract] | None:
    found = find_district_member(archive_path)
    if found is None:
        return None
    member, package = found
    if preferred_package and package != preferred_package:
        return None
    frame = load_district_frame(archive_path, member, package)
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
        except (OSError, ValueError, ImportError, RuntimeError) as exc:
            errors.append(f"raw {archive.name}: {exc}")
            continue
        if loaded is not None:
            return loaded
        errors.append(
            f"raw {archive.name}: no {SOURCE_LAYER} GeoJSON or KML layer "
            f"(refusing {REJECTED_POINT_LAYER})."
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
        except (OSError, ValueError, ImportError, RuntimeError, FileNotFoundError) as exc:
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


def export_city_boundary(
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
    geometry, source_crs = prepare_boundary(frame)
    payload = serialize_feature_collection(geometry)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_GEOJSON.write_bytes(payload)

    capture_date = date.today().isoformat()
    meta = build_metadata(
        source=source,
        source_crs=source_crs,
        geometry=geometry,
        payload_bytes=len(payload),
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
        "feature_count": 1,
        "geometry_type": geometry.geom_type,
        "bytes": len(payload),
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
                "PARAGUAY_ASUNCION_CITY_BOUNDARY_DOWNLOAD_DIR",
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
        summary = export_city_boundary(
            raw_dir=args.raw_dir.expanduser().resolve(),
            download_dir=args.download_dir.expanduser().resolve(),
            allow_network=not args.offline,
        )
    except (FileNotFoundError, RuntimeError, ValueError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
