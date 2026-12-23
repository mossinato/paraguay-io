#!/usr/bin/env python3
"""Prepare national department and district polygons from INE cartography.

INE source: *Cartografía Digital 2022* departmental KML packages published by the
Instituto Nacional de Estadística (INE), Paraguay
(https://www.ine.gov.py/microdatos/cartografia-digital-2022.php).

Departments ``00``–``09`` are read from local archives under ``data/raw/`` (one
file per department, e.g. ``00 ASUNCION.ZIP``). Departments ``10``–``17`` are
downloaded from the official publication into
``data/interim/ine-cartography/downloads/`` when not already cached. Nothing is
written into ``data/raw/``.

Metric processing uses EPSG:32721. Published GeoJSON uses EPSG:4326 (longitude,
latitude).

Outputs (gitignored under ``data/interim/ine-cartography/``):

- ``departments_4326.geojson`` — 18 features (codes ``00``–``17``)
- ``districts_4326.geojson`` — one feature per distrito nationwide
- ``sources.json`` — source URL per department, layers used, retrieval date,
  feature counts, and census code reconciliation

Dependencies (install once)::

    uv pip install geopandas pyogrio shapely requests rarfile

RAR archives (several departmental packages) also require an ``unrar`` binary on
``PATH`` or set ``UNRAR_TOOL`` to its location.

Reproduce::

    python3 scripts/prepare_ine_boundaries.py

Configure directories with ``--raw-dir``, ``--download-dir``, ``--output-dir`` or
environment variables ``PARAGUAY_INE_RAW_DIR``, ``PARAGUAY_INE_CARTOGRAPHY_DOWNLOAD_DIR``,
and ``PARAGUAY_INE_CARTOGRAPHY_OUTPUT_DIR``.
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
from datetime import date
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

import geopandas as gpd
import requests
from shapely import make_valid
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

try:
    import rarfile
except ImportError:  # pragma: no cover - optional until pip install
    rarfile = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT / "data" / "raw"
DEFAULT_DOWNLOAD_DIR = ROOT / "data" / "interim" / "ine-cartography" / "downloads"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "interim" / "ine-cartography"
CENSUS_DISTRICTS_PATH = ROOT / "data" / "interim" / "ine-census" / "district_population_2022.parquet"

INE_CARTOGRAPHY_PAGE_URL = (
    "https://www.ine.gov.py/microdatos/cartografia-digital-2022.php"
)
INE_KML_DOWNLOAD_BASE = (
    "https://www.ine.gov.py/microdatos/register/"
    "CARTOGRAFIA%20CENSAL%202022/CARTOGRAFIA%20CENSAL_KML"
)

METRIC_CRS = "EPSG:32721"
PUBLICATION_CRS = "EPSG:4326"

PARAGUAY_MIN_LON = -63.0
PARAGUAY_MAX_LON = -54.0
PARAGUAY_MIN_LAT = -28.0
PARAGUAY_MAX_LAT = -19.0

RAW_DEPARTMENT_CODES = tuple(f"{code:02d}" for code in range(10))
ALL_DEPARTMENT_CODES = tuple(f"{code:02d}" for code in range(18))

# Official KML RAR filenames on the INE site (note the historical typo for 03).
INE_KML_RAR_NAMES: dict[str, str] = {
    "00": "00 ASUNCION.rar",
    "01": "01 CONCEPCION.rar",
    "02": "02 SAN PEDRO.rar",
    "03": "03 COORDILLERA.rar",
    "04": "04 GUAIRA.rar",
    "05": "05 CAAGUAZU.rar",
    "06": "06 CAAZAPA.rar",
    "07": "07 ITAPUA.rar",
    "08": "08 MISIONES.rar",
    "09": "09 PARAGUARI.rar",
    "10": "10 ALTO PARANA.rar",
    "11": "11 CENTRAL.rar",
    "12": "12 NEEMBUCU.rar",
    "13": "13 AMAMBAY.rar",
    "14": "14 CANINDEYU.rar",
    "15": "15 PRESIDENTE HAYES.rar",
    "16": "16 BOQUERON.rar",
    "17": "17 ALTO PARAGUAY.rar",
}

DEPARTMENT_DISPLAY_NAMES: dict[str, str] = {
    "00": "ASUNCION",
    "01": "CONCEPCION",
    "02": "SAN PEDRO",
    "03": "CORDILLERA",
    "04": "GUAIRA",
    "05": "CAAGUAZU",
    "06": "CAAZAPA",
    "07": "ITAPUA",
    "08": "MISIONES",
    "09": "PARAGUARI",
    "10": "ALTO PARANA",
    "11": "CENTRAL",
    "12": "NEEMBUCU",
    "13": "AMAMBAY",
    "14": "CANINDEYU",
    "15": "PRESIDENTE HAYES",
    "16": "BOQUERON",
    "17": "ALTO PARAGUAY",
}

DEPARTAMENTO_LAYER_PATTERN = re.compile(r"departamento.*\.kml$", re.IGNORECASE)
DISTRITO_LAYER_PATTERN = re.compile(r"distritos?_.*\.kml$", re.IGNORECASE)
MANZANAS_LAYER_PATTERN = re.compile(r"manzanas?.*\.kml$", re.IGNORECASE)
BARRIOS_LAYER_PATTERN = re.compile(r"barrios?.*\.kml$", re.IGNORECASE)


@dataclass(frozen=True)
class ArchiveLayers:
    archive_path: Path
    department_member: str
    district_member: str
    district_strategy: str


@dataclass(frozen=True)
class PathsConfig:
    raw_dir: Path
    download_dir: Path
    output_dir: Path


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
        "Expected a ZIP or RAR package from INE Cartografía Digital 2022."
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
        msg = f"Expected extracted KML at {target}."
        raise FileNotFoundError(msg)
    return target


def _pick_layer_member(names: list[str], pattern: re.Pattern[str]) -> str | None:
    matches = [name for name in names if pattern.search(name)]
    if not matches:
        return None
    plural = [name for name in matches if re.search(r"distritos_", name, re.IGNORECASE)]
    if plural:
        return min(plural, key=len)
    return min(matches, key=len)


def choose_layers(path: Path) -> ArchiveLayers:
    names = list_archive_members(path)
    department = _pick_layer_member(names, DEPARTAMENTO_LAYER_PATTERN)
    if not department:
        msg = f"No Departamento_*.kml layer found in {path.name}."
        raise ValueError(msg)

    distrito = _pick_layer_member(names, DISTRITO_LAYER_PATTERN)
    strategy = "distrito_layer"
    if not distrito:
        manzanas = _pick_layer_member(names, MANZANAS_LAYER_PATTERN)
        if manzanas:
            distrito = manzanas
            strategy = "dissolve_manzanas"
        else:
            barrios = _pick_layer_member(names, BARRIOS_LAYER_PATTERN)
            if barrios:
                distrito = barrios
                strategy = "dissolve_barrios"
    if not distrito:
        msg = (
            f"No distrito, manzanas, or barrios KML layer found in {path.name}."
        )
        raise ValueError(msg)
    return ArchiveLayers(path, department, distrito, strategy)


def normalize_kml_columns(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Align INE field names across KML exports (some use truncated ``DIST_DESC_``)."""
    rename = {
        column: "DIST_DESC"
        for column in frame.columns
        if column in {"DIST_DESC_", "DIST_DESC__"}
    }
    if rename:
        frame = frame.rename(columns=rename)
    return frame


def load_kml_from_archive(archive_path: Path, member: str) -> gpd.GeoDataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        kml_path = extract_archive_member(archive_path, member, Path(tmp))
        frame = gpd.read_file(kml_path, driver="KML")
    frame = normalize_kml_columns(frame)
    if frame.crs is None:
        frame = frame.set_crs(PUBLICATION_CRS)
    elif frame.crs.to_epsg() != 4326:
        frame = frame.to_crs(PUBLICATION_CRS)
    return frame


def _first_non_null(series: Any) -> Any:
    for value in series:
        if value is None:
            continue
        if isinstance(value, float) and math.isnan(value):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def _normalize_code(value: Any, width: int = 2) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return text.zfill(width)
    match = re.search(r"\d+", text)
    if match:
        return match.group(0).zfill(width)
    return text


def _infer_from_clave(row: Any) -> tuple[str | None, str | None]:
    clave = getattr(row, "CLAVE", None)
    if clave is None and hasattr(row, "index") and "CLAVE" in row.index:
        clave = row["CLAVE"]
    text = _normalize_code(clave, width=4)
    if not text or len(text) < 4:
        return None, None
    return text[:2], text[2:4]


def _row_department_code(row: Any, fallback: str) -> str:
    code = _normalize_code(getattr(row, "DPTO", None))
    if code is None and hasattr(row, "index") and "DPTO" in row.index:
        code = _normalize_code(row["DPTO"])
    if code is None:
        dept_from_clave, _ = _infer_from_clave(row)
        code = dept_from_clave
    if code is None:
        return fallback
    return code.zfill(2)


def _row_district_code(row: Any) -> str | None:
    code = _normalize_code(getattr(row, "DISTRITO", None))
    if code is None and hasattr(row, "index") and "DISTRITO" in row.index:
        code = _normalize_code(row["DISTRITO"])
    if code is not None:
        return code.zfill(2)
    _, dist_from_clave = _infer_from_clave(row)
    return dist_from_clave


def _geometry_bounds_ok(geometry: BaseGeometry) -> bool:
    if geometry.is_empty:
        return False
    minx, miny, maxx, maxy = geometry.bounds
    return (
        minx >= PARAGUAY_MIN_LON
        and maxx <= PARAGUAY_MAX_LON
        and miny >= PARAGUAY_MIN_LAT
        and maxy <= PARAGUAY_MAX_LAT
    )


def _area_km2(geometry: BaseGeometry) -> float:
    metric = gpd.GeoSeries([geometry], crs=PUBLICATION_CRS).to_crs(METRIC_CRS).iloc[0]
    metric = make_valid(metric)
    return float(metric.area) / 1_000_000.0


def dissolve_districts(
    frame: gpd.GeoDataFrame,
    department_code: str,
    strategy: str,
) -> gpd.GeoDataFrame:
    if frame.empty:
        msg = f"District layer is empty for department {department_code}."
        raise ValueError(msg)

    working = frame.copy()
    working["_department_code"] = working.apply(
        lambda row: _row_department_code(row, department_code),
        axis=1,
    )
    mismatched = working.loc[working["_department_code"] != department_code]
    if not mismatched.empty and strategy == "distrito_layer":
        working = working.loc[working["_department_code"] == department_code].copy()
        if working.empty:
            working = frame.copy()
            working["_department_code"] = department_code

    if strategy == "distrito_layer":
        working["department_code"] = working["_department_code"]
        working["district_code"] = working.apply(_row_district_code, axis=1)
        if bool(working["district_code"].isna().any()):
            msg = (
                f"Missing DISTRITO/CLAVE codes in distrito layer for department "
                f"{department_code}."
            )
            raise ValueError(msg)
        return working

    working["department_code"] = working["_department_code"]
    working["district_code"] = working.apply(_row_district_code, axis=1)
    if bool(working["district_code"].isna().any()):
        msg = (
            f"Could not derive district_code for all features while dissolving "
            f"department {department_code} using strategy {strategy!r}."
        )
        raise ValueError(msg)

    rows: list[dict[str, Any]] = []
    grouped = working.groupby(["department_code", "district_code"], dropna=False)
    for keys, group in grouped:
        dept_code, district_code = cast(tuple[str, str], keys)
        geometry = make_valid(unary_union(group.geometry))
        if geometry.is_empty:
            continue
        department_name = (
            _first_non_null(group["DPTO_DESC"]) if "DPTO_DESC" in group.columns else None
        )
        district_name = (
            _first_non_null(group["DIST_DESC"]) if "DIST_DESC" in group.columns else None
        )
        clave = _first_non_null(group["CLAVE"]) if "CLAVE" in group.columns else None
        rows.append(
            {
                "department_code": dept_code,
                "district_code": district_code,
                "department_name": department_name,
                "district_name": district_name,
                "clave": str(clave) if clave is not None else None,
                "geometry": geometry,
            }
        )

    if not rows:
        msg = f"Dissolve produced no district polygons for department {department_code}."
        raise ValueError(msg)
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=working.crs)


def build_department_feature(
    frame: gpd.GeoDataFrame,
    department_code: str,
) -> dict[str, Any]:
    if frame.empty:
        msg = f"Department layer is empty for department {department_code}."
        raise ValueError(msg)

    working = frame.copy()
    working["_department_code"] = working.apply(
        lambda row: _row_department_code(row, department_code),
        axis=1,
    )
    subset = working.loc[working["_department_code"] == department_code]
    if subset.empty:
        subset = working

    geometry = make_valid(unary_union(subset.geometry))
    if geometry.is_empty:
        msg = f"Empty department geometry for {department_code}."
        raise ValueError(msg)

    department_name = None
    if "DPTO_DESC" in subset.columns:
        department_name = _first_non_null(subset["DPTO_DESC"])
    if department_name is None:
        department_name = DEPARTMENT_DISPLAY_NAMES.get(department_code, department_code)

    area_km2 = _area_km2(geometry)
    return {
        "department_code": department_code,
        "department_name": str(department_name),
        "area_km2": round(area_km2, 6),
        "geometry": geometry,
    }


def finalize_district_row(row: Any, department_code: str) -> dict[str, Any]:
    geometry = make_valid(row.geometry)
    if geometry.is_empty:
        msg = f"Empty district geometry in department {department_code}."
        raise ValueError(msg)

    district_code = row.get("district_code")
    if district_code is None:
        district_code = _row_district_code(row)
    if district_code is None:
        msg = f"Missing district_code in department {department_code}."
        raise ValueError(msg)
    district_code = str(district_code).zfill(2)

    department_name = row.get("department_name")
    if department_name is None and "DPTO_DESC" in row.index:
        department_name = _first_non_null([row["DPTO_DESC"]])
    if department_name is None:
        department_name = DEPARTMENT_DISPLAY_NAMES.get(department_code, department_code)

    district_name = row.get("district_name")
    if district_name is None and "DIST_DESC" in row.index:
        district_name = _first_non_null([row["DIST_DESC"]])
    if district_name is None:
        msg = (
            f"Missing district_name for {department_code}-{district_code}."
        )
        raise ValueError(msg)

    clave = row.get("clave")
    if clave is None and "CLAVE" in row.index:
        clave = row["CLAVE"]
    clave_value = str(clave) if clave is not None and str(clave).strip() else None

    return {
        "department_code": department_code,
        "department_name": str(department_name),
        "district_code": district_code,
        "district_name": str(district_name),
        "clave": clave_value,
        "area_km2": round(_area_km2(geometry), 6),
        "geometry": geometry,
    }


def _raw_archive_candidates(raw_dir: Path, department_code: str) -> list[Path]:
    patterns = (
        f"{department_code} *.ZIP",
        f"{department_code} *.KMZ",
        f"{department_code} *.zip",
        f"{department_code} *.kmz",
        f"{department_code} *.RAR",
        f"{department_code} *.rar",
    )
    found: list[Path] = []
    for pattern in patterns:
        found.extend(raw_dir.glob(pattern))
    return sorted({path.resolve() for path in found})


def resolve_raw_archive(raw_dir: Path, department_code: str) -> Path:
    if not raw_dir.is_dir():
        msg = (
            f"INE cartography directory not found: {raw_dir}. "
            "Mount or copy departmental archives under data/raw/ for departments 00–09."
        )
        raise FileNotFoundError(msg)

    candidates = _raw_archive_candidates(raw_dir, department_code)
    if not candidates:
        name_hint = INE_KML_RAR_NAMES.get(department_code, department_code)
        msg = (
            f"No local cartography archive found for department {department_code} "
            f"in {raw_dir}. Expected a file named like {name_hint!r}."
        )
        raise FileNotFoundError(msg)
    if len(candidates) > 1:
        msg = (
            f"Multiple cartography archives for department {department_code} in "
            f"{raw_dir}: {', '.join(path.name for path in candidates)}."
        )
        raise ValueError(msg)
    return candidates[0]


def download_url_for_department(department_code: str) -> str:
    rar_name = INE_KML_RAR_NAMES[department_code]
    return f"{INE_KML_DOWNLOAD_BASE}/{quote(rar_name)}"


def download_department_archive(
    department_code: str,
    download_dir: Path,
    *,
    allow_network: bool,
) -> tuple[Path, str]:
    download_dir.mkdir(parents=True, exist_ok=True)
    rar_name = INE_KML_RAR_NAMES[department_code]
    cached = download_dir / rar_name
    if cached.is_file() and cached.stat().st_size > 0:
        return cached, download_url_for_department(department_code)

    if not allow_network:
        msg = (
            f"Cannot obtain INE cartography for department {department_code} "
            f"({DEPARTMENT_DISPLAY_NAMES[department_code]}): no cached file at "
            f"{cached} and network downloads are disabled. "
            f"Official source: {download_url_for_department(department_code)}"
        )
        raise FileNotFoundError(msg)

    url = download_url_for_department(department_code)
    try:
        response = requests.get(url, timeout=120)
        response.raise_for_status()
    except requests.RequestException as exc:
        msg = (
            f"Failed to download INE cartography for department {department_code} "
            f"from {url}: {exc}"
        )
        raise RuntimeError(msg) from exc

    if len(response.content) < 1024:
        msg = (
            f"Download for department {department_code} from {url} returned "
            f"only {len(response.content)} bytes."
        )
        raise RuntimeError(msg)

    cached.write_bytes(response.content)
    return cached, url


def resolve_department_archive(
    department_code: str,
    paths: PathsConfig,
    *,
    allow_network: bool,
) -> tuple[Path, str, str]:
    """Return (archive_path, source_url, origin) where origin is raw or download."""
    if department_code in RAW_DEPARTMENT_CODES:
        archive = resolve_raw_archive(paths.raw_dir, department_code)
        return archive, INE_CARTOGRAPHY_PAGE_URL, "raw"

    archive, url = download_department_archive(
        department_code,
        paths.download_dir,
        allow_network=allow_network,
    )
    return archive, url, "download"


def validate_features(
    frame: gpd.GeoDataFrame,
    *,
    layer: str,
    required_columns: tuple[str, ...],
) -> None:
    for column in required_columns:
        if column not in frame.columns:
            msg = f"{layer}: missing required property {column!r}."
            raise ValueError(msg)
        if bool(frame[column].isna().any()):
            msg = f"{layer}: null values in required column {column!r}."
            raise ValueError(msg)

    if bool((frame["area_km2"] <= 0).any()):
        msg = f"{layer}: every feature must have area_km2 > 0."
        raise ValueError(msg)

    allowed = {"Polygon", "MultiPolygon"}
    geom_types = set(frame.geometry.geom_type)
    if not geom_types <= allowed:
        msg = f"{layer}: unexpected geometry types {sorted(geom_types)}."
        raise ValueError(msg)

    if frame.crs is None or frame.crs.to_epsg() != 4326:
        msg = f"{layer}: output must be EPSG:4326."
        raise ValueError(msg)

    for geometry in frame.geometry:
        geometry = make_valid(geometry)
        if geometry.is_empty or not geometry.is_valid:
            msg = f"{layer}: invalid or empty geometry encountered."
            raise ValueError(msg)
        if not _geometry_bounds_ok(geometry):
            bounds = geometry.bounds
            msg = (
                f"{layer}: geometry bounds {bounds} fall outside Paraguay "
                f"(lon {PARAGUAY_MIN_LON}..{PARAGUAY_MAX_LON}, "
                f"lat {PARAGUAY_MIN_LAT}..{PARAGUAY_MAX_LAT})."
            )
            raise ValueError(msg)


def compare_with_census(districts: gpd.GeoDataFrame) -> dict[str, Any]:
    if not CENSUS_DISTRICTS_PATH.is_file():
        return {
            "census_path": str(CENSUS_DISTRICTS_PATH.relative_to(ROOT)),
            "status": "census_table_missing",
            "notes": (
                "Run scripts/fetch_ine_census_population.py to compare district codes."
            ),
        }

    import pandas as pd

    census = pd.read_parquet(CENSUS_DISTRICTS_PATH)
    census_pairs = {
        (str(row["department_code"]).zfill(2), str(row["district_code"]).zfill(2))
        for _, row in census.iterrows()
    }
    boundary_pairs = {
        (str(row["department_code"]).zfill(2), str(row["district_code"]).zfill(2))
        for _, row in districts.iterrows()
    }
    census_by_pair = {
        (str(row["department_code"]).zfill(2), str(row["district_code"]).zfill(2)): row
        for _, row in census.iterrows()
    }
    boundary_by_pair = {
        (str(row["department_code"]).zfill(2), str(row["district_code"]).zfill(2)): row
        for _, row in districts.iterrows()
    }
    missing_in_boundaries = sorted(census_pairs - boundary_pairs)
    extra_in_boundaries = sorted(boundary_pairs - census_pairs)
    return {
        "census_path": str(CENSUS_DISTRICTS_PATH.relative_to(ROOT)),
        "census_district_count": len(census_pairs),
        "boundary_district_count": len(boundary_pairs),
        "missing_in_boundaries": [
            {
                "department_code": d,
                "district_code": c,
                "district_name": str(census_by_pair[(d, c)].get("district_name", "")),
            }
            for d, c in missing_in_boundaries
        ],
        "extra_in_boundaries": [
            {
                "department_code": d,
                "district_code": c,
                "district_name": str(boundary_by_pair[(d, c)].get("district_name", "")),
            }
            for d, c in extra_in_boundaries
        ],
        "status": (
            "matched"
            if not missing_in_boundaries and not extra_in_boundaries
            else "mismatch"
        ),
    }


def run(
    paths: PathsConfig,
    *,
    allow_network: bool,
) -> dict[str, Any]:
    department_rows: list[dict[str, Any]] = []
    district_rows: list[dict[str, Any]] = []
    per_department_sources: dict[str, Any] = {}

    for department_code in ALL_DEPARTMENT_CODES:
        archive_path, source_url, origin = resolve_department_archive(
            department_code,
            paths,
            allow_network=allow_network,
        )
        layers = choose_layers(archive_path)
        dept_frame = load_kml_from_archive(archive_path, layers.department_member)
        dist_source = load_kml_from_archive(archive_path, layers.district_member)
        dist_frame = dissolve_districts(
            dist_source,
            department_code,
            layers.district_strategy,
        )

        department_rows.append(build_department_feature(dept_frame, department_code))
        for _, row in dist_frame.iterrows():
            district_rows.append(finalize_district_row(row, department_code))

        per_department_sources[department_code] = {
            "department_name": DEPARTMENT_DISPLAY_NAMES[department_code],
            "source_url": source_url,
            "origin": origin,
            "local_archive": str(archive_path.relative_to(ROOT))
            if archive_path.is_relative_to(ROOT)
            else str(archive_path),
            "department_layer": layers.department_member,
            "district_layer": layers.district_member,
            "district_layer_strategy": layers.district_strategy,
            "department_feature_count": len(dept_frame),
            "district_feature_count": len(dist_frame),
        }

    departments = gpd.GeoDataFrame(department_rows, geometry="geometry", crs=PUBLICATION_CRS)
    districts = gpd.GeoDataFrame(district_rows, geometry="geometry", crs=PUBLICATION_CRS)

    departments = departments.dissolve(
        by="department_code",
        aggfunc={"department_name": "first", "area_km2": "sum"},
        as_index=False,
    )
    districts = districts.dissolve(
        by=["department_code", "district_code"],
        aggfunc={
            "department_name": "first",
            "district_name": "first",
            "clave": "first",
            "area_km2": "sum",
        },
        as_index=False,
    )
    departments["geometry"] = departments.geometry.apply(make_valid)
    districts["geometry"] = districts.geometry.apply(make_valid)

    if len(departments) != 18:
        msg = f"Expected 18 department features, got {len(departments)}."
        raise ValueError(msg)
    if set(departments["department_code"]) != set(ALL_DEPARTMENT_CODES):
        msg = (
            "Department codes are incomplete. "
            f"Missing: {sorted(set(ALL_DEPARTMENT_CODES) - set(departments['department_code']))}"
        )
        raise ValueError(msg)

    validate_features(
        departments,
        layer="departments",
        required_columns=("department_code", "department_name", "area_km2"),
    )
    validate_features(
        districts,
        layer="districts",
        required_columns=(
            "department_code",
            "department_name",
            "district_code",
            "district_name",
            "area_km2",
        ),
    )

    paths.output_dir.mkdir(parents=True, exist_ok=True)
    departments_path = paths.output_dir / "departments_4326.geojson"
    districts_path = paths.output_dir / "districts_4326.geojson"
    sources_path = paths.output_dir / "sources.json"

    departments[
        ["department_code", "department_name", "area_km2", "geometry"]
    ].to_file(departments_path, driver="GeoJSON")
    districts[
        [
            "department_code",
            "department_name",
            "district_code",
            "district_name",
            "clave",
            "area_km2",
            "geometry",
        ]
    ].to_file(districts_path, driver="GeoJSON")

    census_compare = compare_with_census(districts)
    metadata: dict[str, Any] = {
        "publisher": "INE (Instituto Nacional de Estadística), Paraguay",
        "publication": "Cartografía Digital 2022 — departmental KML packages",
        "publication_url": INE_CARTOGRAPHY_PAGE_URL,
        "retrieval_date": date.today().isoformat(),
        "processing": {
            "metric_crs": METRIC_CRS,
            "publication_crs": PUBLICATION_CRS,
        },
        "departments": per_department_sources,
        "outputs": {
            "departments_geojson": str(departments_path.relative_to(ROOT)),
            "districts_geojson": str(districts_path.relative_to(ROOT)),
            "department_feature_count": len(departments),
            "district_feature_count": len(districts),
        },
        "census_comparison": census_compare,
    }
    sources_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(os.environ.get("PARAGUAY_INE_RAW_DIR", DEFAULT_RAW_DIR)),
        help="Read-only INE cartography for departments 00–09",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "PARAGUAY_INE_CARTOGRAPHY_DOWNLOAD_DIR",
                DEFAULT_DOWNLOAD_DIR,
            )
        ),
        help="Cache for downloaded departmental archives (10–17)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "PARAGUAY_INE_CARTOGRAPHY_OUTPUT_DIR",
                DEFAULT_OUTPUT_DIR,
            )
        ),
        help="Directory for GeoJSON and sources.json",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not download missing departmental archives (10–17)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    paths = PathsConfig(
        raw_dir=args.raw_dir.expanduser().resolve(),
        download_dir=args.download_dir.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
    )
    try:
        metadata = run(paths, allow_network=not args.offline)
    except (FileNotFoundError, RuntimeError, ValueError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(json.dumps(metadata["outputs"], indent=2))
    comparison = metadata["census_comparison"]
    if comparison.get("status") == "mismatch":
        print(
            "WARNING: district codes differ from census table — see "
            f"{paths.output_dir / 'sources.json'}"
        )
    print(
        f"Wrote {metadata['outputs']['department_feature_count']} departments and "
        f"{metadata['outputs']['district_feature_count']} districts under "
        f"{paths.output_dir}"
    )


if __name__ == "__main__":
    main()