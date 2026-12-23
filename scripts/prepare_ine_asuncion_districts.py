#!/usr/bin/env python3
"""Prepare Asunción district polygons from INE departmental cartography.

INE source: official census cartography published by the Instituto Nacional de
Estadística (INE), *Cartografía Digital 2022* departmental KML packages
(https://www.ine.gov.py/microdatos/cartografia-digital-2022.php). Runtime
inputs are read-only ZIP archives under ``data/raw/`` (one file per department,
e.g. ``00 ASUNCION.ZIP``).

**Layer used (Asunción):** ``Distrito_Asuncion.kml`` inside the department ZIP
when present. That layer exposes distrito polygons with attributes ``DPTO``,
``DISTRITO``, ``DPTO_DESC``, ``DIST_DESC``, and ``CLAVE``. If the distrito
layer is missing, the script dissolves ``Manzanas_*`` or ``Barrios_*`` features
to distrito level grouping by ``DPTO`` + ``DISTRITO`` (``CLAVE`` first two
digits + next two digits when those fields are absent).

Metric work uses EPSG:32721 (UTM 21S). Output GeoJSON is EPSG:4326 (lon/lat).

Output (gitignored)::

    data/interim/ine-cartography/asuncion_districts_4326.geojson

Dependencies (install once, e.g. ``uv pip install geopandas pyogrio shapely``)::

    geopandas
    pyogrio
    shapely

Reproduce::

    python scripts/prepare_ine_asuncion_districts.py
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
from shapely import make_valid
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "interim" / "ine-cartography"
DEFAULT_OUTPUT = OUTPUT_DIR / "asuncion_districts_4326.geojson"

INE_CARTOGRAPHY_SOURCE_URL = (
    "https://www.ine.gov.py/microdatos/cartografia-digital-2022.php"
)
METRIC_CRS = "EPSG:32721"
PUBLICATION_CRS = "EPSG:4326"
ASUNCION_DEPARTMENT_CODE = "00"
MAX_GEOJSON_BYTES = 5 * 1024 * 1024
SIMPLIFY_TOLERANCE_M = 5.0

DISTRITO_LAYER_PATTERN = re.compile(r"distrito.*\.kml$", re.IGNORECASE)
MANZANAS_LAYER_PATTERN = re.compile(r"manzanas?.*\.kml$", re.IGNORECASE)
BARRIOS_LAYER_PATTERN = re.compile(r"barrios?.*\.kml$", re.IGNORECASE)


@dataclass(frozen=True)
class LayerChoice:
    archive_path: Path
    member_name: str
    strategy: str


def _asuncion_archive_candidates(raw_dir: Path) -> list[Path]:
    patterns = ("00 *.ZIP", "00 *.KMZ", "00 *.zip", "00 *.kmz")
    found: list[Path] = []
    for pattern in patterns:
        found.extend(raw_dir.glob(pattern))
    return sorted({p for p in found})


def resolve_asuncion_archive(raw_dir: Path) -> Path:
    if not raw_dir.is_dir():
        msg = (
            f"INE cartography directory not found: {raw_dir}. "
            "Mount or copy departmental ZIP archives under data/raw/."
        )
        raise FileNotFoundError(msg)

    candidates = _asuncion_archive_candidates(raw_dir)
    if not candidates:
        msg = (
            f"No Asunción cartography archive found in {raw_dir}. "
            "Expected a file named like '00 ASUNCION.ZIP'."
        )
        raise FileNotFoundError(msg)
    if len(candidates) > 1:
        msg = (
            f"Multiple Asunción archives found in {raw_dir}: "
            f"{', '.join(p.name for p in candidates)}. Keep a single file."
        )
        raise ValueError(msg)
    return candidates[0]


def _pick_layer_member(names: list[str], pattern: re.Pattern[str]) -> str | None:
    matches = [name for name in names if pattern.search(name)]
    if not matches:
        return None
    return min(matches, key=len)


def choose_source_layer(archive_path: Path) -> LayerChoice:
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        distrito = _pick_layer_member(names, DISTRITO_LAYER_PATTERN)
        if distrito:
            return LayerChoice(archive_path, distrito, "distrito_layer")
        manzanas = _pick_layer_member(names, MANZANAS_LAYER_PATTERN)
        if manzanas:
            return LayerChoice(archive_path, manzanas, "dissolve_manzanas")
        barrios = _pick_layer_member(names, BARRIOS_LAYER_PATTERN)
        if barrios:
            return LayerChoice(archive_path, barrios, "dissolve_barrios")

    msg = (
        f"No distrito, manzanas, or barrios KML layer found in {archive_path.name}."
    )
    raise ValueError(msg)


def load_kml_layer(choice: LayerChoice) -> gpd.GeoDataFrame:
    with zipfile.ZipFile(choice.archive_path) as archive, tempfile.TemporaryDirectory() as tmp:
        archive.extract(choice.member_name, tmp)
        kml_path = Path(tmp) / choice.member_name
        frame = gpd.read_file(kml_path, driver="KML")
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


def _row_department_code(row: Any) -> str:
    code = _normalize_code(getattr(row, "DPTO", None))
    if code is None and "DPTO" in row.index:
        code = _normalize_code(row["DPTO"])
    if code is None:
        dept_from_clave, _ = _infer_from_clave(row)
        code = dept_from_clave
    if code is None:
        return ASUNCION_DEPARTMENT_CODE
    return code.zfill(2)


def _row_district_code(row: Any) -> str | None:
    code = _normalize_code(getattr(row, "DISTRITO", None))
    if code is None and "DISTRITO" in row.index:
        code = _normalize_code(row["DISTRITO"])
    if code is not None:
        return code.zfill(2)
    _, dist_from_clave = _infer_from_clave(row)
    return dist_from_clave


def filter_asuncion(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if frame.empty:
        msg = "Cartography layer is empty."
        raise ValueError(msg)

    dept_codes = frame.apply(_row_department_code, axis=1)
    filtered = frame.loc[dept_codes == ASUNCION_DEPARTMENT_CODE].copy()
    if filtered.empty:
        msg = (
            "No features with DPTO/department_code '00' (Asunción) in the source layer."
        )
        raise ValueError(msg)
    return filtered


def dissolve_to_districts(frame: gpd.GeoDataFrame, strategy: str) -> gpd.GeoDataFrame:
    working = filter_asuncion(frame)
    if strategy == "distrito_layer" and len(working) >= 1:
        return working

    working = working.copy()
    working["department_code"] = working.apply(_row_department_code, axis=1)
    working["district_code"] = working.apply(_row_district_code, axis=1)
    if bool(working["district_code"].isna().any()):
        msg = (
            "Could not derive district_code for all features while dissolving "
            f"using strategy {strategy!r}. Ensure DISTRITO or CLAVE is present."
        )
        raise ValueError(msg)

    rows: list[dict[str, Any]] = []
    group_cols = ["department_code", "district_code"]
    grouped = working.groupby(group_cols, dropna=False)
    for keys, group in grouped:
        department_code, district_code = cast(tuple[str, str], keys)
        geometry = unary_union(group.geometry)
        geometry = make_valid(geometry)
        if geometry.is_empty:
            continue
        department_name = None
        if "DPTO_DESC" in group.columns:
            department_name = _first_non_null(group["DPTO_DESC"])
        district_name = None
        if "DIST_DESC" in group.columns:
            district_name = _first_non_null(group["DIST_DESC"])
        clave = None
        if "CLAVE" in group.columns:
            clave = _first_non_null(group["CLAVE"])
        rows.append(
            {
                "department_code": str(department_code),
                "district_code": str(district_code),
                "department_name": department_name or "ASUNCIÓN",
                "district_name": district_name or "ASUNCIÓN",
                "clave": str(clave) if clave is not None else None,
                "geometry": geometry,
            }
        )

    if not rows:
        msg = "Dissolve produced no district polygons."
        raise ValueError(msg)
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=working.crs)


def build_output_frame(frame: gpd.GeoDataFrame, strategy: str) -> gpd.GeoDataFrame:
    dissolved = dissolve_to_districts(frame, strategy)
    metric = dissolved.to_crs(METRIC_CRS)

    properties: list[dict[str, Any]] = []
    for idx, row in dissolved.iterrows():
        metric_geom = metric.loc[idx, "geometry"]
        metric_geom = make_valid(metric_geom)
        if metric_geom.is_empty:
            continue

        department_code = _row_department_code(row)
        district_code = _row_district_code(row)
        if district_code is None:
            msg = f"Missing district_code on feature index {idx}."
            raise ValueError(msg)

        department_name = None
        if "department_name" in dissolved.columns:
            department_name = dissolved.loc[idx, "department_name"]
        if department_name is None and "DPTO_DESC" in dissolved.columns:
            department_name = _first_non_null(dissolved.loc[[idx], "DPTO_DESC"])
        if department_name is None:
            department_name = "ASUNCIÓN"

        district_name = None
        if "DIST_DESC" in dissolved.columns:
            district_name = _first_non_null(dissolved.loc[[idx], "DIST_DESC"])
        if district_name is None and "district_name" in dissolved.columns:
            district_name = dissolved.loc[idx, "district_name"]
        if district_name is None:
            district_name = "ASUNCIÓN"

        clave = None
        if "CLAVE" in dissolved.columns:
            clave = _first_non_null(dissolved.loc[[idx], "CLAVE"])
        elif "clave" in dissolved.columns:
            clave = dissolved.loc[idx, "clave"]

        area_km2 = float(metric_geom.area) / 1_000_000.0
        properties.append(
            {
                "department_code": department_code,
                "department_name": str(department_name),
                "district_code": district_code,
                "district_name": str(district_name),
                "clave": str(clave) if clave is not None else None,
                "area_km2": round(area_km2, 6),
                "geometry": make_valid(dissolved.loc[idx, "geometry"]),
            }
        )

    if not properties:
        msg = "No valid district geometries to export."
        raise ValueError(msg)

    out = gpd.GeoDataFrame(properties, geometry="geometry", crs=PUBLICATION_CRS)
    out = out.dissolve(
        by=["department_code", "district_code"],
        aggfunc={
            "department_name": "first",
            "district_name": "first",
            "clave": "first",
            "area_km2": "sum",
        },
        as_index=False,
    )
    out["geometry"] = out.geometry.apply(make_valid)
    return out


def maybe_simplify(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    serialized = frame.to_json().encode("utf-8")
    if len(serialized) <= MAX_GEOJSON_BYTES:
        return frame

    metric = frame.to_crs(METRIC_CRS)
    tolerance = SIMPLIFY_TOLERANCE_M
    simplified = frame.copy()
    payload = b""
    for _ in range(8):
        metric_geom = metric.geometry.simplify(tolerance, preserve_topology=True)
        simplified = frame.copy()
        simplified["geometry"] = metric_geom.to_crs(PUBLICATION_CRS)
        simplified["geometry"] = simplified.geometry.apply(make_valid)
        payload = simplified.to_json().encode("utf-8")
        if len(payload) <= MAX_GEOJSON_BYTES:
            return simplified
        tolerance *= 1.5

    msg = (
        f"GeoJSON still exceeds {MAX_GEOJSON_BYTES} bytes after simplification "
        f"(last size {len(payload)} bytes)."
    )
    raise ValueError(msg)


def validate_output(frame: gpd.GeoDataFrame) -> None:
    required = ("department_code", "district_code", "district_name", "area_km2")
    columns = list(frame.columns)
    for column in required:
        if column not in columns:
            msg = f"Missing required property column {column!r}."
            raise ValueError(msg)
        if bool(frame[column].isna().any()):
            msg = f"Null values found in required column {column!r}."
            raise ValueError(msg)

    if bool((frame["area_km2"] <= 0).any()):
        msg = "Every feature must have area_km2 > 0."
        raise ValueError(msg)

    allowed = {"Polygon", "MultiPolygon"}
    geom_types = set(frame.geometry.geom_type)
    if not geom_types <= allowed:
        msg = f"Unexpected geometry types: {sorted(geom_types)}."
        raise ValueError(msg)

    if frame.crs is None or frame.crs.to_epsg() != 4326:
        msg = "Output must be in EPSG:4326."
        raise ValueError(msg)


def zip_layer_metadata(archive_path: Path, member_name: str) -> dict[str, Any]:
    with zipfile.ZipFile(archive_path) as archive:
        info = archive.getinfo(member_name)
    return {
        "compressed_size_bytes": info.compress_size,
        "uncompressed_size_bytes": info.file_size,
        "zip_last_modified": f"{info.date_time[0]:04d}-{info.date_time[1]:02d}-{info.date_time[2]:02d}",
    }


def write_geojson(frame: gpd.GeoDataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export = frame[
        [
            "department_code",
            "department_name",
            "district_code",
            "district_name",
            "clave",
            "area_km2",
            "geometry",
        ]
    ]
    export.to_file(output_path, driver="GeoJSON")


def run(output_path: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    archive = resolve_asuncion_archive(RAW_DIR)
    choice = choose_source_layer(archive)
    source = load_kml_layer(choice)
    districts = build_output_frame(source, choice.strategy)
    districts = maybe_simplify(districts)
    validate_output(districts)
    write_geojson(districts, output_path)

    file_size = output_path.stat().st_size
    metadata: dict[str, Any] = {
        "source": {
            "publisher": "INE (Instituto Nacional de Estadística), Paraguay",
            "publication": "Cartografía Digital 2022 — departmental KML packages",
            "source_url": INE_CARTOGRAPHY_SOURCE_URL,
            "local_archive": str((RAW_DIR / archive.name).relative_to(ROOT)),
            "layer_member": choice.member_name,
            "layer_strategy": choice.strategy,
            "layer_zip_metadata": zip_layer_metadata(archive, choice.member_name),
        },
        "processing": {
            "metric_crs": METRIC_CRS,
            "publication_crs": PUBLICATION_CRS,
            "processed_at": date.today().isoformat(),
        },
        "output": {
            "path": str(output_path.relative_to(ROOT)),
            "feature_count": len(districts),
            "size_bytes": file_size,
            "district_codes": sorted(districts["district_code"].unique().tolist()),
        },
    }
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path for interim GeoJSON output",
    )
    args = parser.parse_args()
    metadata = run(args.output)
    sidecar = args.output.parent / "asuncion_districts_sources.json"
    sidecar.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(
        f"Wrote {metadata['output']['feature_count']} district feature(s) to {args.output}"
    )


if __name__ == "__main__":
    main()