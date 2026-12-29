#!/usr/bin/env python3
"""Join INE 2022 census population to national boundary GeoJSON and publish layers.

Reads interim tables and cartography produced by:

- ``scripts/fetch_ine_census_population.py``
- ``scripts/prepare_ine_boundaries.py``

Writes committed artifacts under ``public/data/paraguay/``:

- ``population_departments.geojson``
- ``population_districts.geojson``
- ``population.meta.json``
- ``manifest.json``

Reproduce::

    python scripts/export_population_geojson.py

``--codes-only`` rewrites the district codes of the published file from the
census table and leaves names, geometry, and values as they are. It does not
need the cartography archives.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import pandas as pd
from shapely import make_valid
from shapely.geometry import Point, mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from district_codes import DistrictCodes  # noqa: E402

CENSUS_DIR = ROOT / "data" / "interim" / "ine-census"
CARTO_DIR = ROOT / "data" / "interim" / "ine-cartography"
OUT_DIR = ROOT / "public" / "data" / "paraguay"

DEPARTMENT_POP_PATH = CENSUS_DIR / "department_population_2022.parquet"
DISTRICT_POP_PATH = CENSUS_DIR / "district_population_2022.parquet"
DEPARTMENTS_GEO_PATH = CARTO_DIR / "departments_4326.geojson"
DISTRICTS_GEO_PATH = CARTO_DIR / "districts_4326.geojson"
CENSUS_SOURCES_PATH = CENSUS_DIR / "sources.json"
CARTO_SOURCES_PATH = CARTO_DIR / "sources.json"

OUT_DEPARTMENTS = OUT_DIR / "population_departments.geojson"
OUT_DISTRICTS = OUT_DIR / "population_districts.geojson"
OUT_META = OUT_DIR / "population.meta.json"
OUT_MANIFEST = OUT_DIR / "manifest.json"

METRIC_CRS = "EPSG:32721"
PUBLICATION_CRS = "EPSG:4326"
COORD_PRECISION = 5
MAX_BYTES = 2 * 1024 * 1024
CENSUS_YEAR = 2022
DATA_SOURCE = "INE CNPV 2022, Cuadro A1"
EXPECTED_NATIONAL_TOTAL = 6_109_903

PARAGUAY_MIN_LON = -63.0
PARAGUAY_MAX_LON = -54.0
PARAGUAY_MIN_LAT = -28.0
PARAGUAY_MAX_LAT = -19.0

# Douglas-Peucker tolerance in meters (EPSG:32721). Districts are the size driver;
# ~58 m keeps `population_districts.geojson` under 2 MB while smoothing zoom-12 edges.
DEFAULT_SIMPLIFY_TOLERANCE_M_DISTRICTS = 58.0
# Departments have far fewer vertices; a finer tolerance fits easily under the cap.
DEFAULT_SIMPLIFY_TOLERANCE_M_DEPARTMENTS = 40.0
DEFAULT_SIMPLIFY_TOLERANCE_M = DEFAULT_SIMPLIFY_TOLERANCE_M_DISTRICTS
DISTRICT_POPULATION_SUM_TOLERANCE = 0.001
POINT_PLACEHOLDER_OFFSET_M = 750.0


def normalize_label(value: str) -> str:
    text = unicodedata.normalize("NFKD", value)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.replace("'", "").replace("`", "")
    text = re.sub(r"[^A-Za-z0-9]+", " ", text).upper().strip()
    return text


def names_match(left: str, right: str) -> bool:
    return normalize_label(left) == normalize_label(right)


def json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (int, str, bool)):
        return value
    if pd.isna(value):
        return None
    return value


def int_or_null(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if pd.isna(value):
        return None
    return int(value)


def round_coordinates(geometry: BaseGeometry, precision: int) -> BaseGeometry:
    def _round(x: float, y: float, z: float | None = None) -> tuple[float, float]:
        return (round(x, precision), round(y, precision))

    return shapely_transform(_round, geometry)


def geometry_bounds_ok(geometry: BaseGeometry) -> bool:
    if geometry.is_empty:
        return False
    minx, miny, maxx, maxy = geometry.bounds
    return (
        minx >= PARAGUAY_MIN_LON
        and maxx <= PARAGUAY_MAX_LON
        and miny >= PARAGUAY_MIN_LAT
        and maxy <= PARAGUAY_MAX_LAT
    )


def simplify_frame(
    frame: gpd.GeoDataFrame,
    tolerance_m: float,
) -> gpd.GeoDataFrame:
    metric = frame.to_crs(METRIC_CRS)
    simplified = metric.copy()
    simplified["geometry"] = simplified.geometry.map(
        lambda geom: make_valid(geom).simplify(tolerance_m, preserve_topology=True)
    )
    out = simplified.to_crs(PUBLICATION_CRS)
    out["geometry"] = out.geometry.map(
        lambda geom: round_coordinates(make_valid(geom), COORD_PRECISION)
    )
    return out


def serialize_feature_collection(frame: gpd.GeoDataFrame) -> bytes:
    features: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            msg = "Encountered null or empty geometry while exporting."
            raise ValueError(msg)
        geom = make_valid(geom)
        if not geometry_bounds_ok(geom):
            msg = f"Geometry bounds outside Paraguay: {geom.bounds}"
            raise ValueError(msg)
        properties = {
            key: json_safe(row[key])
            for key in row.index
            if key != "geometry"
        }
        features.append(
            {
                "type": "Feature",
                "properties": properties,
                "geometry": mapping(geom),
            }
        )
    collection = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": PUBLICATION_CRS}},
        "features": features,
    }
    return json.dumps(collection, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def export_with_size_cap(
    frame: gpd.GeoDataFrame,
    path: Path,
    *,
    initial_tolerance_m: float,
) -> tuple[float, int]:
    tolerance = initial_tolerance_m
    payload = b""
    for _ in range(12):
        simplified = simplify_frame(frame, tolerance)
        payload = serialize_feature_collection(simplified)
        if len(payload) <= MAX_BYTES:
            path.write_bytes(payload)
            return tolerance, len(payload)
        tolerance *= 1.5
    msg = (
        f"Could not simplify {path.name} below {MAX_BYTES} bytes "
        f"(last attempt {len(payload)} bytes at {tolerance} m)."
    )
    raise ValueError(msg)


def zfill_boundary_codes(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = frame.copy()
    out["department_code"] = out["department_code"].astype(str).str.zfill(2)
    if "district_code" in out.columns:
        out["district_code"] = out["district_code"].astype(str).str.zfill(2)
    return cast(gpd.GeoDataFrame, out)


def zfill_population_table(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["department_code"] = out["department_code"].astype(str).str.zfill(2)
    if "district_code" in out.columns:
        out["district_code"] = out["district_code"].astype(str).str.zfill(2)
    return out


def match_departments(
    boundaries: gpd.GeoDataFrame,
    population: pd.DataFrame,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    boundaries = zfill_boundary_codes(boundaries)
    population = zfill_population_table(population)
    join_stats: dict[str, Any] = {
        "matched_by_code": 0,
        "matched_by_name": 0,
        "unmatched_boundaries": [],
        "unmatched_population": [],
        "name_fallback_matches": [],
    }
    pop_by_code = {
        row.department_code: row for _, row in population.iterrows()
    }
    rows: list[dict[str, Any]] = []
    used_codes: set[str] = set()

    for _, boundary in boundaries.iterrows():
        code = boundary.department_code
        pop = pop_by_code.get(code)
        method = None
        if pop is not None and names_match(
            str(boundary.department_name), str(pop.department_name)
        ):
            method = "code"
            join_stats["matched_by_code"] += 1
        else:
            candidates = population.loc[~population.department_code.isin(used_codes)]
            boundary_name = str(boundary.department_name)
            name_hits = candidates[
                candidates.department_name.map(
                    lambda name, bn=boundary_name: names_match(str(name), bn)
                )
            ]
            if len(name_hits) == 1:
                pop = name_hits.iloc[0]
                method = "name"
                join_stats["matched_by_name"] += 1
                join_stats["name_fallback_matches"].append(
                    {
                        "department_code_boundary": code,
                        "department_code_census": pop.department_code,
                        "department_name": str(boundary.department_name),
                        "match_method": method,
                    }
                )
            elif pop is not None:
                method = "code_forced"
                join_stats["matched_by_code"] += 1

        if pop is None:
            join_stats["unmatched_boundaries"].append(
                {
                    "department_code": code,
                    "department_name": str(boundary.department_name),
                }
            )
            continue

        used_codes.add(str(pop.department_code))
        area_km2 = float(boundary.area_km2)
        pop_total = int(pop.population_total)
        density = pop_total / area_km2 if area_km2 > 0 else None
        rows.append(
            {
                "department_code": str(pop.department_code),
                "department_name": str(pop.department_name),
                "population_total": pop_total,
                "population_urban": int_or_null(pop.population_urban),
                "population_rural": int_or_null(pop.population_rural),
                "area_km2": round(area_km2, 4),
                "population_density_per_km2": round(density, 4)
                if density is not None
                else None,
                "census_year": CENSUS_YEAR,
                "data_source": DATA_SOURCE,
                "geometry": boundary.geometry,
            }
        )

    for _, pop in population.iterrows():
        if pop.department_code not in used_codes:
            join_stats["unmatched_population"].append(
                {
                    "department_code": pop.department_code,
                    "department_name": str(pop.department_name),
                }
            )

    if join_stats["unmatched_boundaries"] or join_stats["unmatched_population"]:
        msg = f"Department join incomplete: {join_stats}"
        raise ValueError(msg)

    return gpd.GeoDataFrame(rows, crs=boundaries.crs), join_stats


def match_districts(
    boundaries: gpd.GeoDataFrame,
    population: pd.DataFrame,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Join on the official code. Names only confirm the join; they never make it."""
    boundaries = zfill_boundary_codes(boundaries)
    population = zfill_population_table(population)
    population.index = pd.Index(population.department_code + population.district_code)
    DistrictCodes.load().require_all(population.index)
    join_stats: dict[str, Any] = {
        "matched_by_code": 0,
        "unmatched_boundaries": [],
        "unmatched_population": [],
        "census_districts_without_geometry": [],
    }
    used_codes: set[str] = set()
    rows: list[dict[str, Any]] = []

    for _, boundary in boundaries.iterrows():
        code = boundary.department_code + boundary.district_code
        if code not in population.index or code in used_codes:
            join_stats["unmatched_boundaries"].append(
                {"code": code, "district_name": str(boundary.district_name)}
            )
            continue
        pop_row = population.loc[code]
        if not names_match(str(pop_row.district_name), str(boundary.district_name)):
            msg = (
                f"District {code} is {boundary.district_name!r} in the cartography and "
                f"{pop_row.district_name!r} in the census table."
            )
            raise ValueError(msg)
        join_stats["matched_by_code"] += 1
        used_codes.add(code)
        area_km2 = float(boundary.area_km2)
        pop_total = int(pop_row.population_total)
        density = pop_total / area_km2 if area_km2 > 0 else None
        rows.append(
            {
                "department_code": str(pop_row.department_code),
                "department_name": str(pop_row.department_name),
                "district_code": str(pop_row.district_code),
                "district_name": str(pop_row.district_name),
                "population_total": pop_total,
                "population_urban": int_or_null(pop_row.population_urban),
                "population_rural": int_or_null(pop_row.population_rural),
                "area_km2": round(area_km2, 4),
                "population_density_per_km2": round(density, 4)
                if density is not None
                else None,
                "census_year": CENSUS_YEAR,
                "data_source": DATA_SOURCE,
                "geometry": boundary.geometry,
            }
        )

    unused = population.loc[~population.index.isin(used_codes)]
    for _, pop_row in unused.iterrows():
        record = {
            "department_code": pop_row.department_code,
            "district_code": pop_row.district_code,
            "district_name": str(pop_row.district_name),
            "population_total": int(pop_row.population_total),
            "reason": (
                "No distrito polygon in INE Cartografía Digital 2022 interim "
                "boundaries (see ine-cartography sources.json census_comparison)."
            ),
        }
        join_stats["unmatched_population"].append(record)
        join_stats["census_districts_without_geometry"].append(record)

    if join_stats["unmatched_boundaries"]:
        msg = f"District boundary features without census match: {join_stats['unmatched_boundaries']}"
        raise ValueError(msg)

    return gpd.GeoDataFrame(rows, crs=boundaries.crs), join_stats


def district_placeholder_point(
    department_geometry: BaseGeometry,
    *,
    sequence: int,
) -> BaseGeometry:
    """Place a census distrito without polygon at a stable point inside its department."""
    base = make_valid(department_geometry).representative_point()
    if sequence == 0:
        return round_coordinates(base, COORD_PRECISION)
    metric = gpd.GeoSeries([base], crs=PUBLICATION_CRS).to_crs(METRIC_CRS)
    origin = metric.iloc[0]
    angle = sequence * 1.618033988749
    offset_m = POINT_PLACEHOLDER_OFFSET_M * sequence
    dept_metric = gpd.GeoSeries(
        [make_valid(department_geometry)],
        crs=PUBLICATION_CRS,
    ).to_crs(METRIC_CRS)
    shifted = Point(
        origin.x + offset_m * math.cos(angle),
        origin.y + offset_m * math.sin(angle),
    )
    if not dept_metric.iloc[0].contains(shifted):
        shifted = origin
    out = gpd.GeoSeries([shifted], crs=METRIC_CRS).to_crs(PUBLICATION_CRS).iloc[0]
    return round_coordinates(out, COORD_PRECISION)


def append_districts_without_geometry(
    dist_frame: gpd.GeoDataFrame,
    dist_join: dict[str, Any],
    district_population: pd.DataFrame,
    departments_geo: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    missing = dist_join.get("census_districts_without_geometry", [])
    if not missing:
        return dist_frame

    departments_geo = zfill_boundary_codes(departments_geo)
    district_population = zfill_population_table(district_population)
    dept_geoms = {
        str(row.department_code): row.geometry for _, row in departments_geo.iterrows()
    }
    pop_by_pair = {
        (str(row.department_code), str(row.district_code)): row
        for _, row in district_population.iterrows()
    }
    dept_sequence: dict[str, int] = {}
    placeholder_rows: list[dict[str, Any]] = []
    published_placeholders: list[dict[str, Any]] = []

    for record in missing:
        dept = str(record["department_code"])
        dist = str(record["district_code"])
        pop_row = pop_by_pair.get((dept, dist))
        if pop_row is None:
            msg = f"Missing census row for placeholder distrito {dept}-{dist}"
            raise ValueError(msg)
        dept_geom = dept_geoms.get(dept)
        if dept_geom is None:
            msg = f"No department geometry for placeholder distrito {dept}-{dist}"
            raise ValueError(msg)
        seq = dept_sequence.get(dept, 0)
        dept_sequence[dept] = seq + 1
        point = district_placeholder_point(dept_geom, sequence=seq)
        if not geometry_bounds_ok(point):
            msg = f"Placeholder point outside Paraguay for {dept}-{dist}: {point.bounds}"
            raise ValueError(msg)
        placeholder_rows.append(
            {
                "department_code": dept,
                "department_name": str(pop_row.department_name),
                "district_code": dist,
                "district_name": str(pop_row.district_name),
                "population_total": int(pop_row.population_total),
                "population_urban": int_or_null(pop_row.population_urban),
                "population_rural": int_or_null(pop_row.population_rural),
                "area_km2": None,
                "population_density_per_km2": None,
                "census_year": CENSUS_YEAR,
                "data_source": DATA_SOURCE,
                "geometry": point,
            }
        )
        published_placeholders.append(
            {
                **record,
                "geometry_type": "point_placeholder",
                "reason": (
                    record.get("reason", "")
                    + " Published as a point placeholder inside the department "
                    "boundary so district population totals match the national census."
                ).strip(),
            }
        )

    dist_join["census_districts_without_geometry"] = published_placeholders
    dist_join["published_point_placeholder_count"] = len(placeholder_rows)
    extra = gpd.GeoDataFrame(placeholder_rows, crs=dist_frame.crs)
    return cast(
        gpd.GeoDataFrame,
        gpd.GeoDataFrame(pd.concat([dist_frame, extra], ignore_index=True), crs=dist_frame.crs),
    )


def assert_district_population_sum(dist_frame: gpd.GeoDataFrame, national_total: int) -> None:
    dist_sum = int(dist_frame["population_total"].sum())
    gap = abs(national_total - dist_sum) / national_total
    if gap > DISTRICT_POPULATION_SUM_TOLERANCE:
        msg = (
            f"District population sum {dist_sum} differs from national total "
            f"{national_total} by {gap * 100:.4f}% (tolerance "
            f"{DISTRICT_POPULATION_SUM_TOLERANCE * 100:.1f}%)."
        )
        raise ValueError(msg)


def load_sources() -> dict[str, Any]:
    census_sources: dict[str, Any] = {}
    carto_sources: dict[str, Any] = {}
    if CENSUS_SOURCES_PATH.is_file():
        census_sources = json.loads(CENSUS_SOURCES_PATH.read_text(encoding="utf-8"))
    if CARTO_SOURCES_PATH.is_file():
        carto_sources = json.loads(CARTO_SOURCES_PATH.read_text(encoding="utf-8"))
    source_urls = list(census_sources.get("source_urls", []))
    carto_url = carto_sources.get("publication_url")
    if carto_url and carto_url not in source_urls:
        source_urls.append(carto_url)
    retrieved_at = census_sources.get("retrieved_at") or carto_sources.get(
        "retrieval_date"
    )
    return {
        "source_urls": source_urls,
        "retrieved_at": retrieved_at or date.today().isoformat(),
        "census_sources_path": str(CENSUS_SOURCES_PATH.relative_to(ROOT)),
        "cartography_sources_path": str(CARTO_SOURCES_PATH.relative_to(ROOT)),
    }


def require_inputs() -> None:
    missing = [
        path
        for path in (
            DEPARTMENT_POP_PATH,
            DISTRICT_POP_PATH,
            DEPARTMENTS_GEO_PATH,
            DISTRICTS_GEO_PATH,
        )
        if not path.is_file()
    ]
    if missing:
        lines = "\n".join(f"  - {path.relative_to(ROOT)}" for path in missing)
        msg = (
            "Missing interim inputs. Run fetch_ine_census_population.py and "
            f"prepare_ine_boundaries.py first:\n{lines}"
        )
        raise FileNotFoundError(msg)


def build_metadata(
    *,
    dept_frame: gpd.GeoDataFrame,
    dist_frame: gpd.GeoDataFrame,
    dept_join: dict[str, Any],
    dist_join: dict[str, Any],
    dept_tolerance_m: float,
    dist_tolerance_m: float,
    dept_bytes: int,
    dist_bytes: int,
    department_population: pd.DataFrame,
) -> dict[str, Any]:
    national_from_census = int(department_population["population_total"].sum())
    dept_sum = int(dept_frame["population_total"].sum())
    dist_sum = int(dist_frame["population_total"].sum())
    without_geom = dist_join.get("census_districts_without_geometry", [])
    missing_pop = sum(row["population_total"] for row in without_geom)
    point_placeholders = int(dist_join.get("published_point_placeholder_count", 0))
    return {
        **load_sources(),
        "census_year": CENSUS_YEAR,
        "data_source": DATA_SOURCE,
        "coordinate_reference_system": PUBLICATION_CRS,
        "coordinate_decimal_places": COORD_PRECISION,
        "simplification": {
            "metric_crs": METRIC_CRS,
            "preserve_topology": True,
            "max_output_bytes_per_file": MAX_BYTES,
            "tolerance_m_departments": dept_tolerance_m,
            "tolerance_m_districts": dist_tolerance_m,
        },
        "expected_national_population_total": EXPECTED_NATIONAL_TOTAL,
        "census_department_population_sum": national_from_census,
        "published_department_feature_count": len(dept_frame),
        "published_department_population_sum": dept_sum,
        "published_district_feature_count": len(dist_frame),
        "published_district_population_sum": dist_sum,
        "published_district_point_placeholder_count": point_placeholders,
        "population_in_census_districts_without_geometry": missing_pop,
        "published_district_population_gap_vs_national": national_from_census - dist_sum,
        "published_district_population_gap_percent": round(
            (national_from_census - dist_sum) / national_from_census * 100.0, 4
        ),
        "district_population_sum_tolerance_percent": DISTRICT_POPULATION_SUM_TOLERANCE * 100.0,
        "files": {
            "population_departments.geojson": {
                "bytes": dept_bytes,
                "feature_count": len(dept_frame),
            },
            "population_districts.geojson": {
                "bytes": dist_bytes,
                "feature_count": len(dist_frame),
            },
        },
        "join_statistics": {
            "departments": dept_join,
            "districts": dist_join,
        },
    }


def manifest_updated_at_from_retrieved(retrieved_at: str) -> str:
    if "T" in retrieved_at:
        if retrieved_at.endswith("Z") or "+" in retrieved_at:
            return retrieved_at
        return f"{retrieved_at}Z"
    return f"{retrieved_at}T00:00:00Z"


def build_manifest(*, retrieved_at: str | None = None) -> dict[str, Any]:
    stamp = manifest_updated_at_from_retrieved(
        retrieved_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    return {
        "region_id": "paraguay",
        "crs": PUBLICATION_CRS,
        "layers": [
            {
                "id": "population-departments",
                "label": "Population by department",
                "path": OUT_DEPARTMENTS.name,
                "kind": "fill",
                "meta_path": OUT_META.name,
            },
            {
                "id": "population-districts",
                "label": "Population by district",
                "path": OUT_DISTRICTS.name,
                "kind": "fill",
                "meta_path": OUT_META.name,
            },
        ],
        "updated_at": stamp,
    }


def layers_of_other_exports(own: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Manifest layers published by other scripts, which a rebuild must keep."""
    if not OUT_MANIFEST.is_file():
        return []
    own_ids = {layer["id"] for layer in own}
    published = json.loads(OUT_MANIFEST.read_text(encoding="utf-8"))["layers"]
    return [layer for layer in published if layer["id"] not in own_ids]


def correct_published_codes() -> dict[str, Any]:
    """Rewrite only ``district_code`` in the published districts file.

    Each published name is resolved to its official code, and the census row
    with that code must hold the published population. Anything else raises.
    """
    if not DISTRICT_POP_PATH.is_file():
        msg = f"Missing {DISTRICT_POP_PATH}. Run fetch_ine_census_population.py first."
        raise FileNotFoundError(msg)
    population = zfill_population_table(pd.read_parquet(DISTRICT_POP_PATH))
    population.index = pd.Index(population.department_code + population.district_code)
    codes = DistrictCodes.load()
    collection = json.loads(OUT_DISTRICTS.read_text(encoding="utf-8"))
    corrected: list[dict[str, str]] = []
    published: list[str] = []
    for feature in collection["features"]:
        properties = feature["properties"]
        name = properties["district_name"]
        code = codes.resolve(properties["department_code"], name)
        census = population.loc[code]
        for field in ("population_total", "population_urban", "population_rural"):
            if properties[field] != int_or_null(census[field]):
                raise ValueError(f"{code} {name}: {field} differs from the census table.")
        published.append(code)
        if properties["district_code"] != code[2:]:
            corrected.append(
                {
                    "district_name": name,
                    "from": properties["department_code"] + properties["district_code"],
                    "to": code,
                }
            )
            properties["district_code"] = code[2:]
    codes.require_all(published)
    payload = json.dumps(collection, separators=(",", ":"), ensure_ascii=False)
    OUT_DISTRICTS.write_bytes(payload.encode("utf-8"))

    meta = json.loads(OUT_META.read_text(encoding="utf-8"))
    joins = meta["join_statistics"]["districts"]
    placeholders = joins["census_districts_without_geometry"]
    meta["join_statistics"]["districts"] = {
        "matched_by_code": len(published) - len(placeholders),
        "unmatched_boundaries": joins["unmatched_boundaries"],
        "unmatched_population": joins["unmatched_population"],
        "census_districts_without_geometry": placeholders,
        "published_point_placeholder_count": joins["published_point_placeholder_count"],
    }
    meta["files"][OUT_DISTRICTS.name]["bytes"] = OUT_DISTRICTS.stat().st_size
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"districts": str(OUT_DISTRICTS.relative_to(ROOT)), "corrected_codes": corrected}


def export_population(
    *,
    simplify_tolerance_m_departments: float = DEFAULT_SIMPLIFY_TOLERANCE_M_DEPARTMENTS,
    simplify_tolerance_m_districts: float = DEFAULT_SIMPLIFY_TOLERANCE_M_DISTRICTS,
) -> dict[str, Any]:
    require_inputs()
    department_population = pd.read_parquet(DEPARTMENT_POP_PATH)
    district_population = pd.read_parquet(DISTRICT_POP_PATH)
    departments_geo = gpd.read_file(DEPARTMENTS_GEO_PATH)
    districts_geo = gpd.read_file(DISTRICTS_GEO_PATH)

    dept_frame, dept_join = match_departments(departments_geo, department_population)
    dist_frame, dist_join = match_districts(districts_geo, district_population)
    dist_frame = append_districts_without_geometry(
        dist_frame,
        dist_join,
        district_population,
        departments_geo,
    )

    national_from_census = int(department_population["population_total"].sum())
    assert_district_population_sum(dist_frame, national_from_census)
    if int(dept_frame["population_total"].sum()) != national_from_census:
        msg = "Department population sum does not match census national total."
        raise ValueError(msg)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dept_tolerance, dept_bytes = export_with_size_cap(
        dept_frame,
        OUT_DEPARTMENTS,
        initial_tolerance_m=simplify_tolerance_m_departments,
    )
    dist_tolerance, dist_bytes = export_with_size_cap(
        dist_frame,
        OUT_DISTRICTS,
        initial_tolerance_m=simplify_tolerance_m_districts,
    )

    meta = build_metadata(
        dept_frame=dept_frame,
        dist_frame=dist_frame,
        dept_join=dept_join,
        dist_join=dist_join,
        dept_tolerance_m=dept_tolerance,
        dist_tolerance_m=dist_tolerance,
        dept_bytes=dept_bytes,
        dist_bytes=dist_bytes,
        department_population=department_population,
    )
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = build_manifest(retrieved_at=str(meta.get("retrieved_at", "")))
    manifest["layers"].extend(layers_of_other_exports(manifest["layers"]))
    OUT_MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "departments": str(OUT_DEPARTMENTS.relative_to(ROOT)),
        "districts": str(OUT_DISTRICTS.relative_to(ROOT)),
        "metadata": str(OUT_META.relative_to(ROOT)),
        "manifest": str(OUT_MANIFEST.relative_to(ROOT)),
        "department_feature_count": len(dept_frame),
        "district_feature_count": len(dist_frame),
        "national_population_total": national_from_census,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--simplify-tolerance-m-departments",
        type=float,
        default=DEFAULT_SIMPLIFY_TOLERANCE_M_DEPARTMENTS,
        help="Initial Douglas-Peucker tolerance for departments (EPSG:32721); "
        "increases automatically if output exceeds 2 MB.",
    )
    parser.add_argument(
        "--simplify-tolerance-m-districts",
        type=float,
        default=DEFAULT_SIMPLIFY_TOLERANCE_M_DISTRICTS,
        help="Initial Douglas-Peucker tolerance for districts (EPSG:32721); "
        "increases automatically if output exceeds 2 MB.",
    )
    parser.add_argument(
        "--simplify-tolerance-m",
        type=float,
        default=None,
        help="Set both department and district tolerances to the same value (overrides "
        "the per-layer defaults).",
    )
    parser.add_argument(
        "--codes-only",
        action="store_true",
        help="Only correct the district codes of the published file.",
    )
    args = parser.parse_args()
    if args.codes_only:
        print(json.dumps(correct_published_codes(), indent=2, ensure_ascii=False))
        return
    dept_tol = args.simplify_tolerance_m_departments
    dist_tol = args.simplify_tolerance_m_districts
    if args.simplify_tolerance_m is not None:
        dept_tol = dist_tol = args.simplify_tolerance_m
    summary = export_population(
        simplify_tolerance_m_departments=dept_tol,
        simplify_tolerance_m_districts=dist_tol,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()