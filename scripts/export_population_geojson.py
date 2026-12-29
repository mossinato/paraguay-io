#!/usr/bin/env python3
"""Join INE 2022 census population to INE 2022 districts and publish the layers.

Reads:

- the census tables of ``scripts/fetch_ine_census_population.py``
- the district polygons of INE *Cartografía Digital 2022*, from the same country
  package as ``scripts/export_paraguay_cartography.py``. It is downloaded (about
  110 MB) into ``data/interim/ine-national/`` when it is not there yet

Writes committed artifacts under ``public/data/paraguay/``:

- ``population_departments.geojson``
- ``population_districts.geojson``
- ``population.meta.json``
- ``manifest.json``, keeping the layers of other exports

Departments are the union of their published districts, so both layers draw the
same borders. The indicator maps use these two files as their boundaries.

Dependencies (install once)::

    uv pip install geopandas pyarrow pyogrio shapely requests rarfile pmtiles mapbox-vector-tile

Also requires ``unrar``, or ``UNRAR_TOOL`` set to its location.

Reproduce::

    python scripts/fetch_ine_census_population.py
    python scripts/export_population_geojson.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import pandas as pd
import shapely
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_paraguay_cartography as cartography  # noqa: E402
from district_codes import DistrictCodes, normalize_label  # noqa: E402
from shared_borders import simplify_shared_borders  # noqa: E402

CENSUS_DIR = ROOT / "data" / "interim" / "ine-census"
OUT_DIR = ROOT / "public" / "data" / "paraguay"

DEPARTMENT_POP_PATH = CENSUS_DIR / "department_population_2022.parquet"
DISTRICT_POP_PATH = CENSUS_DIR / "district_population_2022.parquet"
CENSUS_SOURCES_PATH = CENSUS_DIR / "sources.json"

OUT_DEPARTMENTS = OUT_DIR / "population_departments.geojson"
OUT_DISTRICTS = OUT_DIR / "population_districts.geojson"
OUT_META = OUT_DIR / "population.meta.json"
OUT_MANIFEST = OUT_DIR / "manifest.json"

METRIC_CRS = "EPSG:32721"
PUBLICATION_CRS = "EPSG:4326"
COORD_PRECISION = 5
# The page loads both files when it opens, so they must stay small. 60 m is about
# two pixels at zoom 12.
SIMPLIFY_TOLERANCE_M = 60.0
MAX_BYTES = 2 * 1024 * 1024
CENSUS_YEAR = 2022
DATA_SOURCE = "INE CNPV 2022, Cuadro A1"
EXPECTED_NATIONAL_TOTAL = 6_109_903
POPULATION_COLUMNS = ("population_total", "population_urban", "population_rural")


def int_or_null(value: Any) -> int | None:
    return None if pd.isna(value) else int(value)


def read_population(path: Path, code_columns: list[str]) -> pd.DataFrame:
    """Read an interim census table, indexed by its official code."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run fetch_ine_census_population.py first.")
    table = pd.read_parquet(path)
    for column in code_columns:
        table[column] = table[column].astype(str).str.zfill(2)
    table.index = pd.Index(table[code_columns].agg("".join, axis=1))
    total = sum(table["population_total"].tolist())
    if total != EXPECTED_NATIONAL_TOTAL:
        raise ValueError(f"{path.name} adds up to {total}; expected {EXPECTED_NATIONAL_TOTAL}.")
    return table


def check_names(boundary_names: pd.Series, census_names: pd.Series) -> None:
    """Names only confirm a join by code; they never make it."""
    for code, name in boundary_names.items():
        if normalize_label(str(name)) != normalize_label(str(census_names[code])):
            raise ValueError(
                f"{code} is {name!r} in the cartography and {census_names[code]!r} in the census."
            )


def population_layer(
    population: pd.DataFrame, names: list[str], area_km2: pd.Series, geometry: gpd.GeoSeries
) -> gpd.GeoDataFrame:
    """One feature per census row. ``names`` lists the code and name columns to keep."""
    area = area_km2[population.index]
    columns: dict[str, Any] = {name: population[name].astype(str) for name in names}
    for column in POPULATION_COLUMNS:
        columns[column] = population[column]
    columns["area_km2"] = area.round(4)
    columns["population_density_per_km2"] = (population["population_total"] / area).round(4)
    return gpd.GeoDataFrame(columns, geometry=geometry[population.index], crs=geometry.crs)


def write_layer(layer: gpd.GeoDataFrame, path: Path) -> None:
    features: list[dict[str, Any]] = []
    for row in layer.to_dict("records"):
        geometry = row.pop("geometry")
        row.update({column: int_or_null(row[column]) for column in POPULATION_COLUMNS})
        features.append(
            {
                "type": "Feature",
                "properties": {**row, "census_year": CENSUS_YEAR, "data_source": DATA_SOURCE},
                "geometry": mapping(geometry),
            }
        )
    collection = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": PUBLICATION_CRS}},
        "features": features,
    }
    payload = json.dumps(
        collection, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    if len(payload) > MAX_BYTES:
        raise ValueError(
            f"{path.name} is {len(payload)} bytes; the limit is {MAX_BYTES}. "
            "Raise --simplify-tolerance-m."
        )
    path.write_bytes(payload)


def build_layers(
    boundaries: gpd.GeoDataFrame,
    districts: pd.DataFrame,
    departments: pd.DataFrame,
    tolerance_m: float,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    boundaries = cast(gpd.GeoDataFrame, boundaries.set_index("clave_dist"))
    codes = DistrictCodes.load()
    codes.require_all(boundaries.index)
    codes.require_all(districts.index)
    check_names(cast(pd.Series, boundaries["name"]), cast(pd.Series, districts["district_name"]))
    by_department = cast(
        pd.Series, districts.groupby("department_code")["population_total"].sum()
    )
    if by_department.to_dict() != cast(pd.Series, departments["population_total"]).to_dict():
        raise ValueError("The districts do not add up to the census total of each department.")

    area_km2 = boundaries.geometry.to_crs(METRIC_CRS).area / 1e6
    geometry = simplify_shared_borders(
        boundaries,
        tolerance_m=tolerance_m,
        metric_crs=METRIC_CRS,
        precision=COORD_PRECISION,
    )
    department_of = boundaries["department_code"]
    department_geometry = geometry.groupby(department_of).agg(
        lambda parts: shapely.coverage_union_all(parts.to_numpy())
    )
    names = ["department_code", "department_name"]
    return (
        population_layer(
            departments,
            names,
            cast(pd.Series, area_km2.groupby(department_of).sum()),
            gpd.GeoSeries(department_geometry, crs=geometry.crs),
        ),
        population_layer(
            districts, [*names, "district_code", "district_name"], area_km2, geometry
        ),
    )


def build_metadata(
    archive: dict[str, Any],
    departments: gpd.GeoDataFrame,
    districts: gpd.GeoDataFrame,
    tolerance_m: float,
) -> dict[str, Any]:
    census = json.loads(CENSUS_SOURCES_PATH.read_text(encoding="utf-8"))
    return {
        "census_year": CENSUS_YEAR,
        "data_source": DATA_SOURCE,
        "source_urls": census["source_urls"],
        "retrieved_at": census["retrieved_at"],
        "boundaries": {
            "source": cartography.SOURCE_NAME,
            "source_layer": cartography.DISTRICTS.source_layer,
            "year": 2022,
            "source_url": cartography.SOURCE_URL,
            "publication_url": cartography.PUBLICATION_URL,
            "source_last_modified": archive["last_modified"],
            "source_sha256": archive["sha256"],
            "retrieved_at": archive["retrieved"],
            "departments": "Union of the published districts of each department.",
            "note": "INE describes these boundaries as referential.",
        },
        "coordinate_reference_system": PUBLICATION_CRS,
        "coordinate_decimal_places": COORD_PRECISION,
        "area_crs": METRIC_CRS,
        "simplification": {
            "metric_crs": METRIC_CRS,
            "tolerance_m": tolerance_m,
            "shared_borders": True,
            "max_output_bytes_per_file": MAX_BYTES,
        },
        "national_population_total": EXPECTED_NATIONAL_TOTAL,
        "files": {
            path.name: {
                "bytes": path.stat().st_size,
                "feature_count": len(layer),
                "population_total": sum(layer["population_total"].tolist()),
            }
            for path, layer in ((OUT_DEPARTMENTS, departments), (OUT_DISTRICTS, districts))
        },
    }


def build_manifest() -> dict[str, Any]:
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
        "updated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def layers_of_other_exports(own: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Manifest layers published by other scripts, which a rebuild must keep."""
    if not OUT_MANIFEST.is_file():
        return []
    own_ids = {layer["id"] for layer in own}
    published = json.loads(OUT_MANIFEST.read_text(encoding="utf-8"))["layers"]
    return [layer for layer in published if layer["id"] not in own_ids]


def export_population(
    *, work_dir: Path, allow_network: bool, tolerance_m: float
) -> dict[str, Any]:
    district_population = read_population(DISTRICT_POP_PATH, ["department_code", "district_code"])
    department_population = read_population(DEPARTMENT_POP_PATH, ["department_code"])
    archive = cartography.fetch_archive(work_dir, allow_network=allow_network)
    source = cartography.DISTRICTS
    boundaries, _ = cartography.prepare_districts(
        cartography.read_layer(
            archive["path"], work_dir, source.source_layer, source.expected_count
        )
    )
    departments, districts = build_layers(
        boundaries, district_population, department_population, tolerance_m
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_layer(departments, OUT_DEPARTMENTS)
    write_layer(districts, OUT_DISTRICTS)
    meta = build_metadata(archive, departments, districts, tolerance_m)
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = build_manifest()
    manifest["layers"].extend(layers_of_other_exports(manifest["layers"]))
    OUT_MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return meta["files"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=cartography.DEFAULT_WORK_DIR)
    parser.add_argument(
        "--no-download", action="store_true", help="Fail when the INE package is not cached."
    )
    parser.add_argument(
        "--simplify-tolerance-m",
        type=float,
        default=SIMPLIFY_TOLERANCE_M,
        help="Largest distance a border may move, in meters.",
    )
    args = parser.parse_args()
    files = export_population(
        work_dir=args.work_dir,
        allow_network=not args.no_download,
        tolerance_m=args.simplify_tolerance_m,
    )
    print(json.dumps(files, indent=2))


if __name__ == "__main__":
    main()
