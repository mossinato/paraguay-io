#!/usr/bin/env python3
"""Export INE indicators for the 1,480 census segments of Asunción.

Reads four public layers of the INE geoportal through the WFS address that its
own "Descarga de geodatos" button uses:

- census segments with their socioeconomic level
- occupied private dwellings, as approximate points
- economic units, as approximate points with a free-text activity
- neighborhoods with census totals, used only as a control

INE states that the point locations are approximate and "exclusivo para fines
estadísticos". This script writes counts by segment. The points stay in the
gitignored download cache.

The segment layer has no segment code. ``segment_id`` derives one from the
polygon, so it is an id of this project and not an INE code. Economic units are
grouped with the exact spellings in ``crosswalks/asuncion_activity_groups.json``.

Writes under ``public/data/asuncion/``:

- ``census-segments.geojson`` and ``census-segments.meta.json``
- ``indicators/values/segment/<id>.json`` and ``indicators/index.json``
- ``indicators/reports/ine-asuncion-segments.json`` (every check and gap)

Dependencies (install once)::

    uv pip install shapely pyproj requests

Reproduce::

    python scripts/export_asuncion_segments.py
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from asuncion_manifest import upsert_manifest_layer
from export_asuncion_indicators import (
    CROSSWALK_PATH,
    MANIFEST_LAYER,
    MANIFEST_LAYER_ORDER,
    OUT_MANIFEST,
    Report,
    SourceTableError,
    clean,
)
from indicator_format import (
    build_indicator,
    count_breaks,
    count_labels,
    indicators_dir,
    publish_indicators,
    quantile_breaks,
    rounded,
    write_json,
)

DEFAULT_DOWNLOAD_DIR = ROOT / "data" / "interim" / "ine-segments" / "downloads"
ACTIVITY_GROUPS_PATH = SCRIPTS_DIR / "crosswalks" / "asuncion_activity_groups.json"
OUT_DIR = ROOT / "public" / "data" / "asuncion"
OUT_SEGMENTS = OUT_DIR / "census-segments.geojson"
OUT_SEGMENTS_META = OUT_DIR / "census-segments.meta.json"
REPORT_NAME = "ine-asuncion-segments.json"

REGION_ID = "asuncion"
GEOGRAPHY = "asuncion-segment"
CENSUS_YEAR = 2022
DEPARTMENT_CODE = "00"
METRIC_CRS = "EPSG:32721"
PUBLICATION_CRS = "EPSG:4326"
# Seven decimals or fewer make some of the narrowest polygons cross themselves.
COORDINATE_DECIMALS = 8

PORTAL_URL = "https://portalgeoestad.ine.gov.py/"
GEONODE_URL = "https://geonode.ine.gov.py"
WFS_URL = f"{GEONODE_URL}/geoserver/wfs"
SOURCE_NAME = "INE, Portal Geoestadístico"
METHOD_URL = "https://www.ine.gov.py/publication-single.php?codec=297"
HOUSING_WORKBOOK_URL = (
    "https://www.ine.gov.py/censo2022/documentos/Resultados%20finales_"
    "Caracterizacion%20de%20viviendas%20y%20hogar_2022.xlsx"
)

# Published by INE elsewhere; used only as controls.
CITY_OCCUPIED_DWELLINGS = 129_806  # Housing workbook, Cuadro 2.1
CITY_SEGMENTS_BY_LEVEL = {41: 103, 42: 209, 43: 431, 44: 737}  # Methodology, Cuadro 1

# INE code: (value, English label, INE label).
LEVELS: dict[int, tuple[int, str, str]] = {
    41: (1, "Low", "Bajo"),
    42: (2, "Lower middle", "Medio bajo"),
    43: (3, "Upper middle", "Medio alto"),
    44: (4, "High", "Alto"),
}
SECTORS = {
    "COMERCIO": ("commerce", "Commerce", "Comercio"),
    "SERVICIO": ("services", "Services", "Servicio"),
    "INDUSTRIA": ("industry", "Industry", "Industria"),
}

SEGMENTS_MANIFEST_LAYER = {
    "id": "census-segments",
    "label": "Census segments",
    "path": OUT_SEGMENTS.name,
    "kind": "fill",
    "meta_path": OUT_SEGMENTS_META.name,
}


@dataclass(frozen=True)
class Layer:
    dataset: int
    type_name: str
    fields: tuple[str, ...]
    geometry: bool = True
    cql_filter: str | None = None

    @property
    def catalogue_url(self) -> str:
        return f"{GEONODE_URL}/catalogue/#/dataset/{self.dataset}"

    def request(self) -> dict[str, str]:
        parameters = {
            "service": "WFS",
            "version": "2.0.0",
            "request": "GetFeature",
            "typeNames": f"geonode:{self.type_name}",
            "outputFormat": "application/json",
            "srsName": METRIC_CRS,
        }
        if not self.geometry:
            parameters["propertyName"] = ",".join(self.fields)
        if self.cql_filter:
            parameters["cql_filter"] = self.cql_filter
        return parameters


LAYERS: dict[str, Layer] = {
    "segments": Layer(
        828,
        "_asuncion___urbano",
        ("dpto", "bar_loc", "barlo_desc", "dominio", "nivsocecon", "nivsoecdes"),
    ),
    "dwellings": Layer(887, "viviendas_asuncion", ("ogc_fid", "dpto", "bar_loc")),
    # The box covers the city with a margin. It brings in units coded to other
    # departments, to check that none of them falls inside a segment.
    "businesses": Layer(
        865,
        "unidades_economicas_py_2022_40053f49c67dcde596eda4cd59b19430",
        ("ogc_fid", "dpto", "barloc", "desccodref", "descref"),
        cql_filter=(
            f"dpto='{DEPARTMENT_CODE}' OR BBOX(geometry,432175,7192719,447147,7210055)"
        ),
    ),
    "neighborhoods": Layer(
        825,
        "barloc_absoluto_16_12_25",
        ("ogc_fid", "cod_dep", "cod_bar_lo", "viv2"),
        geometry=False,
        cql_filter=f"cod_dep='{DEPARTMENT_CODE}'",
    ),
}

Feature = Mapping[str, Any]
Ring = tuple[tuple[int, int], ...]


# Segment id


def _canonical_ring(coordinates: Sequence[Sequence[float]]) -> Ring:
    """Ring in decimeters, independent of its start vertex and direction."""
    points: list[tuple[int, int]] = []
    for x, y, *_ in coordinates:
        point = (round(x * 10), round(y * 10))
        if not points or points[-1] != point:
            points.append(point)
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    lowest = min(points)
    options = [
        tuple(ring[start:] + ring[:start])
        for ring in (points, points[::-1])
        for start, point in enumerate(ring)
        if point == lowest
    ]
    return min(options)


def segment_id(neighborhood: str, geometry: Mapping[str, Any]) -> str:
    """Build our own id: ``pyio-<neighborhood>-<8 hex digits of the shape>``.

    The digits hash the EPSG:32721 polygon rounded to 0.1 m. The id does not
    depend on feature order, ring direction, or start vertex. A segment that INE
    redraws gets a new id.
    """
    parts = sorted(
        (
            _canonical_ring(polygon[0]),
            sorted(_canonical_ring(hole) for hole in polygon[1:]),
        )
        for polygon in geometry["coordinates"]
    )
    digest = hashlib.sha256(
        json.dumps(parts, separators=(",", ":")).encode()
    ).hexdigest()
    return f"pyio-{neighborhood}-{digest[:8]}"


# Points to segments


def choose_segment(
    candidates: Iterable[str], neighborhood: str, neighborhoods: Mapping[str, str]
) -> str | None:
    """Pick one segment for a point that touches ``candidates``.

    A point on a shared border goes to the segment in the neighborhood INE
    recorded for the point, and then to the lowest segment id.
    """
    return min(
        candidates,
        key=lambda code: (neighborhoods[code] != neighborhood, code),
        default=None,
    )


def assign_points(
    points: Sequence[tuple[float, float]],
    point_neighborhoods: Sequence[str],
    shapes: Mapping[str, Any],
    neighborhoods: Mapping[str, str],
) -> tuple[list[str | None], dict[str, Any]]:
    """Return the segment of each point, or ``None`` outside every segment."""
    import shapely

    codes = sorted(shapes)
    tree = shapely.STRtree([shapes[code] for code in codes])
    geometries = shapely.points(points)
    candidates: list[list[str]] = [[] for _ in points]
    for point, position in tree.query(geometries, predicate="intersects").T:
        candidates[point].append(codes[position])
    assigned = [
        choose_segment(touching, neighborhood, neighborhoods)
        for touching, neighborhood in zip(candidates, point_neighborhoods, strict=True)
    ]
    outside = [index for index, code in enumerate(assigned) if code is None]
    distance = 0.0
    if outside:
        _, distances = tree.query_nearest(
            geometries[outside], return_distance=True, all_matches=False
        )
        distance = float(distances.max())
    summary = {
        "points": len(points),
        "assigned": len(points) - len(outside),
        "on_a_shared_border": sum(len(touching) > 1 for touching in candidates),
        "outside_every_segment": len(outside),
        "outside_farthest_m": round(distance, 1),
        "neighborhood_code_differs_from_segment": sum(
            code is not None and neighborhoods[code] != neighborhood
            for code, neighborhood in zip(assigned, point_neighborhoods, strict=True)
        ),
    }
    return assigned, summary


# Activities


def normalize_activity(value: Any) -> str:
    return clean(value).upper()


@dataclass(frozen=True)
class ActivityGroups:
    groups: list[dict[str, Any]]
    group_of: dict[str, str]
    too_vague: frozenset[str]


def load_activity_groups(path: Path = ACTIVITY_GROUPS_PATH) -> ActivityGroups:
    payload = json.loads(path.read_text(encoding="utf-8"))
    group_of: dict[str, str] = {}
    for group in payload["groups"]:
        for activity in group["activities"]:
            if normalize_activity(activity) != activity:
                raise SourceTableError(f"Activity {activity!r} is not normalized.")
            if activity in group_of:
                raise SourceTableError(f"Activity {activity!r} is listed twice.")
            group_of[activity] = group["id"]
    too_vague = frozenset(payload["too_vague"]["activities"])
    if too_vague & set(group_of):
        raise SourceTableError("An activity is both grouped and too vague.")
    return ActivityGroups(payload["groups"], group_of, too_vague)


def activity_coverage(
    businesses: Sequence[tuple[str, str]], activities: ActivityGroups
) -> dict[str, Any]:
    """Report how many ``(sector, activity)`` pairs the reviewed list covers."""

    def coverage(items: Sequence[tuple[str, str]]) -> dict[str, Any]:
        grouped = sum(activity in activities.group_of for _, activity in items)
        vague = sum(activity in activities.too_vague for _, activity in items)
        rest = len(items) - grouped - vague
        return {
            "businesses": len(items),
            "in_a_group": grouped,
            "too_vague": vague,
            "other_activities": rest,
            "unclassified": vague + rest,
            "unclassified_percent": rounded(100 * (vague + rest) / len(items), 1),
        }

    spellings = Counter(activity for _, activity in businesses)
    listed = set(activities.group_of) | activities.too_vague
    by_group = Counter(
        activities.group_of[activity]
        for _, activity in businesses
        if activity in activities.group_of
    )
    return {
        "mapping": ACTIVITY_GROUPS_PATH.relative_to(ROOT).as_posix(),
        "all": coverage(businesses),
        "by_sector": {
            name: coverage([item for item in businesses if item[0] == sector])
            for sector, (name, _, _) in SECTORS.items()
        },
        "by_group": {group["id"]: by_group[group["id"]] for group in activities.groups},
        "distinct_spellings": {
            "all": len(spellings),
            "in_a_group": sum(
                activity in activities.group_of for activity in spellings
            ),
            "too_vague": sum(
                activity in activities.too_vague for activity in spellings
            ),
            "other_activities": sum(activity not in listed for activity in spellings),
        },
        "listed_but_absent_from_source": sorted(listed - set(spellings)),
        "largest_unclassified": [
            {
                "activity": activity,
                "businesses": count,
                "too_vague": activity in activities.too_vague,
            }
            for activity, count in sorted(
                spellings.items(), key=lambda item: (-item[1], item[0])
            )
            if activity not in activities.group_of and count >= 20
        ],
    }


# Download


def records_sha256(features: Iterable[Feature], fields: Sequence[str]) -> str:
    """Hash the records, because each WFS response carries its own timestamp."""
    lines = sorted(
        json.dumps(
            [
                [feature["properties"].get(field) for field in fields],
                (feature["geometry"] or {}).get("coordinates"),
            ],
            ensure_ascii=False,
        )
        for feature in features
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def plain_text(value: str) -> str:
    return clean(html.unescape(re.sub(r"<[^>]+>", " ", value)))


def download_layer(layer: Layer, path: Path) -> dict[str, Any]:
    """Save one layer and return what its catalogue page says about it."""
    import requests

    response = requests.get(WFS_URL, params=layer.request(), timeout=600)
    response.raise_for_status()
    payload = response.json()
    if payload["numberMatched"] != len(payload["features"]):
        raise SourceTableError(f"{layer.type_name}: the download is incomplete.")
    details = requests.get(
        f"{GEONODE_URL}/api/v2/datasets/{layer.dataset}", timeout=120
    )
    details.raise_for_status()
    dataset = details.json()["dataset"]
    if dataset["alternate"] != f"geonode:{layer.type_name}":
        raise SourceTableError(f"Dataset {layer.dataset} is not {layer.type_name}.")
    path.write_bytes(response.content)
    return {
        "title": dataset["title"],
        "published": dataset["date"][:10],
        "last_updated": dataset["last_updated"][:10],
        "license_mark": (dataset["license"] or {}).get("identifier"),
        "attribution": dataset["attribution"],
        "description": plain_text(dataset["abstract"] or ""),
        "retrieved": date.today().isoformat(),
    }


def fetch_layers(
    download_dir: Path, *, allow_network: bool
) -> tuple[dict[str, list[Feature]], dict[str, dict[str, Any]]]:
    download_dir.mkdir(parents=True, exist_ok=True)
    log_path = download_dir / "sources.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else {}
    features: dict[str, list[Feature]] = {}
    sources: dict[str, dict[str, Any]] = {}
    for key, layer in LAYERS.items():
        path = download_dir / f"{key}.json"
        if not path.is_file() or key not in log:
            if not allow_network:
                msg = (
                    f"{path} is not cached and --offline is set. "
                    f"Source: {layer.catalogue_url}"
                )
                raise FileNotFoundError(msg)
            log[key] = download_layer(layer, path)
            log_path.write_text(
                json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        features[key] = json.loads(path.read_text(encoding="utf-8"))["features"]
        if log[key]["license_mark"] != "public_domain":
            msg = (
                f"{key}: license mark is {log[key]['license_mark']!r}. Review it first."
            )
            raise SourceTableError(msg)
        sources[key] = {
            "layer": layer.type_name,
            **log[key],
            "catalogue_url": layer.catalogue_url,
            "wfs_url": WFS_URL,
            "wfs_parameters": layer.request(),
            "features": len(features[key]),
            "records_sha256": records_sha256(features[key], layer.fields),
        }
    return features, sources


# Segments


@dataclass
class Segments:
    """Segments keyed by our id."""

    shapes: dict[str, Any]
    neighborhoods: dict[str, str]
    levels: dict[str, int]

    def hectares(self, code: str) -> float:
        return self.shapes[code].area / 10_000


def read_segments(features: Sequence[Feature], report: Report) -> Segments:
    import shapely
    from shapely.geometry import shape

    shapes: dict[str, Any] = {}
    neighborhoods: dict[str, str] = {}
    levels: dict[str, int] = {}
    for feature in features:
        properties = feature["properties"]
        code = segment_id(properties["bar_loc"], feature["geometry"])
        if code in shapes:
            raise SourceTableError(f"Two segments share the id {code}.")
        source_level = int(properties["nivsocecon"])
        if clean(properties["nivsoecdes"]).lower() != LEVELS[source_level][2].lower():
            raise SourceTableError(f"{code}: level code and name disagree.")
        shapes[code] = shape(feature["geometry"])
        neighborhoods[code] = properties["bar_loc"]
        levels[code] = source_level
    invalid = [code for code, item in shapes.items() if not shapely.is_valid(item)]
    report.equal("Segments with an invalid polygon", len(invalid), 0)
    report.equal(
        "Segments by socioeconomic level and INE methodology, Cuadro 1",
        dict(sorted(Counter(levels.values()).items())),
        CITY_SEGMENTS_BY_LEVEL,
    )
    return Segments(shapes, neighborhoods, levels)


def segment_features(
    segments: Segments, names: Mapping[str, str]
) -> list[dict[str, Any]]:
    """Publication polygons in EPSG:4326, sorted by id."""
    import numpy as np
    import shapely
    from pyproj import Transformer

    transformer = Transformer.from_crs(METRIC_CRS, PUBLICATION_CRS, always_xy=True)
    features = []
    for code in sorted(segments.shapes):
        geometry = shapely.transform(
            segments.shapes[code],
            lambda points: np.column_stack(transformer.transform(*points.T)).round(
                COORDINATE_DECIMALS
            ),
        )
        if not geometry.is_valid:
            raise SourceTableError(f"{code}: rounding makes the polygon invalid.")
        neighborhood = segments.neighborhoods[code]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "segment_id": code,
                    "name": "Census segment",
                    "neighborhood": names[neighborhood],
                    "neighborhood_code": neighborhood,
                    "area_ha": round(segments.hectares(code), 2),
                },
                "geometry": json.loads(shapely.to_geojson(geometry)),
            }
        )
    return features


def write_segments(
    features: Sequence[Feature], source: Mapping[str, Any]
) -> dict[str, Any]:
    collection = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": PUBLICATION_CRS}},
        "features": features,
    }
    text = json.dumps(
        collection, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    OUT_SEGMENTS.write_text(text + "\n", encoding="utf-8")
    longitudes, latitudes = zip(
        *(
            point
            for feature in features
            for polygon in feature["geometry"]["coordinates"]
            for ring in polygon
            for point in ring
        ),
        strict=True,
    )
    meta = {
        "source": dict(source),
        "publication_url": PORTAL_URL,
        "source_crs": METRIC_CRS,
        "metric_crs": METRIC_CRS,
        "publication_crs": PUBLICATION_CRS,
        "coordinate_decimal_places": COORDINATE_DECIMALS,
        "simplification": None,
        "feature_count": len(features),
        "geometry_type": "MultiPolygon",
        "bbox": [min(longitudes), min(latitudes), max(longitudes), max(latitudes)],
        "id": {
            "property": "segment_id",
            "note": (
                "Created by Paraguay-io. The INE layer has no segment code, so this is "
                "not an INE id and cannot be looked up in INE tables."
            ),
            "format": "pyio-<INE neighborhood code>-<first 8 hex digits of a SHA-256>",
            "method": (
                "The hash covers the EPSG:32721 polygon rounded to 0.1 m. Each ring "
                "starts at its lowest vertex and runs in the direction that sorts first; "
                "holes and parts are sorted. A segment that INE redraws gets a new id."
            ),
        },
        "files": {
            OUT_SEGMENTS.name: {
                "bytes": OUT_SEGMENTS.stat().st_size,
                "feature_count": len(features),
            }
        },
    }
    write_json(OUT_SEGMENTS_META, meta)
    return meta


# Indicators


def gap_percent(points: int, census: int) -> float | int | None:
    return rounded(100 * (points - census) / census, 1) if census else None


def missing_total_notes(
    segments: Segments,
    dwellings: Mapping[str, int],
    recorded: Mapping[str, Counter[str]],
    on_map: Mapping[str, int],
    in_census: Mapping[str, int],
) -> dict[str, str]:
    """Say why a popup has no neighborhood totals, for each segment without them.

    ``recorded`` counts the dwellings of each segment by the neighborhood INE wrote
    down for them, which can differ from the neighborhood of the segment.
    """
    labels = neighborhood_labels()
    notes: dict[str, str] = {}
    for code, neighborhood in segments.neighborhoods.items():
        if on_map[neighborhood] or in_census[neighborhood]:
            continue
        name = labels[neighborhood]
        note = (
            f"There are no totals for {name}, because INE records no occupied dwelling "
            "under that neighborhood, on its map or in the census."
        )
        others = [labels[other] for other, _ in recorded[code].most_common()]
        if others:
            note += (
                f" The {dwellings[code]:,} dwellings in this segment are recorded under "
                f"{' and '.join(others)}."
            )
        notes[code] = note
    return notes


def build_indicators(
    *,
    segments: Segments,
    dwellings: Mapping[str, int],
    dwelling_points: int,
    dwelling_neighborhoods: Mapping[str, Counter[str]],
    neighborhood_dwellings: Mapping[str, int],
    neighborhood_census: Mapping[str, int],
    businesses: Mapping[str, Mapping[str, int]],
    business_totals: Mapping[str, int],
    outside: Mapping[str, int],
    activities: ActivityGroups,
    sources: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    codes = sorted(segments.shapes)

    def series(
        pick: Callable[[str], float | int | None],
    ) -> dict[str, float | int | None]:
        return {code: pick(code) for code in codes}

    def detail(
        detail_id: str,
        label: str,
        unit: str,
        pick: Callable[[str], float | int | None],
        decimals: int = 0,
    ) -> dict[str, Any]:
        return {
            "id": detail_id,
            "label": label,
            "unit": unit,
            "decimals": decimals,
            "values": series(pick),
        }

    def add(layer: str, **arguments: Any) -> None:
        source = sources[layer]
        indicators.append(
            build_indicator(
                geography=GEOGRAPHY,
                year=CENSUS_YEAR,
                missing={},
                source={
                    "name": SOURCE_NAME,
                    "table": f"layer “{source['title']}”",
                    "url": source["catalogue_url"],
                    "publication_url": PORTAL_URL,
                    "last_modified": source["last_updated"],
                    "sha256": source["records_sha256"],
                },
                license_info={
                    "name": "Marked “public domain” in the INE catalogue",
                    "url": source["catalogue_url"],
                },
                **arguments,
            )
        )

    indicators: list[dict[str, Any]] = []
    id_note = (
        "Segments are INE census divisions of about 100 dwellings. INE publishes no "
        "segment code, so the id shown is ours."
    )
    location_note = (
        "Counted from approximate locations. INE allows only statistical use of them."
    )

    add(
        "segments",
        indicator_id="socioeconomic-level",
        label="Socioeconomic level",
        description=(
            "INE sorts the census segments of Asunción into four ordered groups by housing "
            "quality, services, durable goods, schooling, and economic dependency in the "
            "2022 census. INE names them Bajo, Medio bajo, Medio alto, and Alto."
        ),
        theme="socioeconomic-level",
        unit="level",
        decimals=0,
        basis="classification",
        values=series(lambda code: LEVELS[segments.levels[code]][0]),
        breaks=[2, 3, 4],
        class_labels=[label for _, label, _ in LEVELS.values()],
        warning=(
            "Levels are relative to Asunción. They are not income and cannot be compared "
            "with other departments."
        ),
        notes=[
            (
                "INE made the groups to design survey samples. Each department was grouped "
                f"on its own. Method: {METHOD_URL}"
            ),
            "The level describes the segment as a whole. Households inside it can differ.",
            id_note,
        ],
        key_notes=[
            (
                "The number of dwellings in the popup is counted from approximate "
                "locations. INE allows only statistical use of them."
            )
        ],
        details=[
            detail(
                "dwellings",
                "Occupied dwellings on the INE map",
                "dwellings",
                dwellings.__getitem__,
            )
        ],
    )

    gap = gap_percent(dwelling_points, CITY_OCCUPIED_DWELLINGS)
    dwelling_warning = (
        f"The INE map has {dwelling_points:,} occupied dwellings in Asunción. The 2022 "
        f"census counted {CITY_OCCUPIED_DWELLINGS:,}, so the map shows {gap}% more."
    )
    dwelling_notes = [
        (
            "INE does not explain the gap. It differs by neighborhood, so the popup shows "
            "both totals for the neighborhood. They use the neighborhood INE recorded for "
            "each dwelling, which near a border can differ from the one of the segment."
        ),
        "Counts dwellings, not people. It leaves out dwellings of indigenous communities.",
        id_note,
    ]
    comparison = [
        detail(
            "neighborhood-map",
            "Whole neighborhood, on the map",
            "dwellings",
            lambda code: neighborhood_dwellings[segments.neighborhoods[code]] or None,
        ),
        detail(
            "neighborhood-census",
            "Whole neighborhood, in the census",
            "dwellings",
            lambda code: neighborhood_census[segments.neighborhoods[code]] or None,
        ),
    ]
    area = detail(
        "area",
        "Segment area",
        "hectares",
        lambda code: rounded(segments.hectares(code), 2),
        2,
    )
    area_notes = missing_total_notes(
        segments,
        dwellings,
        dwelling_neighborhoods,
        neighborhood_dwellings,
        neighborhood_census,
    )
    dwelling_breaks = count_breaks(dwellings.values())
    dwelling_outside = outside["dwellings"]
    add(
        "dwellings",
        indicator_id="occupied-dwellings",
        label="Occupied dwellings",
        description="Occupied private dwellings on the INE map, counted in each segment.",
        theme="housing",
        group="Occupied dwellings",
        unit="dwellings",
        decimals=0,
        basis="point_count",
        values=series(dwellings.__getitem__),
        breaks=dwelling_breaks,
        class_labels=count_labels(dwelling_breaks),
        warning=dwelling_warning,
        notes=[
            (
                "INE drew segments to hold a similar number of dwellings. Use the density "
                "to compare how built-up they are."
            ),
            *dwelling_notes,
        ],
        reference={
            "label": "Asunción",
            "value": dwelling_points,
            "note": f"The city total includes {dwelling_outside} outside every segment.",
        },
        details=[area, *comparison],
        area_notes=area_notes,
        key_notes=[location_note],
    )
    density = series(lambda code: rounded(dwellings[code] / segments.hectares(code), 2))
    add(
        "dwellings",
        indicator_id="occupied-dwelling-density",
        label="Occupied dwellings per hectare",
        description=(
            "Density of occupied private dwellings on the INE map: their number divided by "
            "the whole area of the segment, with its streets, parks, and water."
        ),
        theme="housing",
        group="Occupied dwellings",
        unit="dwellings_per_hectare",
        decimals=1,
        basis="point_count",
        values=density,
        breaks=quantile_breaks(density.values(), decimals=0),
        warning=dwelling_warning,
        notes=[
            "Some segments are a single building, so their density is very high.",
            *dwelling_notes,
        ],
        details=[
            detail(
                "dwellings", "Occupied dwellings", "dwellings", dwellings.__getitem__
            ),
            area,
            *comparison,
        ],
        area_notes=area_notes,
        key_notes=[location_note],
    )

    def add_businesses(
        key: str, *, key_notes: Sequence[str] = (), **arguments: Any
    ) -> None:
        counts = {code: businesses[key].get(code, 0) for code in codes}
        breaks = count_breaks(counts.values())
        missed = outside.get(key, 0)
        note = f"The city total includes {missed} outside every segment."
        add(
            "businesses",
            indicator_id=f"businesses-{key}",
            theme="economy",
            unit="businesses",
            decimals=0,
            basis="point_count",
            values=counts,
            breaks=breaks,
            class_labels=count_labels(breaks),
            reference={
                "label": "Asunción",
                "value": business_totals[key],
                **({"note": note} if missed else {}),
            },
            key_notes=[*key_notes, location_note],
            **arguments,
        )

    def total_detail() -> dict[str, Any]:
        return detail(
            "total",
            "All businesses in the segment",
            "businesses",
            lambda code: businesses["total"].get(code, 0),
        )

    zero_note = (
        "INE listed these places during the 2022 census. A zero means that the list has "
        "none in the segment. It does not show later openings or closures."
    )
    add_businesses(
        "total",
        label="All businesses",
        description=(
            "Economic units on the INE map, counted in each segment: commerce, services, "
            "and industry."
        ),
        notes=[zero_note, id_note],
        details=[
            detail(
                name,
                label,
                "businesses",
                lambda code, name=name: businesses[name].get(code, 0),
            )
            for name, label, _ in SECTORS.values()
        ],
    )
    for name, label, spanish in SECTORS.values():
        add_businesses(
            name,
            label=label,
            description=f"Economic units that INE files under “{spanish}”, counted in each segment.",
            group="By sector",
            notes=[zero_note, id_note],
            details=[total_detail()],
        )
    grouped = sum(business_totals[group["id"]] for group in activities.groups)
    left = business_totals["total"] - grouped
    mapping_note = (
        "INE records the activity as free text. We grouped the spellings by hand. "
        "Businesses in no group do something else, or the text is too vague."
    )
    unclassified_note = (
        f"{100 * left / business_totals['total']:.1f}% of all businesses in Asunción "
        f"({left:,}) are in none of our {len(activities.groups)} activity groups."
    )
    for group in activities.groups:
        add_businesses(
            group["id"],
            label=group["label"],
            description=group["description"],
            group="Selected activities",
            warning=group["note"],
            key_notes=[unclassified_note],
            notes=[mapping_note, zero_note, id_note],
            details=[total_detail()],
        )
    return indicators


# Export


def point_of(feature: Feature) -> tuple[float, float]:
    geometry = feature["geometry"]
    coordinates = geometry["coordinates"]
    if geometry["type"] == "MultiPoint":
        if len(coordinates) != 1:
            raise SourceTableError("A record has more than one location.")
        coordinates = coordinates[0]
    return coordinates[0], coordinates[1]


def require_unique_records(
    name: str, features: Sequence[Feature], report: Report
) -> None:
    ids = {feature["properties"]["ogc_fid"] for feature in features}
    report.equal(f"{name}: distinct record ids and records", len(ids), len(features))


def neighborhood_labels() -> dict[str, str]:
    payload = json.loads(CROSSWALK_PATH.read_text(encoding="utf-8"))
    return {item["code"][-3:]: item["label"] for item in payload["neighborhoods"]}


def export_segments(*, download_dir: Path, allow_network: bool) -> dict[str, Any]:
    layers, sources = fetch_layers(download_dir, allow_network=allow_network)
    report = Report()
    names = neighborhood_labels()
    activities = load_activity_groups()
    segments = read_segments(layers["segments"], report)
    report.equal(
        "Neighborhood codes in the segment layer and in INE Cartografía 2022",
        sorted(set(segments.neighborhoods.values())) == sorted(names),
        True,
    )

    dwelling_rows = layers["dwellings"]
    require_unique_records("Occupied dwellings", dwelling_rows, report)
    dwelling_codes = [row["properties"]["bar_loc"] for row in dwelling_rows]
    dwelling_segments, dwelling_summary = assign_points(
        [point_of(row) for row in dwelling_rows],
        dwelling_codes,
        segments.shapes,
        segments.neighborhoods,
    )
    dwellings = Counter(code for code in dwelling_segments if code is not None)
    dwellings_by_segment = {code: dwellings[code] for code in segments.shapes}

    census = {
        row["properties"]["cod_bar_lo"]: int(row["properties"]["viv2"] or 0)
        for row in layers["neighborhoods"]
    }
    report.equal(
        "Neighborhoods with a census total", sorted(census) == sorted(names), True
    )
    report.equal(
        "Occupied private dwellings in the census, sum of neighborhoods and Cuadro 2.1",
        sum(census.values()),
        CITY_OCCUPIED_DWELLINGS,
    )
    # Compare like with like: both totals use the neighborhood INE recorded.
    recorded = Counter(dwelling_codes)
    neighborhood_dwellings = {code: recorded[code] for code in names}
    dwelling_neighborhoods: dict[str, Counter[str]] = {
        code: Counter() for code in segments.shapes
    }
    for segment, neighborhood in zip(dwelling_segments, dwelling_codes, strict=True):
        if segment is not None:
            dwelling_neighborhoods[segment][neighborhood] += 1
    in_segments = Counter(
        segments.neighborhoods[code] for code in dwelling_segments if code is not None
    )

    business_rows = [
        row
        for row in layers["businesses"]
        if row["properties"]["dpto"] == DEPARTMENT_CODE
    ]
    other_rows = [
        row
        for row in layers["businesses"]
        if row["properties"]["dpto"] != DEPARTMENT_CODE
    ]
    require_unique_records("Economic units", layers["businesses"], report)
    unknown = {row["properties"]["desccodref"] for row in business_rows} - set(SECTORS)
    report.equal("Economic units with an unknown sector", len(unknown), 0)
    business_segments, business_summary = assign_points(
        [point_of(row) for row in business_rows],
        [row["properties"]["barloc"] for row in business_rows],
        segments.shapes,
        segments.neighborhoods,
    )
    _, other_summary = assign_points(
        [point_of(row) for row in other_rows],
        [row["properties"]["barloc"] for row in other_rows],
        segments.shapes,
        segments.neighborhoods,
    )
    report.equal(
        "Economic units of other departments inside a segment",
        other_summary["assigned"],
        0,
    )
    pairs = [
        (
            row["properties"]["desccodref"],
            normalize_activity(row["properties"]["descref"]),
        )
        for row in business_rows
    ]
    keys = ["total", *(name for name, _, _ in SECTORS.values())]
    keys += [group["id"] for group in activities.groups]
    businesses: dict[str, Counter[str]] = {key: Counter() for key in keys}
    business_totals: Counter[str] = Counter()
    outside: Counter[str] = Counter(
        {"dwellings": dwelling_summary["outside_every_segment"]}
    )
    for (sector, activity), code in zip(pairs, business_segments, strict=True):
        member_of = ["total", SECTORS[sector][0]]
        if activity in activities.group_of:
            member_of.append(activities.group_of[activity])
        for key in member_of:
            business_totals[key] += 1
            if code is None:
                outside[key] += 1
            else:
                businesses[key][code] += 1

    # Validation reads the segment codes from the published boundary file.
    write_segments(segment_features(segments, names), sources["segments"])
    indicators = build_indicators(
        segments=segments,
        dwellings=dwellings_by_segment,
        dwelling_points=len(dwelling_rows),
        dwelling_neighborhoods=dwelling_neighborhoods,
        neighborhood_dwellings=neighborhood_dwellings,
        neighborhood_census=census,
        businesses=businesses,
        business_totals=business_totals,
        outside=outside,
        activities=activities,
        sources=sources,
    )
    for indicator in indicators:
        if indicator["unit"] in {"dwellings", "businesses"}:
            key = indicator["id"].removeprefix("businesses-")
            missed = outside["dwellings" if key == "occupied-dwellings" else key]
            report.equal(
                f"{indicator['id']}: sum of segments plus points outside, and layer total",
                sum(indicator["values"].values()) + missed,
                indicator["reference"]["value"],
            )

    publish_indicators(REGION_ID, indicators)

    hectares = [segments.hectares(code) for code in segments.shapes]
    summary = {
        "geography": GEOGRAPHY,
        "areas": len(segments.shapes),
        "indicators": [indicator["id"] for indicator in indicators],
        "sources": sources,
        "segments": {
            "area_ha": {
                "smallest": round(min(hectares), 4),
                "largest": round(max(hectares), 1),
                "total": round(sum(hectares), 1),
            },
            "without_dwellings": sum(
                count == 0 for count in dwellings_by_segment.values()
            ),
            "without_businesses": sum(
                businesses["total"][code] == 0 for code in segments.shapes
            ),
        },
        "border_rule": (
            "A point that touches several segments goes to the one in the neighborhood INE "
            "recorded for the point, then to the lowest segment_id. A point outside every "
            "segment is counted in none and is not moved."
        ),
        "dwelling_points": dwelling_summary,
        "business_points": {
            **business_summary,
            "outside_by_indicator": {key: outside[key] for key in keys if outside[key]},
            "other_departments_checked": len(other_rows),
        },
        "dwelling_gap": {
            "census_source": HOUSING_WORKBOOK_URL,
            "census_table": "Cuadro 2.1, viviendas particulares ocupadas",
            "map_points": len(dwelling_rows),
            "census": CITY_OCCUPIED_DWELLINGS,
            "difference": len(dwelling_rows) - CITY_OCCUPIED_DWELLINGS,
            "percent": gap_percent(len(dwelling_rows), CITY_OCCUPIED_DWELLINGS),
            "by_neighborhood_note": (
                "map_points and census use the neighborhood INE recorded for each dwelling. "
                "map_points_in_its_segments counts by polygon instead, and differs near "
                "neighborhood borders."
            ),
            "by_neighborhood": [
                {
                    "code": code,
                    "name": names[code],
                    "map_points": neighborhood_dwellings[code],
                    "census": census[code],
                    "percent": gap_percent(neighborhood_dwellings[code], census[code]),
                    "map_points_in_its_segments": in_segments[code],
                }
                for code in sorted(names)
            ],
        },
        "activity_groups": activity_coverage(pairs, activities),
        "checks": report.checks,
    }
    write_json(indicators_dir(REGION_ID) / "reports" / REPORT_NAME, summary)

    updated_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for layer in (SEGMENTS_MANIFEST_LAYER, MANIFEST_LAYER):
        manifest = upsert_manifest_layer(
            manifest_path=OUT_MANIFEST,
            layer=layer,
            updated_at=updated_at,
            preferred_order=MANIFEST_LAYER_ORDER,
        )
        OUT_MANIFEST.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path(
            os.environ.get("PARAGUAY_INE_SEGMENTS_DOWNLOAD_DIR", DEFAULT_DOWNLOAD_DIR)
        ),
        help="Cache for the INE layers. Keep it out of git: it holds the raw layers.",
    )
    parser.add_argument("--offline", action="store_true", help="Use cached layers only")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = export_segments(
        download_dir=args.download_dir.expanduser().resolve(),
        allow_network=not args.offline,
    )
    print(
        f"Published {len(summary['indicators'])} indicators for {summary['areas']} segments"
    )
    for name in ("dwelling_points", "business_points"):
        print(f"  {name}: {summary[name]}")
    gap = summary["dwelling_gap"]
    print(
        f"  dwellings: map {gap['map_points']}, census {gap['census']}, {gap['percent']}%"
    )
    print(f"  activities: {summary['activity_groups']['all']}")
    for check in summary["checks"]:
        print(f"  {check['check']}: {check['computed']} / {check['published']}")


if __name__ == "__main__":
    main()
