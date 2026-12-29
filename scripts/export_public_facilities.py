#!/usr/bin/env python3
"""Export INE's 2012 health, education, and police locations as vector tiles.

INE mapped these places for its 2012 cartography and has them on its site as
three GeoJSON files. The export checks every point against the stated district,
the coordinate fields, and the 2012 and 2022 district polygons, then writes
under ``public/data/paraguay/cartography/``:

- ``health-facilities-2012.pmtiles``, ``schools-2012.pmtiles``, and
  ``police-stations-2012.pmtiles``: one point each, with its name and district
- ``public-facilities-2012.meta.json``: source, checks, and everything left out

It also adds the layers to ``public/data/paraguay/manifest.json``.

Left out: exact copies, and places INE itself calls planned, closed, abandoned,
or under construction. A private clinic named after what may be a living person
stays on the map without its name. Those names are listed below as hashes, so
this file does not repeat them. All names were reviewed for the pinned files;
a changed file stops the export.

INE's files lost some letters (``NI\\ufffdO``). ``repair_name`` restores the ones
that are certain and drops the character where it is not.

Dependencies and tools are those of ``export_paraguay_cartography.py``.

Reproduce::

    python scripts/export_public_facilities.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from asuncion_manifest import upsert_manifest_layer  # noqa: E402
from district_codes import DistrictCodes  # noqa: E402
from export_paraguay_cartography import (  # noqa: E402
    METRIC_CRS,
    OUT_DIR,
    OUT_MANIFEST,
    PUBLICATION_CRS,
    ROOT,
    TileLayer,
    build_tiles,
    tile_metadata,
    write_features,
)
from indicator_format import INE_LICENSE  # noqa: E402
from ine_downloads import CachedFile, fetch, ine_url  # noqa: E402
from later_districts import DEFAULT_FOLDER, LaterDistricts, load_polygons  # noqa: E402
from vector_tiles import features_by_id  # noqa: E402

DEFAULT_WORK_DIR = ROOT / "data" / "interim" / "public-facilities-2012"
OUT_META = OUT_DIR / "public-facilities-2012.meta.json"
YEAR = 2012
SOURCE_NAME = "INE Cartografía Digital 2012"
SOURCE_FOLDER = "microdatos/register/CARTOGRAFIA LOCALES 2012/GEOJSON/"
PUBLICATION_URL = ine_url(
    "microdato/cartografia-digital-2012-locales-de-salud-policiales-y-educacion"
)
USE_NOTE = "Locations of 2012. A place may have moved, closed, or changed its name since."
SOURCE_COLUMNS = {
    "DPTO",
    "DPTO_DESC",
    "DISTRITO",
    "DIST_DESC",
    "NOMBRE",
    "LONGITUD",
    "LATITUD",
    "geometry",
}
SOURCE_EPSG = 4674
COORDINATE_TOLERANCE = 1e-5
# Farther than this from its stated district, a point needs an explanation.
BORDER_TOLERANCE_M = 1000


@dataclass(frozen=True)
class Facilities:
    tiles: TileLayer
    source_file: str
    source_sha256: str

    @property
    def key(self) -> str:
        return self.tiles.tile_layer


def facilities(
    layer_id: str, label: str, name: str, source: str, count: int, sha256: str
) -> Facilities:
    tiles = TileLayer(
        id=layer_id,
        label=label,
        kind="vector",
        source_layer=Path(source).stem,
        file_name=f"{name}-{YEAR}.pmtiles",
        tile_layer=name.replace("-", "_"),
        expected_count=count,
        min_zoom=5,
        max_zoom=13,
    )
    return Facilities(tiles, source, sha256)


LAYERS = (
    facilities(
        "ine-health-2012",
        "Health facilities",
        "health-facilities",
        "LOCALES_DE_SALUD_DGEEC2012.geojson",
        1_629,
        "bd2baf254a12803215d0658dab90bf0c47534a6ebf1b3135ab76bcb57c1fa6f1",
    ),
    facilities(
        "ine-schools-2012",
        "Schools",
        "schools",
        "LOCALES_EDUCATIVOS_DGEEC2012.geojson",
        9_117,
        "600021eaf925d654249e7e6a91a41f8ba280c948453246432f4f81f3b0327f1f",
    ),
    facilities(
        "ine-police-2012",
        "Police stations",
        "police-stations",
        "LOCALES_POLICIALES_DGEEC2012.geojson",
        1_082,
        "3d68e86d31cc123888689a8d6d754072a5cdec710026292fcde01352fb3e6561",
    ),
)

# First 16 hex digits of the SHA-256 of each repaired name.
WITHHELD_NAMES = frozenset(
    {
        "0707b821190e46dc",
        "12fc5ea42c92d972",
        "13a02d92da5039e4",
        "1a3e9475bcc8288d",
        "1bb71c73194e840f",
        "1ce6ee5ccbdff934",
        "22c4c1a39e1b398c",
        "485fe4b32c1475be",
        "5401d9befd25532e",
        "72b86859dfbf99d2",
        "731202560f214ed1",
        "7b27eb7aa1e87133",
        "81df6d418a0e888f",
        "8cf08533107ff938",
        "92f8795326294c71",
        "9515c19a66611358",
        "9dba3299340ba19a",
        "a104517d29b4f609",
        "a1190ad67e9dd265",
        "b01a8e43c3d7013f",
        "c2e39a0ef580365b",
        "d128d1062c81f3d5",
        "e1b0116428953444",
        "ee3418be3b1d0c83",
    }
)

# "EX COMBATIENTE" (veteran) and "ESCUELA DEL FUTURO" are ordinary school names.
NOT_WORKING = re.compile(
    r"^EX ESCUELA\b"
    r"|^FUTUR[OA] (ESCUELA|COLEGIO|PUESTO)\b"
    r"|^ESCUELA (ABANDONADA|CLAUSURADA|INACTIVA|(EN )?CONSTRUCCION)$"
    r"|^PUESTO DE SALUD ABANDONADO$"
    r"|\(CERRADO\)$"
)

LOST = "\ufffd"
# Words where the lost character is not Ñ. An empty string drops it as uncertain.
REPAIRED_WORDS = {
    f"JOS{LOST}": "JOSÉ",
    f"FORMACI{LOST}N": "FORMACIÓN",
    f"EDUCACI{LOST}NAL": "EDUCACIONAL",
    f"COMPA{LOST}{LOST}A": "COMPAÑÍA",
    f"MAURI{LOST}CIO": "MAURICIO",
    f"TIMOTHY{LOST}S": "TIMOTHY'S",
    f"KA{LOST}AGUY": "KA'AGUY",
    f"YA{LOST}": "YAÚ",
    f"POR{LOST}": "PORÃ",
    f"YPET{LOST}": "YPET",
    f"(B{LOST}": "(B°",
    f"N{LOST}SAN": "N° SAN",
    LOST: "",
}
ORDINAL = re.compile(rf"(?<=\d){LOST}|(?<=\bN){LOST}(?=$|[\s.\d])")


def repair_name(text: str) -> str:
    """Restore the letters INE's file lost, and collapse spaces."""
    words = (REPAIRED_WORDS.get(word, word) for word in ORDINAL.sub("°", text).split())
    return " ".join(word for word in words if word).replace(LOST, "Ñ")


def name_hash(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()[:16]


def district_at(points: gpd.GeoDataFrame, polygons: gpd.GeoDataFrame) -> list[str | None]:
    """District polygon that holds each point, in point order."""
    joined = gpd.sjoin(
        points[["geometry"]],
        polygons.reset_index()[["code", "geometry"]],
        how="left",
        predicate="within",
    )
    codes = joined.loc[~joined.index.duplicated(), "code"].reindex(points.index)
    return [code if isinstance(code, str) else None for code in codes]


def check_districts(
    points: gpd.GeoDataFrame, polygons: gpd.GeoDataFrame, later: LaterDistricts
) -> dict[str, int]:
    """Explain every point outside its stated district, or fail.

    INE's files still code places in some districts under the older district they
    were split from, although the point lies in the right place.
    """
    result = {"inside_stated_district": 0, "stated_under_former_district": 0, "near_border": 0}
    for stated, found, point in zip(
        points["stated"], district_at(points, polygons), points.geometry, strict=True
    ):
        if found is None or stated not in polygons.index:
            raise ValueError(f"{point} is outside Paraguay or states no known district.")
        if found == stated:
            result["inside_stated_district"] += 1
        elif stated in later.origins.get(found, ()):
            result["stated_under_former_district"] += 1
        elif point.distance(polygons.geometry[stated]) <= BORDER_TOLERANCE_M:
            result["near_border"] += 1
        else:
            raise ValueError(f"{point} is in {found}, far from its stated district {stated}.")
    return result


def prepare(
    frame: gpd.GeoDataFrame,
    item: Facilities,
    old: gpd.GeoDataFrame,
    new: gpd.GeoDataFrame,
    codes: DistrictCodes,
    departments: dict[str, str],
    later: LaterDistricts,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    name = item.source_file
    if set(frame.columns) != SOURCE_COLUMNS:
        raise ValueError(f"{name}: columns changed. Review them before publishing.")
    if len(frame) != item.tiles.expected_count:
        raise ValueError(f"{name}: {len(frame)} rows; expected {item.tiles.expected_count}.")
    if frame.crs is None or frame.crs.to_epsg() != SOURCE_EPSG:
        raise ValueError(f"{name}: unexpected CRS {frame.crs}.")
    if not bool((frame.geom_type == "Point").all()):
        raise ValueError(f"{name}: a row is not a point.")
    offset = max(
        float((frame.geometry.x - frame["LONGITUD"]).abs().max()),
        float((frame.geometry.y - frame["LATITUD"]).abs().max()),
    )
    if offset > COORDINATE_TOLERANCE:
        raise ValueError(f"{name}: coordinates and their fields differ by {offset} degrees.")

    frame = frame.set_index(frame.index + 1).to_crs(PUBLICATION_CRS)
    frame["stated"] = frame["DPTO"] + frame["DISTRITO"]
    frame["name"] = frame["NOMBRE"].map(repair_name)
    if not bool(frame["name"].str.len().gt(0).all()):
        raise ValueError(f"{name}: a place has no name.")
    metric = frame.to_crs(METRIC_CRS)
    position = check_districts(metric, old, later)
    today = district_at(metric, new)
    if None in today:
        raise ValueError(f"{name}: a point is outside today's districts.")
    frame["today"] = today

    lost = frame["NOMBRE"].str.contains(LOST, regex=False)
    copies = frame.assign(wkb=frame.geometry.to_wkb()).duplicated(["name", "stated", "wkb"])
    closed = frame["name"].map(lambda text: bool(NOT_WORKING.search(text)))
    kept = frame[~copies & ~closed]
    withheld = kept["name"].map(name_hash).isin(WITHHELD_NAMES)
    published = gpd.GeoDataFrame(
        {
            "name": kept["name"].mask(withheld),
            "district_code": kept["today"],
            "district_name": kept["today"].map(codes.labels),
            "department_name": kept["today"].str[:2].map(departments),
            # Only where INE's file names another district than today's map.
            "district_2012": kept["stated"]
            .map(codes.labels)
            .where(kept["stated"] != kept["today"]),
        },
        geometry=kept.geometry,
        crs=PUBLICATION_CRS,
    )
    return published, {
        "published_count": len(published),
        "left_out": {
            "exact_copies": int(copies.sum()),
            "not_working": sorted(frame.loc[~copies & closed, "name"]),
        },
        "names_withheld": int(withheld.sum()),
        "names_with_lost_characters": int(lost.sum()),
        "position_check": {
            **position,
            "largest_gap_to_coordinate_fields_degrees": round(offset, 7),
        },
        "todays_districts_without_a_point": sorted(set(new.index) - set(published["district_code"])),
    }


def export_facilities(
    work_dir: Path, polygons_dir: Path, *, allow_network: bool
) -> dict[str, Any]:
    if shutil.which("tippecanoe") is None:
        raise RuntimeError("tippecanoe is not on PATH. On Ubuntu 24.04: apt install tippecanoe")
    codes = DistrictCodes.load()
    crosswalk = json.loads(
        (SCRIPTS_DIR / "crosswalks" / "paraguay_districts.json").read_text(encoding="utf-8")
    )
    departments = {item["code"][:2]: item["department"] for item in crosswalk["districts"]}
    later = LaterDistricts.load()
    old, new = (
        load_polygons(year, folder=polygons_dir, allow_network=allow_network)
        for year in (2012, 2022)
    )
    summaries: dict[str, Any] = {}
    for item in LAYERS:
        source: CachedFile = fetch(
            SOURCE_FOLDER + item.source_file,
            folder=work_dir / "downloads",
            signature=b"{",
            allow_network=allow_network,
        )
        if source.sha256 != item.source_sha256:
            raise ValueError(
                f"{item.source_file} changed. Review its names for people and closed places, "
                f"then update its SHA-256 ({source.sha256})."
            )
        points, checks = prepare(
            gpd.read_file(source.path), item, old, new, codes, departments, later
        )
        features = work_dir / "features" / f"{item.key}.geojsonl"
        features.parent.mkdir(parents=True, exist_ok=True)
        write_features(points, features)
        tiles = build_tiles(item.tiles, work_dir, {item.key: features}, attribution=SOURCE_NAME)
        for zoom in (item.tiles.min_zoom, item.tiles.max_zoom):
            drawn = features_by_id(tiles, zoom, item.key)
            if set(drawn) != set(points.index):
                raise ValueError(f"{item.tiles.file_name}: points are missing at zoom {zoom}.")
        shutil.copyfile(tiles, OUT_DIR / item.tiles.file_name)
        summary = tile_metadata(item.tiles, checks, [])
        del summary["drawn_feature_count"], summary["undrawn_features"]
        summaries[item.tiles.id] = {"label": item.tiles.label, "file": source.as_report(), **summary}

    metadata = {
        "source": SOURCE_NAME,
        "source_url": PUBLICATION_URL,
        "license": INE_LICENSE,
        "year": YEAR,
        "use_note": USE_NOTE,
        "publication_crs": PUBLICATION_CRS,
        "district_note": "district_code is today's district (2022) at the point. "
        "district_2012 is the district INE's file states, where it differs.",
        "layers": summaries,
    }
    OUT_META.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for item in LAYERS:
        manifest = upsert_manifest_layer(
            manifest_path=OUT_MANIFEST,
            layer={
                "id": item.tiles.id,
                "label": f"{item.tiles.label} ({YEAR})",
                "path": f"{OUT_DIR.name}/{item.tiles.file_name}",
                "kind": item.tiles.kind,
                "meta_path": f"{OUT_DIR.name}/{OUT_META.name}",
            },
            updated_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        OUT_MANIFEST.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return summaries


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument(
        "--polygons-dir",
        type=Path,
        default=DEFAULT_FOLDER,
        help="District polygons, shared with later_districts.py",
    )
    parser.add_argument("--offline", action="store_true", help="Use cached files only")
    args = parser.parse_args(argv)
    summary = export_facilities(
        args.work_dir.expanduser().resolve(),
        args.polygons_dir.expanduser().resolve(),
        allow_network=not args.offline,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
