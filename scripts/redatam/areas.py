"""Reconcile REDATAM barrio codes with INE's 2022 cartography codes.

REDATAM identifies a barrio or localidad by department, district, and barrio
(DDSSBBB). The cartography's ``CLAVE_BAR`` also carries the area type digit
(DDSSABBB). Barrio numbers are unique inside a district, so one code maps to the
other without using names. Names are only compared as an independent check,
because the value labels that REDATAM attaches to the numeric code are shifted
from San Pedro department onward. The geoportal barrio layer says whether the
places that REDATAM lacks have residents.

Input: ``Barrios Localidades Paraguay_2022.geojson`` and ``Manzanas
Paraguay_2022.geojson`` from INE's "Cartografía Censal 2022" (GeoJSON archive).
Writes ``crosswalk/areas.csv``, ``crosswalk/redatam_only.csv``, and
``crosswalk/reconciliation.json``. Standard library only::

    python -m scripts.redatam.areas --output data/raw/redatam --cartography data/raw/cartography \\
        --layer data/raw/barloc_absoluto_16_12_25.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from scripts.redatam.extract import DEFAULT_OUTPUT, read_gzip_json
from scripts.redatam.geoportal import LAYER_URL, number, read_layer
from scripts.redatam.tables import counts_by_area

CARTOGRAPHY_URL = (
    "https://www.ine.gov.py/microdatos/register/CARTOGRAFIA%20CENSAL%202022/"
    "CARTOGRAFIA%20CENSAL_GeoJSON/territorio.rar"
)
BARRIO_FILE = "Barrios Localidades Paraguay_2022.geojson"
BLOCK_FILE = "Manzanas Paraguay_2022.geojson"
AREA_TYPES = {"1": "urban", "3": "suburban", "6": "rural"}

AREA_FIELDS = (
    "area_code", "redatam_code", "district_code", "department_code", "area_type", "name",
    "district_name", "department_name", "in_redatam", "status", "persons", "persons_indigenous_census",
    "households", "dwellings",
)


class CrosswalkError(ValueError):
    """The two code lists cannot be joined one to one."""


def redatam_code(value: int | str) -> str:
    """REDCODEN is numeric, so leading zeros have to be restored."""
    return f"{int(value):07d}"


def short_code(clave_bar: str) -> str:
    if not re.fullmatch(r"\d{8}", clave_bar):
        raise CrosswalkError(f"CLAVE_BAR must have 8 digits: {clave_bar!r}")
    return clave_bar[:4] + clave_bar[5:]


def build_crosswalk(claves: Iterable[str]) -> dict[str, str]:
    """REDATAM code -> CLAVE_BAR. Fails if dropping the area digit is ambiguous."""
    crosswalk: dict[str, str] = {}
    for clave in claves:
        code = short_code(clave)
        if code in crosswalk:
            raise CrosswalkError(f"{code} matches both {crosswalk[code]} and {clave}")
        crosswalk[code] = clave
    return crosswalk


def plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    letters = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"[^A-Z0-9]+", " ", letters.upper()).strip()


def area_status(in_redatam: bool, persons: int, layer_persons: int | None = None) -> str:
    """``layer_persons`` is the geoportal population of a code that REDATAM lacks."""
    if not in_redatam:
        return "not_in_redatam" if layer_persons is None else area_status(True, layer_persons)
    return "populated" if persons else "no_residents"


def read_features(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["features"]


def base_totals(raw: Path, scope: str = "national") -> dict[str, dict[str, Counter[str]]]:
    """Entity -> REDATAM code -> census type (1 national, 2 indigenous) -> count."""
    tables = read_gzip_json(raw / scope / "base-totals.json.gz")["tables"]
    totals: dict[str, dict[str, Counter[str]]] = {}
    for name, table in tables.items():
        by_area: dict[str, Counter[str]] = {}
        for code, counts in counts_by_area(table).items():
            tally = by_area.setdefault(redatam_code(code), Counter())
            for (census_type, _), count in counts.items():
                tally[str(census_type)] += count
        totals[name.removeprefix("N")] = by_area
    return totals


def write_csv(path: Path, fields: Iterable[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cartography", type=Path, required=True)
    parser.add_argument("--layer", type=Path, required=True, help=f"CSV export of {LAYER_URL}")
    args = parser.parse_args(argv)
    for name in (BARRIO_FILE, BLOCK_FILE):
        if not (args.cartography / name).exists():
            parser.error(f"{args.cartography / name} is missing. Unpack {CARTOGRAPHY_URL} there.")

    raw = args.output / "raw"
    layer = read_layer(args.layer)
    totals = base_totals(raw)
    names_table = read_gzip_json(raw / "national" / "base-names.json.gz")["tables"]["NAMES"]
    redatam_names = {row["values"][0]: row["values"][1] for row in names_table["data"]}
    official = {
        feature["properties"]["CLAVE_BAR"]: feature["properties"]
        for feature in read_features(args.cartography / BARRIO_FILE)
    }
    crosswalk = build_crosswalk(official)
    blocks = Counter(
        feature["properties"]["CLV"] + feature["properties"]["BAR_LOC"]
        for feature in read_features(args.cartography / BLOCK_FILE)
    )

    rows = []
    name_differences = []
    for code, clave in sorted(crosswalk.items(), key=lambda item: item[1]):
        place = official[clave]
        persons = totals["PERSONA"].get(code, Counter())
        in_redatam = code in redatam_names
        layer_persons = number(layer[code]["pob1"]) if code in layer else None
        status = area_status(in_redatam, persons.total(), layer_persons)
        known = status != "not_in_redatam"
        if in_redatam and plain(redatam_names[code]) != plain(place["BARLO_DESC"]):
            name_differences.append(
                {
                    "area_code": clave,
                    "cartography": place["BARLO_DESC"],
                    "redatam": redatam_names[code],
                }
            )
        rows.append(
            {
                "area_code": clave,
                "redatam_code": code,
                "district_code": place["CLAVE"],
                "department_code": place["DPTO"],
                "area_type": AREA_TYPES[place["AREA"]],
                "name": place["BARLO_DESC"],
                "district_name": place["DIST_DESC_"],
                "department_name": place["DPTO_DESC"],
                "in_redatam": "yes" if in_redatam else "no",
                "status": status,
                "persons": persons.total() if known else "",
                "persons_indigenous_census": persons["2"] if known else "",
                "households": totals["HOGAR"].get(code, Counter()).total() if known else "",
                "dwellings": totals["VIVIENDA"].get(code, Counter()).total() if known else "",
            }
        )
    write_csv(args.output / "crosswalk" / "areas.csv", AREA_FIELDS, rows)

    absent = [row for row in rows if row["in_redatam"] == "no"]
    unmatched = []
    for code in sorted(set(redatam_names) - set(crosswalk)):
        persons = totals["PERSONA"].get(code, Counter())
        unmatched.append(
            {
                "redatam_code": code,
                "district_code": code[:4],
                "redatam_name": redatam_names[code].strip(),
                "persons": persons.total(),
                "persons_indigenous_census": persons["2"],
                "households": totals["HOGAR"].get(code, Counter()).total(),
                "dwellings": totals["VIVIENDA"].get(code, Counter()).total(),
                "absent_official_codes_in_district": " ".join(
                    row["area_code"] for row in absent if row["district_code"] == code[:4]
                ),
            }
        )
    write_csv(args.output / "crosswalk" / "redatam_only.csv", unmatched[0], unmatched)

    summary = {
        "cartography_codes": len(crosswalk),
        "redatam_codes": len(redatam_names),
        "shared_codes": len(set(redatam_names) & set(crosswalk)),
        "only_in_cartography": len(absent),
        "only_in_cartography_by_area_type": dict(Counter(row["area_type"] for row in absent)),
        "only_in_cartography_named_indigenous_community": sum(
            row["name"].startswith("COM INDIG") for row in absent
        ),
        "census_blocks_in_codes_only_in_cartography": sum(
            blocks[row["redatam_code"]] for row in absent
        ),
        "only_in_cartography_with_zero_residents_in_geoportal": sum(
            row["status"] == "no_residents" for row in absent
        ),
        "only_in_cartography_blank_in_geoportal": sum(
            row["status"] == "not_in_redatam" for row in absent
        ),
        "geoportal_codes": len(layer),
        "geoportal_codes_not_in_cartography": sorted(set(layer) - set(crosswalk)),
        "geoportal_persons": sum(number(row["pob1"]) or 0 for row in layer.values()),
        "only_in_redatam": len(unmatched),
        "persons_in_codes_only_in_redatam": sum(row["persons"] for row in unmatched),
        "status": dict(Counter(row["status"] for row in rows)),
        "persons_total": sum(tally.total() for tally in totals["PERSONA"].values()),
        "name_differences_on_shared_codes": name_differences,
    }
    path = args.output / "crosswalk" / "reconciliation.json"
    path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
