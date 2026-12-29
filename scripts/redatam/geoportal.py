"""Cross-check REDATAM against the barrio layer of INE's geoportal.

The layer ``barloc_absoluto_16_12_25`` holds 95 census 2022 counts by barrio or
localidad. It was tabulated by INE independently of our queries, so equal counts
confirm both the extraction and the code join. Writes ``checks/geoportal.csv``
(one row per measure) and ``checks/geoportal-differences.csv``.

Household goods, cooking fuel, and sewer connection count dwellings in the layer
and households in REDATAM. They are compared by district, where a REDATAM control
table counts dwellings, or left out. Standard library only::

    python -m scripts.redatam.geoportal --output data/raw/redatam --layer barloc.csv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import sys
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from scripts.redatam.catalog import GOODS, TABLES_BY_ID
from scripts.redatam.extract import DEFAULT_OUTPUT, read_gzip_json
from scripts.redatam.tables import Key, counts_by_area

LAYER_URL = (
    "https://geonode.ine.gov.py/geoserver/ows?service=WFS&version=1.0.0&request=GetFeature"
    "&typename=geonode%3Abarloc_absoluto_16_12_25&outputFormat=csv"
)
LAYER_PAGE = "https://geonode.ine.gov.py/catalogue/#/dataset/825"

# Layer field -> (REDATAM table, accepted codes of its first variable, or None for all).
BARRIO_MEASURES: dict[str, tuple[str, Collection[int] | None]] = {
    "pob1": ("age-sex", None),
    "pob4": ("age-sex", range(1, 4)),
    "pob5": ("age-sex", range(4, 14)),
    "pob6": ("age-sex", range(14, 18)),
    "hog1": ("nbi-any", None),
    "hog6": ("household-type", (1,)),
    "hog7": ("household-type", (2,)),
    "hog8": ("household-type", (3,)),
    "hog9": ("household-type", (4,)),
    "hog10": ("household-type", (5,)),
    "hog11": ("household-head-sex", (1,)),
    "hog12": ("household-head-sex", (2,)),
    # Code 30 is a person without a dwelling, which the layer does not count.
    "viv1": ("dwelling-type", range(11, 30)),
    "viv2": ("wall-material", None),
    "viv3": ("dwelling-type", range(21, 30)),
    "viv4": ("electricity", (1, 8, 9)),
    "viv5": ("water-source", (1, 2, 3, 4)),
    "viv7": ("waste-disposal", (2,)),
    **{f"viv{14 + code}": ("wall-material", (code,)) for code in range(1, 11)},
    "viv25": ("floor-material", (1,)),
    "viv26": ("floor-material", (3,)),
    "viv27": ("floor-material", (5,)),
    "viv28": ("floor-material", (4,)),
    "viv29": ("floor-material", (6,)),
    "viv30": ("floor-material", (2,)),
    "viv31": ("floor-material", (7,)),
    "viv32": ("floor-material", (8,)),
    "viv33": ("floor-material", (9,)),
    **{f"viv{33 + code}": ("roof-material", (code,)) for code in range(1, 11)},
    **{f"viv{65 + code}": ("land-tenure", (code,)) for code in range(1, 9)},
}

# Layer field -> (district control table, accepted key).
DISTRICT_MEASURES: dict[str, tuple[str, Key]] = {
    "viv8": ("DDRAIN", (1,)),
    "viv9": ("DTYPE", (1, 11)),
    "viv10": ("DTYPE", (1, 16)),
    "viv11": ("DTYPE", (1, 13)),
    "viv12": ("DTYPE", (1, 12)),
    "viv13": ("DTYPE", (1, 14)),
    "viv14": ("DTYPE", (1, 15)),
    "viv57": ("DVEH", (1,)),
    **{
        field: (f"D{variable}", (1,))
        for field, variable in {
            "viv44": "V1401", "viv45": "V1402", "viv46": "V1412", "viv47": "V1413",
            "viv48": "V1414", "viv49": "V1403", "viv50": "V1404", "viv51": "V1405",
            "viv52": "V1406", "viv53": "V1407", "viv58": "V1411", "viv59": "V1415",
        }.items()
        if variable in GOODS
    },
}


def layer_code(row: Mapping[str, str]) -> str:
    """REDATAM-style code. Some rows of the layer lost their leading zeros."""
    return row["cod_dep"].zfill(2) + row["cod_dis"].zfill(2) + row["cod_bar_lo"].zfill(3)


def number(text: str | None) -> int | None:
    return int(float(text)) if text else None


def read_layer(path: Path) -> dict[str, dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    layer = {layer_code(row): row for row in rows}
    if len(layer) != len(rows):
        raise ValueError("The geoportal layer repeats a barrio code")
    return layer


def select(counts: Mapping[Key, int], codes: Collection[int] | None) -> int:
    return sum(count for key, count in counts.items() if codes is None or key[0] in codes)


def compare(raw: Path, layer: Mapping[str, Mapping[str, str]]) -> list[dict[str, Any]]:
    """One row per area and field present in both sources."""
    rows: list[dict[str, Any]] = []
    cache: dict[str, dict[str, Counter[Key]]] = {}
    for field, (table_id, codes) in BARRIO_MEASURES.items():
        if table_id not in cache:
            scope = "asuncion" if TABLES_BY_ID[table_id].in_geoportal else "national"
            payload = read_gzip_json(raw / scope / f"{table_id}.json.gz")["tables"]
            cache[table_id] = {
                f"{code:07d}": counts
                for code, counts in counts_by_area(payload["BYBARRIO"]).items()
            }
        for code, counts in cache[table_id].items():
            published = number(layer[code][field]) if code in layer else None
            if published is not None:
                rows.append(
                    {"level": "barrio", "field": field, "table": table_id, "code": code,
                     "redatam": select(counts, codes), "geoportal": published}
                )

    controls = read_gzip_json(raw / "district" / "control-dwelling-goods.json.gz")["tables"]
    sums: dict[str, Counter[str]] = defaultdict(Counter)
    for code, row in layer.items():
        for field in DISTRICT_MEASURES:
            sums[code[:4]][field] += number(row[field]) or 0
    for field, (name, key) in DISTRICT_MEASURES.items():
        for district, counts in counts_by_area(controls[name]).items():
            code = f"{district:04d}"
            rows.append(
                {"level": "district", "field": field, "table": name, "code": code,
                 "redatam": counts[key], "geoportal": sums[code][field]}
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    from scripts.redatam.areas import write_csv

    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--layer", type=Path, required=True, help=f"CSV export of {LAYER_URL}")
    args = parser.parse_args(argv)
    rows = compare(args.output / "raw", read_layer(args.layer))

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["level"], row["field"], row["table"]].append(row)
    summary = [
        {
            "level": level, "field": field, "table": table, "areas": len(items),
            "equal": sum(item["redatam"] == item["geoportal"] for item in items),
            "redatam_total": sum(item["redatam"] for item in items),
            "geoportal_total": sum(item["geoportal"] for item in items),
            "largest_difference": max(
                (item["redatam"] - item["geoportal"] for item in items), key=abs
            ),
        }
        for (level, field, table), items in grouped.items()
    ]
    write_csv(args.output / "checks" / "geoportal.csv", summary[0], summary)
    write_csv(
        args.output / "checks" / "geoportal-differences.csv",
        rows[0],
        (row for row in rows if row["redatam"] != row["geoportal"]),
    )
    for item in summary:
        print(" ".join(str(value) for value in item.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
