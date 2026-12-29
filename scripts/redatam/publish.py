"""Publish the prepared census indicators in the shared format.

Reads the payloads written by ``scripts/redatam/indicators.py``, where the
minimum-count rule is already applied, and writes
``public/data/<region>/indicators/values/``, the region ``index.json``, and one
report per region. Standard library only::

    python -m scripts.redatam.publish --output data/raw/redatam
    python -m scripts.redatam.publish --output data/raw/redatam --region paraguay
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import Any

from scripts.indicator_format import (
    IndicatorFormatError,
    build_indicator,
    indicators_dir,
    publish_indicators,
    write_json,
)
from scripts.redatam.extract import DEFAULT_OUTPUT, read_gzip_json
from scripts.redatam.indicators import DEFICIT_IDS, DEFINITIONS, NOT_MAPPED, SMALL_COUNT

GEOGRAPHIES = {
    "asuncion": ("asuncion-neighborhood",),
    "paraguay": ("paraguay-neighborhood", "paraguay-district"),
}
CITY_CODE = "0000"
TABLES = {definition.id: definition.table for definition in DEFINITIONS}


def mapped_ids(geography: str) -> list[str]:
    skipped = NOT_MAPPED.get(geography, ())
    ids = [definition.id for definition in DEFINITIONS if definition.id not in skipped]
    return [*ids, *DEFICIT_IDS] if geography == "paraguay-district" else ids


def check_hidden_areas(payload: dict[str, Any], indicator: dict[str, Any]) -> None:
    hidden = {code for code, reason in indicator["missing"].items() if reason == SMALL_COUNT}
    if hidden != set(payload["disclosure"]["hidden"]):
        raise IndicatorFormatError(f"{indicator['id']}: hidden areas do not match the rule.")


def read_checks(output: Path, tables: Collection[str]) -> list[dict[str, str]]:
    """Comparisons with INE's workbooks made by ``scripts/redatam/validate.py``."""
    with (output / "checks" / "validation.csv").open(encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["table"] in tables]


def city_checks(rows: Iterable[dict[str, str]]) -> list[dict[str, Any]]:
    return [
        {
            "table": row["table"],
            "measure": row["measure"],
            "computed": float(row["extracted"]),
            "published": float(row["published"]),
            "source": row["source"],
            "ok": row["passed"] == "True",
        }
        for row in rows
        if row["area_code"] == CITY_CODE
    ]


def table_checks(rows: Iterable[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["table"], row["level"]), []).append(row)
    return [
        {
            "table": table,
            "level": level,
            "compared": len(members),
            "equal": sum(not float(row["difference"]) for row in members),
            "within_tolerance": sum(row["passed"] == "True" for row in members),
        }
        for (table, level), members in sorted(groups.items())
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--region", choices=GEOGRAPHIES, default="asuncion")
    args = parser.parse_args(argv)

    indicators = []
    entries: dict[str, list[dict[str, Any]]] = {}
    # An exact total next to the visible counts would give the sum of the hidden ones.
    checked: set[str] = set()
    with_hidden: set[str] = set()
    for geography in GEOGRAPHIES[args.region]:
        for indicator_id in mapped_ids(geography):
            path = args.output / "indicators" / geography / f"{indicator_id}.json.gz"
            payload = read_gzip_json(path)
            indicator = build_indicator(**payload["build_indicator"])
            check_hidden_areas(payload, indicator)
            indicators.append(indicator)
            hidden = len(payload["disclosure"]["hidden"])
            if table := TABLES.get(indicator_id):
                checked.add(table)
                if hidden:
                    with_hidden.add(table)
            quality = payload["quality"]
            entries.setdefault(geography, []).append(
                {
                    "id": indicator_id,
                    "values": sum(value is not None for value in indicator["values"].values()),
                    "hidden_by_small_count": hidden,
                    "non_response_percent": quality["non_response_percent"],
                    "areas_above_20_percent_non_response": len(
                        quality["high_non_response_percent"]
                    ),
                }
            )
    publish_indicators(args.region, indicators)

    report: dict[str, Any]
    if args.region == "asuncion":
        [(geography, items)] = entries.items()
        report = {
            "geography": geography,
            "indicators": items,
            "city_checks": city_checks(read_checks(args.output, checked - with_hidden)),
        }
    else:
        report = {
            "geographies": entries,
            "checks": table_checks(read_checks(args.output, checked)),
        }
    write_json(indicators_dir(args.region) / "reports" / f"redatam-{args.region}.json", report)
    total = sum(item["hidden_by_small_count"] for items in entries.values() for item in items)
    print(f"{args.region}: {len(indicators)} indicators, {total} hidden values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
