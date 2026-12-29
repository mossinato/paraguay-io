"""Publish the prepared census indicators in the shared format.

Reads the payloads written by ``scripts/redatam/indicators.py``, where the
minimum-count rule is already applied, and writes
``public/data/<region>/indicators/values/``, the region ``index.json``, and one
report. Only Asunción neighborhoods are published so far. Standard library only::

    python -m scripts.redatam.publish --output data/raw/redatam
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

from scripts.indicator_format import (
    GEOGRAPHIES,
    IndicatorFormatError,
    build_indicator,
    indicators_dir,
    publish_indicators,
    write_json,
)
from scripts.redatam.extract import DEFAULT_OUTPUT, read_gzip_json
from scripts.redatam.indicators import DEFINITIONS, NOT_MAPPED, SMALL_COUNT, Definition

GEOGRAPHY = "asuncion-neighborhood"
REPORT_NAME = "redatam-asuncion.json"
CITY_CODE = "0000"


def mapped_definitions(geography: str) -> list[Definition]:
    skipped = NOT_MAPPED.get(geography, ())
    return [definition for definition in DEFINITIONS if definition.table not in skipped]


def check_hidden_areas(payload: dict[str, Any], indicator: dict[str, Any]) -> None:
    """Stop if a hidden area still shows a value or a count."""
    hidden = {code for code, reason in indicator["missing"].items() if reason == SMALL_COUNT}
    if hidden != set(payload["disclosure"]["hidden"]):
        raise IndicatorFormatError(f"{indicator['id']}: hidden areas do not match the rule.")
    series = [indicator["values"], *(item["values"] for item in indicator.get("details", []))]
    if any(values[code] is not None for values in series for code in hidden):
        raise IndicatorFormatError(f"{indicator['id']}: a hidden area still has a number.")


def city_checks(output: Path, tables: set[str]) -> list[dict[str, Any]]:
    """City figures compared with INE's workbooks by ``scripts/redatam/validate.py``.

    Leave out any table with hidden areas: its exact city count minus the visible
    counts is the sum of the hidden ones.
    """
    with (output / "checks" / "validation.csv").open(encoding="utf-8", newline="") as handle:
        return [
            {
                "table": row["table"],
                "measure": row["measure"],
                "computed": float(row["extracted"]),
                "published": float(row["published"]),
                "source": row["source"],
                "ok": row["passed"] == "True",
            }
            for row in csv.DictReader(handle)
            if row["area_code"] == CITY_CODE and row["table"] in tables
        ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    region_id = GEOGRAPHIES[GEOGRAPHY]["region_id"]
    definitions = mapped_definitions(GEOGRAPHY)
    folder = args.output / "indicators" / GEOGRAPHY
    payloads = [read_gzip_json(folder / f"{item.id}.json.gz") for item in definitions]
    indicators = []
    for payload in payloads:
        indicator = build_indicator(**payload["build_indicator"])
        check_hidden_areas(payload, indicator)
        indicators.append(indicator)
    publish_indicators(region_id, indicators)

    report = {
        "geography": GEOGRAPHY,
        "indicators": [
            {
                "id": indicator["id"],
                "values": sum(value is not None for value in indicator["values"].values()),
                "hidden_by_small_count": len(payload["disclosure"]["hidden"]),
                "non_response_percent": payload["quality"]["non_response_percent"],
                "areas_above_20_percent_non_response": len(
                    payload["quality"]["high_non_response_percent"]
                ),
            }
            for payload, indicator in zip(payloads, indicators, strict=True)
        ],
        "city_checks": city_checks(
            args.output,
            {item.table for item in definitions}
            - {
                definition.table
                for definition, payload in zip(definitions, payloads, strict=True)
                if payload["disclosure"]["hidden"]
            },
        ),
    }
    write_json(indicators_dir(region_id) / "reports" / REPORT_NAME, report)
    hidden = sum(item["hidden_by_small_count"] for item in report["indicators"])
    print(f"{region_id}: {len(indicators)} indicators, {hidden} hidden values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
