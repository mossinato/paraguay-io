"""Turn the raw REDATAM tables into tidy counts keyed by official codes.

For every catalog table this writes::

    tidy/barrio/<id>.csv.gz      area_code (CLAVE_BAR), categories, count, missing_reason
    tidy/barrio/<id>.areas.csv.gz    one row per area: universe, answers, non-answers
    tidy/district/...            the same by 4-digit district code
    tidy/unmatched/<id>.csv      REDATAM codes with no official barrio code
    tidy/codebook.json           universe, categories, and checks of every table

A count is 0 only where REDATAM has cases for the area and none in that
category. Everything else is empty with a reason. Standard library only::

    python -m scripts.redatam.tidy --output data/raw/redatam
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import itertools
import json
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scripts.redatam.areas import redatam_code
from scripts.redatam.catalog import (
    ENTITY_LABELS,
    NOT_INVESTIGATED,
    NOT_REPORTED,
    TABLES,
    VALID,
    Table,
    category_status,
)
from scripts.redatam.extract import DEFAULT_OUTPUT, read_gzip_json
from scripts.redatam.tables import (
    Key,
    cells,
    check_marginals,
    counts_by_area,
    dimension_labels,
)

IMPLICIT_NO_CODE = 0
NOT_ASKED_CODE = 888
CENSUS_NAMES = {1: "national", 2: "indigenous"}

SUMMARY_FIELDS = (
    "area_code", "entity_total", "universe", "valid", NOT_REPORTED, NOT_INVESTIGATED,
    "outside_universe", "missing_reason",
)


@dataclass
class TableResult:
    table: Table
    labels: list[dict[int, str]]
    counts: dict[str, Counter[Key]]
    unmatched: dict[str, Counter[Key]]
    problems: list[str] = field(default_factory=list)
    observed_universe: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AreaSummary:
    entity_total: int
    universe: int
    by_status: Counter[str]
    missing_reason: str


def column(variable: str) -> str:
    return variable.split(".")[1].lower()


def merge_labels(table: Table, *payloads: Mapping[str, Any]) -> list[dict[int, str]]:
    """Category labels from the answers, replaced by ours where we defined the variable."""
    merged: list[dict[int, str]] = [{} for _ in table.variables]
    for payload in payloads:
        labels = dimension_labels(dict(payload))[-len(table.variables):]
        for target, source in zip(merged, labels, strict=True):
            target.update(source)
    for index, variable in enumerate(table.variables):
        merged[index].update(
            {
                code: label
                for code, label in table.labels.get(variable, {}).items()
                if code in merged[index]
            }
        )
    return [dict(sorted(labels.items())) for labels in merged]


def summarize(
    counts: Mapping[Key, int],
    labels: Mapping[int, str],
    *,
    status: str,
    persons: int,
    entity_total: int,
) -> AreaSummary:
    """Say how many cases answered and, if none did, why the area has no value."""
    by_status: Counter[str] = Counter()
    for key, count in counts.items():
        by_status[category_status(labels[key[0]])] += count
    universe = by_status.total()
    if status == "not_in_redatam":
        reason = "not_published"
    elif universe == 0:
        reason = "uninhabited" if persons == 0 else "not_applicable"
    elif by_status[VALID] == 0:
        reason = NOT_INVESTIGATED if by_status[NOT_INVESTIGATED] else NOT_REPORTED
    else:
        reason = ""
    return AreaSummary(entity_total, universe, by_status, reason)


def add_implicit_no(
    counts: dict[str, Counter[Key]], eligible: Mapping[str, int]
) -> list[str]:
    """Add the persons in the universe that REDATAM leaves out because they answered no."""
    problems = []
    for code, total in eligible.items():
        rest = total - counts.get(code, Counter()).total()
        if rest < 0:
            problems.append(f"{code}: {-rest} more cases than persons in the universe")
        elif rest:
            counts.setdefault(code, Counter())[(IMPLICIT_NO_CODE,)] += rest
    return problems


def add_not_asked(counts: dict[str, Counter[Key]], others: Mapping[str, int]) -> None:
    """Add the persons counted by the census that did not ask the question."""
    for code, total in others.items():
        if total:
            counts.setdefault(code, Counter())[(NOT_ASKED_CODE,)] += total


def universe_profile(table: Table, universe: Mapping[str, Any]) -> dict[str, Any]:
    """Observed ages (persons) or dwelling types, and the split by census type."""
    dimensions = [item["name"] for item in universe["metadata"]["dimensions"]]
    census: Counter[int] = Counter()
    second: Counter[int] = Counter()
    third: Counter[int] = Counter()
    for codes, count in cells(dict(universe)):
        census[codes[0]] += count
        if len(codes) > 2:
            second[codes[1]] += count
        if len(codes) > 3:
            third[codes[2]] += count
    profile: dict[str, Any] = {
        "national_census": census[1],
        "indigenous_census": census[2],
    }
    if "P04" in dimensions and second:
        profile["ages"] = [min(second), max(second)]
    elif second:
        profile[f"cases_by_{dimensions[1].lower()}"] = dict(sorted(second.items()))
    if third:
        profile[f"cases_by_{dimensions[2].lower()}"] = dict(sorted(third.items()))
    return profile


def load_table(
    raw: Path,
    table: Table,
    crosswalk: Mapping[str, str],
    eligible: Mapping[str, int] | None,
    not_asked: Mapping[str, int] | None = None,
    scope: str = "national",
) -> TableResult:
    payload = read_gzip_json(raw / scope / f"{table.id}.json.gz")["tables"]
    problems = check_marginals(payload["BYBARRIO"], payload["OVERALL"])
    by_code = {
        redatam_code(code): counts for code, counts in counts_by_area(payload["BYBARRIO"]).items()
    }
    labels = merge_labels(table, payload["OVERALL"], payload["BYBARRIO"])
    if table.implicit_no and eligible is not None:
        problems += add_implicit_no(by_code, eligible)
        labels[0] = {IMPLICIT_NO_CODE: table.implicit_no, **labels[0]}
    elif eligible is not None:
        listed = sum(counts.total() for counts in by_code.values())
        if listed != sum(eligible.values()):
            problems.append(f"{listed} cases, {sum(eligible.values())} persons in the universe")
    if table.census and not_asked is not None:
        add_not_asked(by_code, not_asked)
        other = CENSUS_NAMES[3 - table.census]
        labels[0] = {**labels[0], NOT_ASKED_CODE: f"Not asked in the {other} census"}
    return TableResult(
        table=table,
        labels=labels,
        counts={crosswalk[code]: item for code, item in by_code.items() if code in crosswalk},
        unmatched={code: item for code, item in by_code.items() if code not in crosswalk},
        problems=problems,
        observed_universe=universe_profile(table, payload["UNIVERSE"]),
    )


def write_csv_gz(path: Path, fields: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as target, gzip.GzipFile(
        filename="", fileobj=target, mode="wb", mtime=0
    ) as archive, io.TextIOWrapper(archive, encoding="utf-8", newline="") as text:
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def tidy_rows(
    area_codes: Iterable[str],
    counts: Mapping[str, Mapping[Key, int]],
    labels: Sequence[Mapping[int, str]],
    summaries: Mapping[str, AreaSummary],
) -> Iterable[list[Any]]:
    keys = list(itertools.product(*labels))
    for area in area_codes:
        reason = summaries[area].missing_reason
        area_counts = counts.get(area, {})
        for key in keys:
            count = area_counts.get(key, 0)
            # Real non-answer counts stay visible; only an unsupported zero is emptied.
            if reason and count == 0:
                yield [area, *key, "", reason]
            else:
                yield [area, *key, count, ""]


def summary_rows(summaries: Mapping[str, AreaSummary]) -> Iterable[list[Any]]:
    for area, item in summaries.items():
        if item.missing_reason == "not_published":
            yield [area, "", "", "", "", "", "", item.missing_reason]
            continue
        yield [
            area, item.entity_total, item.universe, item.by_status[VALID],
            item.by_status[NOT_REPORTED], item.by_status[NOT_INVESTIGATED],
            item.entity_total - item.universe, item.missing_reason,
        ]


def read_areas(output: Path) -> list[dict[str, str]]:
    with open(output / "crosswalk" / "areas.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def persons_by_age(raw: Path, scope: str = "national") -> dict[str, Counter[Key]]:
    """REDATAM code -> (census type, lowest age of the band) -> persons."""
    table = read_gzip_json(raw / scope / "base-ages.json.gz")["tables"]["AGES"]
    return {
        redatam_code(code): counts
        for code, counts in counts_by_area(table).items()
    }


def persons_from(
    ages: Mapping[str, Counter[Key]], min_age: int, census: int | None = None
) -> dict[str, int]:
    return {
        code: sum(
            count
            for (census_type, age), count in counts.items()
            if age >= min_age and census in (None, census_type)
        )
        for code, counts in ages.items()
    }


def entity_totals(raw: Path, scope: str = "national") -> dict[str, dict[str, int]]:
    tables = read_gzip_json(raw / scope / "base-totals.json.gz")["tables"]
    return {
        name.removeprefix("N"): {
            redatam_code(code): counts.total() for code, counts in counts_by_area(table).items()
        }
        for name, table in tables.items()
    }


def sum_by_district(values: Mapping[str, Counter[Key]]) -> dict[str, Counter[Key]]:
    districts: dict[str, Counter[Key]] = {}
    for code, counts in values.items():
        districts.setdefault(code[:4], Counter()).update(counts)
    return districts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--only", action="append")
    args = parser.parse_args(argv)

    raw = args.output / "raw"
    tidy = args.output / "tidy"
    all_areas = read_areas(args.output)
    crosswalk = {area["redatam_code"]: area["area_code"] for area in all_areas}
    ages = persons_by_age(raw)
    totals = entity_totals(raw)
    persons_by_district: Counter[str] = Counter()
    for code, count in totals["PERSONA"].items():
        persons_by_district[code[:4]] += count

    codebook: dict[str, Any] = {}
    failed = False
    for table in TABLES:
        if args.only and table.id not in args.only:
            continue
        scope = "asuncion" if table.in_geoportal else "national"
        areas = [
            area for area in all_areas if scope == "national" or area["district_code"] == "0000"
        ]
        districts = sorted({area["district_code"] for area in areas})
        eligible = not_asked = None
        if table.min_age is not None:
            eligible = persons_from(ages, table.min_age, table.census)
        if table.min_age is not None and table.census:
            not_asked = persons_from(ages, table.min_age, 3 - table.census)
        result = load_table(raw, table, crosswalk, eligible, not_asked, scope)
        entity = {
            code: count
            for code, count in totals[table.entity].items()
            if scope == "national" or code.startswith("0000")
        }
        columns = ["area_code", *(column(item) for item in table.variables), "count"]
        columns.append("missing_reason")

        summaries = {
            area["area_code"]: summarize(
                result.counts.get(area["area_code"], Counter()),
                result.labels[0],
                status=area["status"],
                persons=int(area["persons"] or 0),
                entity_total=entity.get(area["redatam_code"], 0),
            )
            for area in areas
        }
        write_csv_gz(
            tidy / "barrio" / f"{table.id}.csv.gz",
            columns,
            tidy_rows(summaries, result.counts, result.labels, summaries),
        )
        write_csv_gz(
            tidy / "barrio" / f"{table.id}.areas.csv.gz", SUMMARY_FIELDS, summary_rows(summaries)
        )

        # Residents of the codes without an official barrio still belong to a district.
        district_counts = sum_by_district({**result.counts, **result.unmatched})
        district_entity: Counter[str] = Counter()
        for code, count in entity.items():
            district_entity[code[:4]] += count
        district_summaries = {
            code: summarize(
                district_counts.get(code, Counter()),
                result.labels[0],
                status="populated",
                persons=persons_by_district[code],
                entity_total=district_entity[code],
            )
            for code in districts
        }
        write_csv_gz(
            tidy / "district" / f"{table.id}.csv.gz",
            columns,
            tidy_rows(districts, district_counts, result.labels, district_summaries),
        )
        write_csv_gz(
            tidy / "district" / f"{table.id}.areas.csv.gz",
            SUMMARY_FIELDS,
            summary_rows(district_summaries),
        )
        write_csv_gz(
            tidy / "unmatched" / f"{table.id}.csv.gz",
            ["redatam_code", *columns[1:-1]],
            (
                [code, *key, count]
                for code, counts in sorted(result.unmatched.items())
                for key, count in sorted(counts.items())
            ),
        )

        national = Counter(item.missing_reason or "has_value" for item in summaries.values())
        statuses: Counter[str] = Counter()
        for counts in (*result.counts.values(), *result.unmatched.values()):
            for key, count in counts.items():
                statuses[category_status(result.labels[0][key[0]])] += count
        codebook[table.id] = {
            "roadmap_item": table.item,
            "title": table.title,
            "theme": table.theme,
            "counts": ENTITY_LABELS[table.entity],
            "coverage": scope,
            "universe": table.universe,
            "observed_universe": result.observed_universe,
            "entity_total": sum(entity.values()),
            "cases": statuses.total(),
            "cases_by_status": dict(statuses),
            "outside_universe": sum(entity.values()) - statuses.total(),
            "barrios_by_status": dict(national),
            "sensitive": table.sensitive,
            "notes": list(table.notes),
            "columns": {
                column(variable): {
                    "redatam_variable": variable,
                    "categories": {
                        str(code): {"label": label, "status": category_status(label)}
                        for code, label in labels.items()
                    },
                }
                for variable, labels in zip(table.variables, result.labels, strict=True)
            },
            "problems": result.problems,
        }
        failed = failed or bool(result.problems)
        flag = f"  PROBLEMS: {result.problems[:3]}" if result.problems else ""
        print(f"{table.id}: {statuses.total()} cases, {dict(national)}{flag}", flush=True)

    if not args.only:
        path = tidy / "codebook.json"
        path.write_text(json.dumps(codebook, indent=1, ensure_ascii=False) + "\n", "utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
