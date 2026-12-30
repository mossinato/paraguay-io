#!/usr/bin/env python3
"""Export INE 2022 census indicators and population projections by district.

Covers the 263 districts with the tables INE already publishes by district:

- population by sex, age group, and urban or rural area, with median age
- projections of the 2025 revision, 2026 to 2035
- household heads, dwellings, basic services, technology, and household goods
- school attendance, education level, illiteracy, and years of schooling
- labor force participation
- place of birth and migration between departments, 2017 to 2022
- disability by type
- unsatisfied basic needs (NBI), monetary poverty with its limits, and the
  multidimensional poverty index (IPM) with its 13 deprivation rates

``ine_district_tables`` reads the workbooks and joins the printed names to
official codes. Every table is compared with INE's department and national
totals, and any difference stops the export.

Workbooks are cached under ``data/interim/ine-indicators/downloads/``
(gitignored). Writes committed artifacts under
``public/data/paraguay/indicators/`` (see ``docs/INDICATOR_FORMAT.md``):

- ``values/district/<id>.json``
- ``index.json``
- ``reports/ine-district-tables.json`` (joins, corrections, and total checks)

It also lists the index in ``public/data/paraguay/manifest.json`` and keeps the
other layers there.

Dependencies (install once)::

    uv pip install openpyxl requests

Reproduce::

    python scripts/export_district_indicators.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from asuncion_manifest import upsert_manifest_layer  # noqa: E402
from district_codes import DistrictCodes  # noqa: E402
from export_asuncion_indicators import (  # noqa: E402
    CITY_IPM_INCIDENCE,
    DEFAULT_DOWNLOAD_DIR,
    DEPRIVATIONS,
    MANIFEST_LAYER,
    POVERTY_BREAKS,
    Report,
    SourceTableError,
    Workbook,
    fetch_workbooks,
)
from export_asuncion_indicators import WORKBOOKS as ASUNCION_WORKBOOKS  # noqa: E402
from indicator_format import (  # noqa: E402
    area_codes,
    build_indicator,
    indicators_dir,
    publish_indicators,
    quantile_breaks,
    rounded,
    write_json,
)
from ine_district_tables import (  # noqa: E402
    CAPITAL,
    CENSORED_RATES_FROM,
    Reader,
    Table,
    Workbooks,
    add_parts_check,
    add_table_checks,
)

OUT_MANIFEST = ROOT / "public" / "data" / "paraguay" / "manifest.json"
REGION_ID = "paraguay"
GEOGRAPHY = "paraguay-district"
CENSUS_YEAR = 2022
PROJECTION_YEARS = (2026, 2030, 2035)
LIBRARY = "Publicaciones/Biblioteca/documento"

# Share of people without an answer, in percent, that gets a warning.
NOT_REPORTED_LIMIT = 10

# docs/INDICATOR_FORMAT.md, "Small numbers".
MIN_BASE = 50
MIN_BASE_SENSITIVE = 100
MIN_CASES_SENSITIVE = 5
SMALL_COUNT = "small_count"

IPM_COVERAGE = (
    "The IPM leaves out people in collective dwellings, domestic staff and their relatives, "
    "and homeless people."
)
UNKNOWN_TREATMENT_NOTE = "INE does not state how missing answers are treated."
# Mayor José Dejesús Martínez. INE prints three times the rate of any other district.
EXTREME_DEPARTURES = "1210"
ZERO_CLASS_NOTE = (
    "The class that contains zero holds districts that gain residents and districts that lose them."
)

WORKBOOKS: dict[str, Workbook] = {
    "population": ASUNCION_WORKBOOKS["population"],
    "housing": Workbook(
        "housing.xlsx",
        "censo2022/documentos/Resultados finales_Caracterizacion de viviendas y hogar_2022.xlsx",
        "censo2022/",
    ),
    "education": Workbook(
        "education.xlsx",
        f"{LIBRARY}/268/Cuadros  Educación_CNPV 2022.xlsx",
        "publication-single.php?codec=268",
    ),
    "education-annex": ASUNCION_WORKBOOKS["education"],
    "disability": ASUNCION_WORKBOOKS["disability"],
    "labor": Workbook(
        "labor.xlsx",
        f"{LIBRARY}/281/Datos de  Actividad Laboral.xlsx",
        "publication-single.php?codec=281",
    ),
    "migration": Workbook(
        "migration.xlsx",
        f"{LIBRARY}/279/Cuadros_de_Migracion.xlsx",
        "publication-single.php?codec=279",
    ),
    "nbi": Workbook(
        "basic-needs.xlsx",
        f"{LIBRARY}/262/Paraguay.Hogares_por_Necesidades_Basicas_Insatisfechas(NBI).xlsx",
        "publication-single.php?codec=262",
    ),
    "poverty": ASUNCION_WORKBOOKS["poverty"],
    "ipm": ASUNCION_WORKBOOKS["ipm"],
    "projections": Workbook(
        "district-projections.xlsx",
        f"{LIBRARY}/284/Estimaciones y proyecciones Distrital. Revisión 2025.xlsx",
        "publication-single.php?codec=284",
        "INE, Estimaciones y proyecciones de la población distrital, revisión 2025",
    ),
}

# The household survey behind the poverty model does not cover these two
# departments, so INE marks their eight district estimates as synthetic.
SYNTHETIC_DEPARTMENTS = ("16", "17")

Value = float | int | None
Series = dict[str, Value]
AREAS = ("urban", "rural")


@dataclass
class Tables:
    """Every parsed table, after its totals were checked."""

    population: Table
    by_sex: Table
    ages: Table
    projections: Table
    heads: Table
    dwelling_type: Table
    services: Table
    technology: Table
    goods: Table
    attendance: Table
    education: Table
    literacy: Table
    labor: Table
    birthplace: Table
    migration: Table
    disability: Table
    basic_needs: Table
    poverty: Table
    ipm: Table
    deprivations: dict[str, dict[str, tuple[float, float | None]]]


def migration_rate(movers: float, residents_2017: float, residents_2022: float) -> float:
    """INE's rate: movers per 1,000 of the average of both years' residents."""
    return 1000 * movers / ((residents_2017 + residents_2022) / 2)


def read_tables(reader: Reader, report: Report) -> Tables:
    ipm = reader.ipm()
    tables = Tables(
        population=reader.population(),
        by_sex=reader.population_by_sex(),
        ages=reader.ages(),
        projections=reader.projections(),
        heads=reader.household_heads(),
        dwelling_type=reader.dwelling_type(),
        services=reader.services(),
        technology=reader.technology(),
        goods=reader.goods(),
        attendance=reader.attendance(),
        education=reader.education_level(),
        literacy=reader.literacy(),
        labor=reader.labor(),
        birthplace=reader.birthplace(),
        migration=reader.recent_migration(),
        disability=reader.disability(),
        basic_needs=reader.basic_needs(),
        poverty=reader.monetary_poverty(),
        ipm=ipm,
        deprivations=reader.deprivations(ipm),
    )
    check_tables(tables, report)
    check_migration_rates(tables, reader.published_migration_rates(), report)
    return tables


def check_tables(tables: Tables, report: Report) -> None:
    for table in (
        tables.population,
        tables.ages,
        tables.projections,
        tables.heads,
        tables.dwelling_type,
        tables.technology,
        tables.goods,
        tables.attendance,
        tables.education,
        tables.birthplace,
        tables.disability,
    ):
        add_table_checks(report, table, table.columns)
    add_table_checks(report, tables.by_sex, ("total", "men", "women"))
    add_table_checks(report, tables.literacy, ("total", "illiterate", "unknown"))
    add_table_checks(
        report, tables.services, ("dwellings", "water", "sanitation", "waste", "electricity")
    )
    add_table_checks(report, tables.basic_needs, ("households",))
    labor_counts = ("total", "in", "out", "unknown")
    add_table_checks(
        report,
        tables.labor,
        [f"{area}:{item}" for area in ("all", *AREAS) for item in labor_counts],
    )
    add_table_checks(report, tables.migration, ("stayed", "in", "out", "net"))
    # The national row also counts people whose department was not reported.
    add_table_checks(report, tables.migration, ("residents_2017", "residents_2022"), national=False)

    add_parts_check(report, tables.population, "total", AREAS)
    add_parts_check(report, tables.by_sex, "total", ("men", "women"))
    age_groups = ("0-14", "15-64", "65-plus")
    for area in ("total", *AREAS):
        add_parts_check(report, tables.ages, f"all:{area}", [f"{g}:{area}" for g in age_groups])
    add_parts_check(report, tables.heads, "total", ("men", "women"))
    add_parts_check(report, tables.dwelling_type, "total", list(Reader.DWELLING_TYPES))
    add_parts_check(report, tables.education, "total", list(Reader.EDUCATION_LEVELS))
    add_parts_check(report, tables.birthplace, "total", ("here", "elsewhere", "abroad", "unknown"))
    states = ("attending", "before", "never", "unknown")
    for group in ("all", "6-14", "15-17", "18-plus"):
        add_parts_check(
            report, tables.attendance, f"{group}:total", [f"{group}:{item}" for item in states]
        )
    add_parts_check(
        report, tables.attendance, "all:total", ("6-14:total", "15-17:total", "18-plus:total")
    )
    for area in ("all", *AREAS):
        add_parts_check(
            report,
            tables.labor,
            f"{area}:total",
            [f"{area}:{item}" for item in ("in", "out", "unknown")],
        )

    def same(name: str, left: Series, right: Series) -> None:
        equal = sum(left[code] == right[code] for code in left)
        report.equal(f"{name}, districts with the same count", equal, len(left))

    total = tables.population.column("total")
    same("Residents in Cuadro A1 and by sex", total, tables.by_sex.column("total"))
    same("Residents in Cuadro A1 and by age", total, tables.ages.column("all:total"))
    same(
        "Dwellings by type and by service",
        tables.dwelling_type.column("total"),
        tables.services.column("dwellings"),
    )
    adults = tables.literacy.column("total")
    same("Ages 15 and over in literacy and labor", adults, tables.labor.column("all:total"))

    worst = 0.0
    for area in ("all", *AREAS):
        rate, inside, everyone = (
            tables.labor.column(f"{area}:{item}") for item in ("rate", "in", "total")
        )
        for code, printed in rate.items():
            if everyone[code]:
                share = 100 * (inside[code] or 0) / (everyone[code] or 1)
                worst = max(worst, abs(share - (printed or 0)))
    report.check(
        "Labor force: largest gap between the computed and the printed rate, in points",
        computed=round(worst, 6),
        published=0,
        ok=worst < 1e-6,
    )


def check_migration_rates(
    tables: Tables, published: Mapping[str, Sequence[Value]], report: Report
) -> None:
    columns = tables.migration.columns
    worst = 0.0
    for code, rates in published.items():
        row = dict(zip(columns, tables.migration.departments[code], strict=True))
        residents = (row["residents_2017"] or 0, row["residents_2022"] or 0)
        for printed, item in zip(rates, ("in", "out"), strict=True):
            worst = max(worst, abs(migration_rate(row[item] or 0, *residents) - (printed or 0)))
    report.equal("Migration: departments with published rates", len(published), 18)
    report.check(
        "Migration: largest gap between computed and published department rates, per 1,000",
        computed=round(worst, 6),
        published=0,
        ok=worst < 1e-6,
    )


def share(part: Value, whole: Value, scale: float = 100) -> Value:
    """Rate in percent, or ``None`` where there is nobody to divide by."""
    if part is None or not whole:
        return None
    return rounded(scale * part / whole)


def shares(parts: Mapping[str, Value], wholes: Mapping[str, Value]) -> Series:
    return {code: share(parts[code], wholes[code]) for code in parts}


def published(values: Mapping[str, Value]) -> Series:
    return {code: None if value is None else rounded(value) for code, value in values.items()}


def detail(
    detail_id: str, label: str, values: Mapping[str, Value], unit: str = "people", decimals: int = 0
) -> dict[str, Any]:
    return {
        "id": detail_id,
        "label": label,
        "unit": unit,
        "decimals": decimals,
        "values": published(values),
    }


def rate_detail(detail_id: str, label: str, values: Mapping[str, Value]) -> dict[str, Any]:
    return detail(detail_id, label, values, "percent", 1)


def country(value: Value, **extra: Any) -> dict[str, Any] | None:
    return None if value is None else {"label": "Paraguay", "value": rounded(value), **extra}


def without(values: Mapping[str, Value], hidden: Collection[str]) -> Series:
    return {code: None if code in hidden else value for code, value in values.items()}


@dataclass(frozen=True)
class Question:
    """A census question some people did not answer. Rates divide by those who did."""

    subject: str
    people: str
    whole: str
    total: Series
    unknown: Series

    @property
    def answered(self) -> Series:
        return {code: (self.total[code] or 0) - (self.unknown[code] or 0) for code in self.total}

    def national(self, part: Series) -> Value:
        """Rate of the country. The districts add up to INE's national counts."""
        return share(sum_of(part), sum_of(self.answered))

    def details(self, part: dict[str, Any]) -> list[dict[str, Any]]:
        missing = shares(self.unknown, self.total)
        return [
            rate_detail("not-reported", f"{self.subject} not reported", missing),
            part,
            detail("reported", f"{self.subject} reported", self.answered),
            detail("population", self.whole, self.total),
        ]

    @property
    def flags(self) -> dict[str, Any]:
        missing = share(sum_of(self.unknown), sum_of(self.total)) or 0
        return {
            "reliability": {
                "detail": "not-reported",
                "limit": NOT_REPORTED_LIMIT,
                "label": (
                    f"{self.subject} not reported for over {NOT_REPORTED_LIMIT}% of "
                    f"{'the ' if self.people == 'age group' else ''}{self.people}"
                ),
            },
            "warning": (
                f"Leaves out the {missing:.1f}% of the country's {self.people} whose "
                f"{self.subject.lower()} was not reported."
            ),
        }

    @property
    def note(self) -> str:
        return (
            f"Where many people did not report {self.subject.lower()}, the rate describes only "
            "the others, who may differ."
        )


def sum_of(values: Mapping[str, Value]) -> float:
    return sum(value or 0 for value in values.values())


def small_bases(bases: Mapping[str, Value]) -> set[str]:
    return {code for code, base in bases.items() if base and base < MIN_BASE}


def small_attendance_groups(attendance: Table) -> dict[str, set[str]]:
    """Districts to hide in each age group.

    The base for ages 15 to 17 is the count aged 15 and over minus the count aged
    18 and over, and the attendance counts for all ages give the rest. So where 15
    to 17 is hidden, 18 and over is hidden too.
    """
    hidden = {
        group: small_bases(attendance_question(attendance, group).answered)
        for group in ATTENDANCE_GROUPS
    }
    if any(codes for group, codes in hidden.items() if group != "15-17"):
        raise SourceTableError("An age group without a rule for hiding it has a small base.")
    return {**hidden, "18-plus": hidden["15-17"]}


def small_disability_counts(cases: Series, population: Series) -> set[str]:
    return {
        code
        for code, count in cases.items()
        if 0 < (population[code] or 0) < MIN_BASE_SENSITIVE
        or 0 < (count or 0) < MIN_CASES_SENSITIVE
    }


# Column prefix in the attendance table -> ages.
ATTENDANCE_GROUPS = {
    "6-14": "ages 6 to 14",
    "15-17": "ages 15 to 17",
    "18-plus": "ages 18 and over",
    "all": "ages 6 and over",
}


def attendance_question(attendance: Table, group: str) -> Question:
    return Question(
        "Attendance",
        "age group",
        "Whole age group",
        attendance.column(f"{group}:total"),
        attendance.column(f"{group}:unknown"),
    )


class IndicatorList:
    """Collect indicators, filling the fields every district indicator shares."""

    def __init__(self, sources: Mapping[str, Mapping[str, str]]) -> None:
        self.sources = sources
        self.items: list[dict[str, Any]] = []

    def add(
        self,
        indicator_id: str,
        label: str,
        description: str,
        values: Mapping[str, Value],
        *,
        theme: str,
        source: tuple[str, str],
        unit: str = "percent",
        decimals: int = 1,
        reason: str = "not_applicable",
        reasons: Mapping[str, str] | None = None,
        breaks: list[float | int] | None = None,
        break_decimals: int | None = None,
        hidden: Collection[str] = (),
        **extra: Any,
    ) -> None:
        """Null values get ``reason`` unless ``reasons`` names another one.

        Areas in ``hidden`` lose their value and every detail. The reference is
        rounded then, because an exact total minus the visible counts would give
        the hidden ones.
        """
        workbook, table = source
        series = published(without(values, hidden))
        if hidden:
            reasons = {**(reasons or {}), **dict.fromkeys(hidden, SMALL_COUNT)}
            extra["details"] = [
                {**item, "values": without(item["values"], hidden)} for item in extra["details"]
            ]
            if extra.get("reference"):
                value = rounded(extra["reference"]["value"], decimals)
                extra["reference"] = {**extra["reference"], "value": value}
        places = min(decimals, 1) if break_decimals is None else break_decimals
        self.items.append(
            build_indicator(
                indicator_id=indicator_id,
                label=label,
                description=description,
                theme=theme,
                geography=GEOGRAPHY,
                unit=unit,
                decimals=decimals,
                source={**self.sources[workbook], "table": table},
                values=series,
                missing={
                    code: (reasons or {}).get(code, reason)
                    for code, value in series.items()
                    if value is None
                },
                breaks=breaks or quantile_breaks(series.values(), decimals=places),
                **{"year": CENSUS_YEAR, "basis": "census", **extra},
            )
        )


def add_population(out: IndicatorList, tables: Tables) -> None:
    by_area, by_sex, ages = tables.population, tables.by_sex, tables.ages
    total = by_area.column("total")
    men, women = by_sex.column("men"), by_sex.column("women")
    sexes = [detail("men", "Men", men), detail("women", "Women", women)]
    residents = detail("residents", "Residents", total)
    by_sex_source = ("population", "Cuadros 1.1 to 1.18")
    out.add(
        "population-total",
        "Residents",
        "People counted in the census, all ages.",
        total,
        theme="population",
        source=("population", "Cuadro A1"),
        unit="people",
        decimals=0,
        break_decimals=-3,
        reference=country(by_area.total("total")),
        details=[
            *sexes,
            detail("urban", "Urban", by_area.column("urban")),
            detail("rural", "Rural", by_area.column("rural")),
        ],
        notes=["A count, not a density: large districts can hold more people."],
    )
    out.add(
        "median-age",
        "Median age",
        "Age that splits the residents into two halves of equal size.",
        by_sex.column("median_age"),
        theme="population",
        source=by_sex_source,
        unit="years",
        decimals=0,
        reference=country(by_sex.total("median_age")),
        details=[residents, *sexes],
    )
    out.add(
        "sex-ratio",
        "Men per 100 women",
        "Number of male residents for every 100 female residents.",
        shares(men, women),
        theme="population",
        source=by_sex_source,
        unit="men_per_100_women",
        break_decimals=0,
        reference=country(share(by_sex.total("men"), by_sex.total("women"))),
        details=sexes,
    )
    out.add(
        "population-urban-share",
        "Urban population",
        "Residents of urban areas, as a share of all residents.",
        shares(by_area.column("urban"), total),
        theme="population",
        source=("population", "Cuadro A1"),
        break_decimals=0,
        reference=country(share(by_area.total("urban"), by_area.total("total"))),
        details=[
            detail("urban", "Urban", by_area.column("urban")),
            detail("rural", "Rural", by_area.column("rural")),
        ],
    )

    for group, name, who in (
        ("0-14", "Ages 0 to 14", "aged 0 to 14"),
        ("15-64", "Ages 15 to 64", "aged 15 to 64"),
        ("65-plus", "Ages 65 and over", "aged 65 and over"),
    ):
        rates = {
            area: shares(ages.column(f"{group}:{area}"), ages.column(f"all:{area}"))
            for area in ("total", *AREAS)
        }
        breaks = quantile_breaks(rates["total"].values())
        source = ("population", "Cuadros A3 to A20")
        out.add(
            f"age-{group}-share",
            name,
            f"Residents {who}, as a share of all residents.",
            rates["total"],
            theme="population",
            group="Age groups",
            source=source,
            breaks=breaks,
            reference=country(share(ages.total(f"{group}:total"), ages.total("all:total"))),
            details=[
                detail("people", name, ages.column(f"{group}:total")),
                rate_detail("urban", "Urban areas", rates["urban"]),
                rate_detail("rural", "Rural areas", rates["rural"]),
            ],
        )
        if group == "15-64":
            continue
        for area in AREAS:
            out.add(
                f"age-{group}-share-{area}",
                f"{name}, {area} areas",
                f"Residents of {area} areas {who}, as a share of all residents of {area} areas.",
                rates[area],
                theme="population",
                group="Age groups, urban and rural",
                source=source,
                breaks=breaks,
                reference=country(share(ages.total(f"{group}:{area}"), ages.total(f"all:{area}"))),
                details=[
                    detail("people", name, ages.column(f"{group}:{area}")),
                    detail("residents", f"Residents, {area} areas", ages.column(f"all:{area}")),
                    rate_detail("total", "Whole district", rates["total"]),
                ],
                notes=[
                    f"No data where the census counted no residents in {area} areas.",
                    "Same classes as the map of the whole district.",
                ],
            )


def add_projections(out: IndicatorList, tables: Tables) -> None:
    table = tables.projections
    by_year = {year: table.column(str(year)) for year in PROJECTION_YEARS}
    first, last = PROJECTION_YEARS[0], PROJECTION_YEARS[-1]
    shared: dict[str, Any] = {
        "theme": "population",
        "group": "Projections (2025 revision)",
        "basis": "projection",
        "source": ("projections", "Cuadro 1"),
    }
    not_census = (
        "Projection, not a census count. INE's estimate in this series "
        f"for mid-2022 is {table.total('2022'):,.0f} residents, and the 2022 census counted "
        f"{tables.population.total('total'):,.0f}. Do not subtract one from the other."
    )
    details = {
        year: detail(f"projection-{year}", f"Projection for {year}", values)
        for year, values in by_year.items()
    }
    breaks = quantile_breaks(by_year[first].values(), decimals=-3)
    for year, values in by_year.items():
        out.add(
            f"population-projection-{year}",
            f"Projected residents, {year}",
            f"Residents INE projects for the middle of {year}, all ages.",
            values,
            unit="people",
            decimals=0,
            year=year,
            breaks=breaks,
            reference=country(table.total(str(year))),
            details=[item for other, item in details.items() if other != year],
            notes=[not_census, "All projection years use the same classes."],
            **shared,
        )

    def change(start: Value, end: Value) -> Value:
        return share((end or 0) - (start or 0), start)

    out.add(
        f"population-projection-change-{first}-{last}",
        f"Projected change in residents, {first} to {last}",
        f"Difference between the projections for {last} and {first}, as a share of {first}.",
        {code: change(by_year[first][code], by_year[last][code]) for code in by_year[first]},
        year=last,
        reference=country(change(table.total(str(first)), table.total(str(last)))),
        details=[details[first], details[last]],
        notes=[
            not_census,
            "Below zero means that INE projects fewer residents.",
            ZERO_CLASS_NOTE,
        ],
        **shared,
    )


def add_housing(out: IndicatorList, tables: Tables) -> None:
    heads, services = tables.heads, tables.services
    dwellings = services.column("dwellings")
    out.add(
        "female-headed-households",
        "Households headed by women",
        "Households whose head is a woman, as a share of all private households.",
        shares(heads.column("women"), heads.column("total")),
        theme="households",
        source=("housing", "Cuadros 2.3 to 19.3"),
        reference=country(share(heads.total("women"), heads.total("total"))),
        details=[
            detail("women", "Headed by women", heads.column("women"), "households"),
            detail("households", "Households", heads.column("total"), "households"),
        ],
    )
    out.add(
        "people-per-dwelling",
        "People per dwelling",
        "Average number of people in each occupied private dwelling.",
        services.column("people_per_dwelling"),
        theme="households",
        source=("housing", "Cuadros 2.2 to 19.2"),
        unit="people_per_dwelling",
        details=[detail("dwellings", "Occupied dwellings", dwellings, "dwellings")],
    )

    def add_dwelling_share(
        indicator_id: str,
        label: str,
        meaning: str,
        table: Table,
        column: str,
        *,
        group: str,
        cuadro: int,
        notes: Iterable[str] = (),
        breaks: list[float | int] | None = None,
    ) -> None:
        nationwide = table.national[table.columns.index(column)] if table.national else None
        out.add(
            indicator_id,
            label,
            f"Occupied private dwellings {meaning}, as a share of all occupied private dwellings.",
            shares(table.column(column), dwellings),
            theme="housing",
            group=group,
            source=("housing", f"Cuadros 2.{cuadro} to 19.{cuadro}"),
            reference=country(share(nationwide, services.total("dwellings"))),
            details=[
                detail("count", label, table.column(column), "dwellings"),
                detail("dwellings", "Occupied dwellings", dwellings, "dwellings"),
            ],
            notes=notes,
            breaks=breaks,
        )

    for column, slug, label, meaning, note in (
        (
            "water",
            "piped-water",
            "Piped water",
            "with running water from a network",
            "Counts water from ESSAP, SENASA, and community or private networks.",
        ),
        (
            "sanitation",
            "sanitation",
            "Sanitation",
            "with a sewer connection or a cesspit",
            (
                "INE counts the public sewer and cesspits, with or without a septic chamber. "
                "It is not the share connected to a sewer."
            ),
        ),
        (
            "waste",
            "waste-collection",
            "Waste collection",
            "with garbage collection",
            "Counts public and private collection.",
        ),
        ("electricity", "electricity", "Electricity", "with electricity", None),
    ):
        add_dwelling_share(
            f"dwellings-{slug}",
            label,
            meaning,
            services,
            column,
            group="Basic services",
            cuadro=2,
            notes=[note] if note else [],
        )
    for column, slug, label, meaning in (
        ("internet", "internet", "Internet connection", "with an internet connection"),
        ("computer", "computer", "Computer", "with a desktop or laptop computer"),
        ("tablet", "tablet", "Tablet", "with a tablet or similar device"),
        ("smartphone", "smartphone", "Smartphone", "with a touchscreen mobile phone"),
        ("flat_tv", "flat-screen-tv", "Flat-screen TV", "with a flat-screen television"),
    ):
        add_dwelling_share(
            f"dwellings-{slug}",
            label,
            meaning,
            tables.technology,
            column,
            group="Technology",
            cuadro=4,
        )
    for column, slug, label, meaning in (
        ("car", "car", "Car or truck", "with a car, pickup, or truck"),
        ("motorcycle", "motorcycle", "Motorcycle", "with a motorcycle"),
        ("air_conditioner", "air-conditioner", "Air conditioner", "with an air conditioner"),
        ("washing_machine", "washing-machine", "Washing machine", "with an automatic washer"),
        ("dryer", "dryer", "Clothes dryer", "with a clothes dryer"),
        ("electric_shower", "electric-shower", "Electric shower", "with an electric shower"),
        ("water_heater", "water-heater", "Water heater", "with a tank water heater"),
        ("microwave", "microwave", "Microwave oven", "with a microwave oven"),
    ):
        add_dwelling_share(
            f"dwellings-{slug}",
            label,
            meaning,
            tables.goods,
            column,
            group="Vehicles and appliances",
            cuadro=5,
        )
    for column, slug, label, meaning in (
        ("house", "house", "Houses", "that are houses"),
        ("rancho", "rancho", "Ranchos", "that INE classifies as ranchos"),
        ("apartment", "apartment", "Apartments", "that are apartments"),
        (
            "rented_room",
            "rented-room",
            "Rented rooms",
            "that are rented rooms in a shared building",
        ),
        ("improvised", "improvised", "Improvised dwellings", "that are improvised"),
    ):
        add_dwelling_share(
            f"dwelling-type-{slug}",
            label,
            meaning,
            tables.dwelling_type,
            column,
            group="Dwelling type",
            cuadro=1,
            # Most districts have almost no apartments, so quantiles collapse.
            breaks=[0.1, 0.5, 1, 3] if column == "apartment" else None,
        )


def add_education(out: IndicatorList, tables: Tables) -> None:
    attendance = tables.attendance
    source = ("education-annex", "Cuadros A04 to A21")
    hidden = small_attendance_groups(attendance)
    hidden_notes = {
        "15-17": f"Hidden where fewer than {MIN_BASE} people answered.",
        "18-plus": (
            "Hidden in the districts where ages 15 to 17 is hidden for small numbers. "
            "Otherwise those could be worked out by subtraction."
        ),
    }
    for column, ages in ATTENDANCE_GROUPS.items():
        question = attendance_question(attendance, column)
        attending = attendance.column(f"{column}:attending")
        out.add(
            f"school-attendance-{'6-plus' if column == 'all' else column}",
            f"School attendance, {ages}",
            f"Residents {ages.replace('ages', 'aged')} who attend a formal school or "
            "university, as a share of those whose attendance was reported.",
            shares(attending, question.answered),
            theme="education",
            group="School attendance",
            source=source,
            reference=country(question.national(attending)),
            details=question.details(detail("attending", "Attending", attending)),
            notes=[question.note, *([hidden_notes[column]] if hidden[column] else [])],
            hidden=hidden[column],
            **question.flags,
        )
    unknown, total = attendance.column("all:unknown"), attendance.column("all:total")
    out.add(
        "school-attendance-not-reported",
        "Attendance not reported, ages 6 and over",
        "Residents aged 6 and over whose school attendance was not reported.",
        shares(unknown, total),
        theme="education",
        group="Data quality",
        source=source,
        reference=country(share(attendance.total("all:unknown"), attendance.total("all:total"))),
        details=[
            detail("not-reported", "Not reported", unknown),
            detail("population", "Aged 6 and over", total),
        ],
    )

    levels = tables.education
    question = Question(
        "Education level",
        "age group",
        "Whole age group",
        levels.column("total"),
        levels.column("unknown"),
    )
    for column, slug, label, meaning in (
        ("none", "none", "No schooling", "with no level of education"),
        (
            "primary_1_2",
            "primary-cycles-1-2",
            "Primary, 1st and 2nd cycle",
            "whose education level is the 1st or 2nd cycle of primary (grades 1 to 6)",
        ),
        (
            "primary_3",
            "primary-cycle-3",
            "Primary, 3rd cycle",
            "whose education level is the 3rd cycle of primary (grades 7 to 9)",
        ),
        ("secondary", "secondary", "Secondary", "whose education level is secondary"),
        (
            "tertiary",
            "tertiary",
            "Tertiary",
            "whose education level is tertiary, at a university or elsewhere",
        ),
    ):
        out.add(
            f"education-level-{slug}",
            f"Education level: {label}",
            f"Residents aged 5 and over {meaning}, as a share of those whose level was reported.",
            shares(levels.column(column), question.answered),
            theme="education",
            group="Education level, ages 5 and over",
            source=("education", "Cuadros 3 to 20.2"),
            reference=country(question.national(levels.column(column))),
            details=question.details(detail("people", label, levels.column(column))),
            notes=[
                question.note,
                (
                    "Includes children and young people still in school, so districts with many "
                    "children show lower levels."
                ),
            ],
            **question.flags,
        )

    literacy = tables.literacy
    illiterate = literacy.column("illiterate")
    question = Question(
        "Literacy",
        "age group",
        "Whole age group",
        literacy.column("total"),
        literacy.column("unknown"),
    )
    source = ("education", "Cuadros 3.2 to 20.3")
    out.add(
        "illiteracy-rate",
        "Illiteracy, ages 15 and over",
        "Residents aged 15 and over who cannot read and write, as a share of those whose "
        "literacy was reported.",
        shares(illiterate, question.answered),
        theme="education",
        group="Literacy and years of schooling",
        source=source,
        reference=country(question.national(illiterate)),
        details=question.details(detail("illiterate", "Cannot read and write", illiterate)),
        notes=[
            question.note,
            (
                "This is INE's count of people who cannot read and write. INE also publishes a "
                "different measure, adults who did not complete the second grade."
            ),
        ],
        **question.flags,
    )
    out.add(
        "average-years-of-schooling",
        "Average years of schooling",
        "Average years of schooling of residents aged 15 and over.",
        literacy.column("years"),
        theme="education",
        group="Literacy and years of schooling",
        source=source,
        unit="years",
        reference=country(literacy.total("years")),
        details=[
            detail("men", "Men", literacy.column("years_men"), "years", 1),
            detail("women", "Women", literacy.column("years_women"), "years", 1),
        ],
    )


def add_labor(out: IndicatorList, tables: Tables) -> None:
    labor = tables.labor
    rates = {
        area: shares(labor.column(f"{area}:in"), labor.column(f"{area}:total"))
        for area in ("all", *AREAS)
    }
    breaks = quantile_breaks(rates["all"].values())
    survey_note = (
        "Census figure. Do not compare it with the rates of the household survey (EPHC), "
        "a different source."
    )
    unknown_note = "The denominator includes people whose activity was not reported, as INE does."
    for area in ("all", *AREAS):
        suffix, where = ("", "") if area == "all" else (f"-{area}", f" of {area} areas")
        counts = [
            detail("in", "In the labor force", labor.column(f"{area}:in")),
            detail("population", "Aged 15 and over", labor.column(f"{area}:total")),
            rate_detail(
                "not-reported",
                "Activity not reported",
                shares(labor.column(f"{area}:unknown"), labor.column(f"{area}:total")),
            ),
        ]
        others = (
            [
                rate_detail("urban", "Urban areas", rates["urban"]),
                rate_detail("rural", "Rural areas", rates["rural"]),
            ]
            if area == "all"
            else [rate_detail("total", "Whole district", rates["all"])]
        )
        area_notes = (
            []
            if area == "all"
            else [
                f"No data where the census counted no residents aged 15 and over in {area} areas.",
                "Same classes as the map of the whole district.",
            ]
        )
        out.add(
            f"labor-force-participation-rate{suffix}",
            "Labor force participation" + ("" if area == "all" else f", {area} areas"),
            f"Residents{where} aged 15 and over who work or look for work, as a share of all "
            f"residents{where} of that age.",
            rates[area],
            theme="employment",
            group="Labor force, 2022 census",
            source=("labor", "Cuadros 4.1 to 21.1"),
            breaks=breaks,
            reference=country(share(labor.total(f"{area}:in"), labor.total(f"{area}:total"))),
            details=[*counts, *others],
            notes=[survey_note, unknown_note, *area_notes],
        )


def add_migration(out: IndicatorList, tables: Tables) -> None:
    births = tables.birthplace
    question = Question(
        "Birthplace",
        "residents",
        "Residents in the table",
        births.column("total"),
        births.column("unknown"),
    )
    residents = tables.population.column("total")
    gaps = {
        code: 100 * ((question.total[code] or 0) / (residents[code] or 1) - 1)
        for code in question.total
    }
    for column, slug, label, meaning in (
        ("here", "born-in-district", "Born in this district", "born in the district"),
        (
            "elsewhere",
            "born-in-another-district",
            "Born in another district",
            "born in another district of Paraguay",
        ),
        ("abroad", "born-abroad", "Born abroad", "born in another country"),
    ):
        out.add(
            slug,
            label,
            f"Residents {meaning}, as a share of those whose birthplace was reported.",
            shares(births.column(column), question.answered),
            theme="migration",
            group="Place of birth",
            source=("migration", "Cuadros 7.1 to 24.1"),
            details=question.details(detail("people", label, births.column(column))),
            notes=[
                question.note,
                (
                    "The totals of INE's birthplace table differ from the census population: from "
                    f"{-min(gaps.values()):.1f}% lower to {max(gaps.values()):.1f}% higher, "
                    "depending on the district."
                ),
            ],
            **question.flags,
        )

    moves = tables.migration
    residents_2017 = moves.column("residents_2017")
    residents_2022 = moves.column("residents_2022")

    def per_thousand(column: str) -> Series:
        return {
            code: migration_rate(value or 0, residents_2017[code] or 0, residents_2022[code] or 0)
            for code, value in moves.column(column).items()
        }

    counts = {
        "in": detail("arrivals", "Arrivals", moves.column("in")),
        "out": detail("departures", "Departures", moves.column("out")),
        "net": detail("net", "Net migration", moves.column("net")),
    }
    average = (
        "per 1,000 residents aged 5 and over. The denominator is the average of the residents in "
        "2017 and 2022."
    )
    everyone = tables.education.total("total") or 0
    left_out = everyone - (moves.total("residents_2022") or 0)
    coverage_note = (
        f"Leaves out {left_out:,.0f} of the country's {everyone:,.0f} residents aged 5 and over "
        f"({100 * left_out / everyone:.1f}%), who lived abroad in 2017 or whose residence was not "
        "reported."
    )
    departures_note = {
        EXTREME_DEPARTURES: (
            f"INE counts {moves.column('out')[EXTREME_DEPARTURES]:,.0f} departures from this "
            f"district, against {residents_2017[EXTREME_DEPARTURES]:,.0f} residents in 2017. No "
            "other district comes close. We show the figure as INE prints it."
        )
    }
    for column, slug, label, meaning, national in (
        (
            "in",
            "migration-arrivals",
            "Arrivals from other departments, 2017 to 2022",
            "People who lived in another department in 2017 and in this district in 2022",
            True,
        ),
        (
            "out",
            "migration-departures",
            "Departures to other departments, 2017 to 2022",
            "People who lived in this district in 2017 and in another department in 2022",
            True,
        ),
        (
            "net",
            "migration-net",
            "Net migration between departments, 2017 to 2022",
            "Arrivals minus departures",
            False,
        ),
    ):
        reference = (
            country(
                migration_rate(
                    moves.total(column),
                    moves.total("residents_2017"),
                    moves.total("residents_2022"),
                )
            )
            if national
            else None
        )
        out.add(
            slug,
            label,
            f"{meaning}, {average}",
            per_thousand(column),
            theme="migration",
            group="Migration between departments",
            source=("migration", "Cuadros 7.2 to 24.2"),
            unit="per_thousand",
            reference=reference,
            details=list(counts.values()),
            notes=[
                (
                    "Counts only moves between departments. Moves between districts of the same "
                    "department and moves abroad are not included."
                ),
                coverage_note,
                *(
                    ["Below zero means that more people left than arrived.", ZERO_CLASS_NOTE]
                    if column == "net"
                    else []
                ),
            ],
            area_notes=None if column == "in" else departures_note,
        )


def add_disability(out: IndicatorList, tables: Tables) -> None:
    disability = tables.disability
    population = tables.education.column("total")
    for column, label, meaning in (
        ("any", "Any disability", "move, see, hear, or care for themselves"),
        ("motor", "Motor disability", "move"),
        ("visual", "Visual disability", "see"),
        ("hearing", "Hearing disability", "hear"),
        ("self-care", "Self-care disability", "care for themselves"),
    ):
        notes = [
            (
                "The denominator is residents aged 5 and over (education workbook, Cuadros 3 to "
                "20.2). The Asunción neighborhood maps divide by residents of all ages, so their "
                "rates are lower and not comparable."
            )
        ]
        if column != "any":
            notes.append("One person can have more than one type of disability.")
        hidden = small_disability_counts(disability.column(column), population)
        if hidden:
            notes.append(
                f"Hidden where there are 1 to {MIN_CASES_SENSITIVE - 1} cases, or fewer than "
                f"{MIN_BASE_SENSITIVE} residents of that age."
            )
        nationwide = (
            disability.national[disability.columns.index(column)] if disability.national else None
        )
        out.add(
            f"disability-{column}-5-plus",
            f"{label}, ages 5 and over",
            f"Residents aged 5 and over who cannot {meaning}, or do so with great difficulty, "
            "as a share of all residents of that age.",
            shares(disability.column(column), population),
            theme="disability",
            source=("disability", "Cuadros 2 to 36"),
            reference=country(share(nationwide, tables.education.total("total"))),
            details=[
                detail("people", label, disability.column(column)),
                detail("population", "Aged 5 and over", population),
            ],
            notes=notes,
            hidden=hidden,
        )


def add_basic_needs(out: IndicatorList, tables: Tables) -> None:
    needs = tables.basic_needs
    households = detail("households", "Households", needs.column("households"), "households")
    parts = (
        ("housing-quality", "Housing quality", "in dwelling quality"),
        ("sanitation", "Sanitation", "in sanitation"),
        ("education", "Access to education", "in access to education"),
        ("subsistence", "Capacity to subsist", "in capacity to subsist"),
    )
    shared: dict[str, Any] = {
        "theme": "income-poverty",
        "group": "Unsatisfied basic needs (NBI)",
        "source": ("nbi", "Cuadro 1"),
    }
    out.add(
        "nbi-any",
        "At least one unsatisfied basic need",
        "Households with one or more unsatisfied basic needs, as a share of all households.",
        needs.column("any"),
        reference=country(needs.total("any")),
        details=[
            households,
            *(rate_detail(column, label, needs.column(column)) for column, label, _m in parts),
        ],
        notes=["A household can lack more than one need, so the parts add up to more."],
        **shared,
    )
    for column, label, meaning in parts:
        out.add(
            f"nbi-{column}",
            f"Unsatisfied need: {label}",
            f"Households with an unsatisfied basic need {meaning}, as a share of all households.",
            needs.column(column),
            reference=country(needs.total(column)),
            details=[
                households,
                rate_detail("any", "At least one unsatisfied need", needs.column("any")),
            ],
            notes=[UNKNOWN_TREATMENT_NOTE] if column == "housing-quality" else [],
            **shared,
        )


def add_monetary_poverty(out: IndicatorList, tables: Tables) -> None:
    rate, low, high = (tables.poverty.column(item) for item in ("rate", "low", "high"))
    synthetic = {code: 1 if code[:2] in SYNTHETIC_DEPARTMENTS else 0 for code in rate}
    out.add(
        "monetary-poverty-rate",
        "Monetary poverty rate",
        "Estimated share of residents whose household income is below the poverty line.",
        rate,
        theme="income-poverty",
        group="Monetary poverty",
        source=("poverty", "Cuadro 1"),
        decimals=2,
        basis="model_estimate",
        breaks=POVERTY_BREAKS,
        intervals={code: [rounded(low[code] or 0), rounded(high[code] or 0)] for code in rate},
        interval_label="Confidence limits",
        details=[detail("synthetic", "Synthetic estimate (1 = yes, 0 = no)", synthetic, "index")],
        # INE publishes no coefficient of variation here, only this distinction.
        reliability={
            "detail": "synthetic",
            "limit": 0,
            "label": "Synthetic estimate, no survey sample",
        },
        warning=(
            "Boquerón and Alto Paraguay: rates come from the model alone, because the survey did "
            "not cover them. Read them with caution."
        ),
        notes=[
            (
                "Estimate, not a count. INE models it from the 2022 census and the 2023 household "
                "survey (EPHC). Classes are the ranges INE publishes."
            ),
            (
                "INE calls the rates of all eight districts of Boquerón and Alto Paraguay "
                "synthetic. It publishes no coefficient of variation for any district."
            ),
            "Compare the confidence limits before ranking districts.",
            "Excludes the indigenous population.",
        ],
    )


def add_multidimensional_poverty(out: IndicatorList, tables: Tables) -> None:
    ipm = tables.ipm

    def column(name: str) -> Series:
        return {**ipm.column(name), CAPITAL: None}

    rates = {area: column(f"H:{area}") for area in ("all", *AREAS)}
    intensity, index = column("A:all"), column("M:all")
    incidence_with_capital = {**rates["all"], CAPITAL: CITY_IPM_INCIDENCE}
    capital_missing = {CAPITAL: "not_published"}
    ipm_notes = [
        IPM_COVERAGE,
        "Census measure. It is not comparable with the yearly IPM from the household survey.",
    ]
    capital_note = "INE's district tables have no row for Asunción."
    shared: dict[str, Any] = {
        "theme": "income-poverty",
        "group": "Multidimensional poverty (IPM)",
        "reasons": capital_missing,
    }
    incidence_detail = detail(
        "incidence", "Multidimensional poverty rate (H)", incidence_with_capital, "percent", 1
    )
    intensity_detail = rate_detail("intensity", "Average intensity (A)", intensity)
    index_detail = rate_detail("index", "IPM (H × A)", index)
    breaks = quantile_breaks(incidence_with_capital.values())
    meaning = "whose household is deprived in at least 26% of the weighted census indicators"
    out.add(
        "ipm-incidence",
        "Multidimensional poverty rate (H)",
        f"Share of the people covered by INE's IPM {meaning}.",
        incidence_with_capital,
        source=("ipm", "Cuadro 1"),
        breaks=breaks,
        details=[
            rate_detail("urban", "Urban areas", rates["urban"]),
            rate_detail("rural", "Rural areas", rates["rural"]),
            intensity_detail,
            index_detail,
        ],
        notes=[
            *ipm_notes,
            (
                f"{capital_note} Its {CITY_IPM_INCIDENCE}% "
                "is the rounded figure in INE's methodology report (Tabla 3), for the same measure."
            ),
        ],
        **shared,
    )
    for number, area in enumerate(AREAS):
        no_area = any(rate is None for code, rate in rates[area].items() if code != CAPITAL)
        out.add(
            f"ipm-incidence-{area}",
            f"Multidimensional poverty rate (H), {area} areas",
            f"Share of the people covered by INE's IPM in {area} areas {meaning}.",
            rates[area],
            source=("ipm", "Cuadro 1"),
            breaks=breaks,
            details=[
                incidence_detail,
                rate_detail(
                    AREAS[1 - number],
                    f"{AREAS[1 - number].title()} areas",
                    rates[AREAS[1 - number]],
                ),
            ],
            notes=[
                *ipm_notes,
                capital_note,
                *(
                    [
                        f"No data where INE prints no {area} rate because the district has no "
                        f"{area} area."
                    ]
                    if no_area
                    else []
                ),
                "Same classes as the map of the whole district.",
            ],
            **shared,
        )
    out.add(
        "ipm-intensity",
        "Intensity of multidimensional poverty (A)",
        "Average share of weighted deprivations among multidimensionally poor residents.",
        intensity,
        source=("ipm", "Cuadro 2"),
        details=[
            incidence_detail,
            rate_detail("urban", "Urban areas", column("A:urban")),
            rate_detail("rural", "Rural areas", column("A:rural")),
        ],
        notes=[
            *ipm_notes,
            capital_note,
            "Based on few residents where the poverty rate (H) is low.",
        ],
        **shared,
    )
    out.add(
        "ipm-index",
        "Multidimensional poverty index (IPM)",
        "Poverty rate (H) multiplied by its average intensity (A).",
        index,
        source=("ipm", "Cuadro 3"),
        details=[
            incidence_detail,
            intensity_detail,
            rate_detail("urban", "Urban areas", column("M:urban")),
            rate_detail("rural", "Rural areas", column("M:rural")),
        ],
        notes=[*ipm_notes, capital_note],
        **shared,
    )

    for item in DEPRIVATIONS:
        everyone: Series = {CAPITAL: None}
        poor: Series = {CAPITAL: None}
        for code, rows in tables.deprivations.items():
            everyone[code], poor[code] = rows[item.id]
        out.add(
            f"deprivation-{item.id}",
            item.label,
            f"Share of the people covered by INE's IPM who live in a household {item.description}.",
            everyone,
            theme="income-poverty",
            group=f"IPM deprivations: {item.dimension}",
            source=("ipm", "Cuadro 5"),
            reasons=capital_missing,
            details=[
                detail("also-poor", "Deprived and multidimensionally poor", poor, "percent", 2)
            ],
            notes=[
                (
                    "Counts everyone the IPM covers, whether or not they are multidimensionally "
                    f"poor. {IPM_COVERAGE}"
                ),
                capital_note,
                (
                    "INE misprints the rates of residents who are also poor in three districts. "
                    "Caapucú shows the rates printed under Acahay, which reproduce Caapucú's IPM. "
                    "Acahay and Nueva Londres show none."
                ),
                *item.notes,
                *([UNKNOWN_TREATMENT_NOTE] if item.id == "dwelling-materials" else []),
            ],
            area_notes={
                code: (
                    "INE misprints the share that is deprived and multidimensionally poor here, "
                    "so it is not shown."
                )
                for code, rate in poor.items()
                if rate is None and code != CAPITAL
            },
        )


def build_indicators(
    tables: Tables, sources: Mapping[str, Mapping[str, str]]
) -> list[dict[str, Any]]:
    out = IndicatorList(sources)
    steps: tuple[Callable[[IndicatorList, Tables], None], ...] = (
        add_population,
        add_projections,
        add_housing,
        add_education,
        add_labor,
        add_migration,
        add_disability,
        add_basic_needs,
        add_monetary_poverty,
        add_multidimensional_poverty,
    )
    for step in steps:
        step(out, tables)
    ids = [item["id"] for item in out.items]
    if len(set(ids)) != len(ids):
        raise SourceTableError("Two indicators share an id.")
    return out.items


def publishable_checks(checks: Iterable[Mapping[str, Any]], tables: Tables) -> list[dict[str, Any]]:
    """Leave out national totals that would give the sum of hidden counts."""
    table = tables.attendance
    withheld = {
        f"{table.name}: {column}, sum of departments and national total"
        for column in table.columns
        if small_attendance_groups(table)[column.split(":")[0]]
    }
    return [
        {**check, "computed": None, "published": None, "withheld": SMALL_COUNT}
        if check["check"] in withheld
        else dict(check)
        for check in checks
    ]


def source_corrections(labels: Mapping[str, str]) -> list[dict[str, str]]:
    result = []
    for code, origin in CENSORED_RATES_FROM.items():
        correction = "INE prints censored rates that do not reproduce this district's IPM. "
        correction += (
            "Left without data."
            if origin is None
            else f"Replaced with the rates printed under {origin} {labels[origin]}, which do."
        )
        result.append(
            {
                "code": code,
                "name": labels[code],
                "table": "Deprivation rates, Cuadro 5, censored rates",
                "correction": correction,
            }
        )
    return result


def list_index_in_manifest() -> None:
    """Add or update only the indicators layer. Other entries keep their order."""
    manifest = upsert_manifest_layer(
        manifest_path=OUT_MANIFEST,
        layer=MANIFEST_LAYER,
        updated_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    OUT_MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def export_indicators(*, download_dir: Path, allow_network: bool) -> dict[str, Any]:
    sources = fetch_workbooks(download_dir, allow_network=allow_network, workbooks=WORKBOOKS)
    retrieved = json.loads((download_dir / "sources.json").read_text(encoding="utf-8"))
    codes = DistrictCodes.load()
    codes.require_all(area_codes(GEOGRAPHY))
    report = Report()
    paths = {key: download_dir / workbook.filename for key, workbook in WORKBOOKS.items()}
    tables = read_tables(Reader(Workbooks(paths), codes, report), report)
    indicators = build_indicators(tables, sources)
    publish_indicators(REGION_ID, indicators)

    without_data = [
        {
            "code": code,
            "name": codes.labels[code],
            "indicator": indicator["id"],
            "reason": reason,
        }
        for indicator in indicators
        for code, reason in indicator["missing"].items()
    ]
    summary = {
        "geography": GEOGRAPHY,
        "areas": len(codes.labels),
        "indicators": [indicator["id"] for indicator in indicators],
        "sources": [
            {
                "url": sources[key]["url"],
                "retrieved": retrieved[workbook.filename]["retrieved"],
                "last_modified": sources[key]["last_modified"],
                "sha256": sources[key]["sha256"],
            }
            for key, workbook in WORKBOOKS.items()
        ],
        "districts_without_data": without_data,
        "synthetic_estimates": [
            code for code in sorted(codes.labels) if code[:2] in SYNTHETIC_DEPARTMENTS
        ],
        "source_corrections": source_corrections(codes.labels),
        "joins": report.joins,
        "checks": publishable_checks(report.checks, tables),
    }
    write_json(indicators_dir(REGION_ID) / "reports" / "ine-district-tables.json", summary)

    list_index_in_manifest()
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path(os.environ.get("PARAGUAY_INE_INDICATORS_DOWNLOAD_DIR", DEFAULT_DOWNLOAD_DIR)),
        help="Cache for the INE workbooks",
    )
    parser.add_argument("--offline", action="store_true", help="Use cached workbooks only")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = export_indicators(
        download_dir=args.download_dir.expanduser().resolve(),
        allow_network=not args.offline,
    )
    print(f"Published {len(summary['indicators'])} indicators for {summary['areas']} districts")
    print(f"  {len(summary['joins'])} tables joined, {len(summary['checks'])} checks passed")
    for join in summary["joins"]:
        if join["districts_without_row"]:
            print(f"  {join['table']}: no row for {join['districts_without_row']}")
    for item in summary["source_corrections"]:
        print(f"  {item['code']} {item['name']}: {item['correction']}")


if __name__ == "__main__":
    main()
