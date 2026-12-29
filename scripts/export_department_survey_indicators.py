#!/usr/bin/env python3
"""Export income, poverty, inequality, and labor indicators by department.

Reads tables INE already publishes from its household survey, the Encuesta
Permanente de Hogares Continua (EPHC). Nothing is estimated from microdata.

- monetary poverty with its precision measures, poverty gap, and severity
- main-job income, per-capita income, and income inequality
- informal employment outside agriculture
- labor force, employment, and unemployment rates (2019, the latest year INE
  publishes by department)

The 2022-2025 tables form one series that INE recalculated with the 2025
population revision, so its years can be compared. The 2017-2019 labor tables
use older weights and are never placed beside it.

The survey covers Asunción and 15 departments. Boquerón and Alto Paraguay are
outside the sample and stay null with the reason ``outside_sample``. The tables
print names, not codes: ``scripts/crosswalks/ephc_departments.json`` maps every
printed spelling to its official code and any other spelling stops the export.

Workbooks are cached under ``data/interim/ine-ephc/downloads/`` (gitignored).
Writes committed artifacts under ``public/data/paraguay/indicators/`` (see
``docs/INDICATOR_FORMAT.md``):

- ``values/department/<id>.json``
- ``index.json``
- ``reports/ine-department-survey-tables.json`` (join result and checks)

It also lists the index in ``public/data/paraguay/manifest.json`` and keeps the
other layers there.

Dependencies (install once)::

    uv pip install openpyxl xlrd requests

Reproduce::

    python scripts/export_department_survey_indicators.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from asuncion_manifest import upsert_manifest_layer  # noqa: E402
from export_asuncion_indicators import (  # noqa: E402
    MANIFEST_LAYER,
    Report,
    Rows,
    SourceTableError,
    Workbook,
    clean,
    number,
    require_headers,
    require_title,
)
from indicator_format import (  # noqa: E402
    area_codes,
    build_indicator,
    indicators_dir,
    publish_indicators,
    quantile_breaks,
    rounded,
    write_json,
)

DEFAULT_DOWNLOAD_DIR = ROOT / "data" / "interim" / "ine-ephc" / "downloads"
CROSSWALK_PATH = SCRIPTS_DIR / "crosswalks" / "ephc_departments.json"
OUT_MANIFEST = ROOT / "public" / "data" / "paraguay" / "manifest.json"

REGION_ID = "paraguay"
GEOGRAPHY = "paraguay-department"
YEARS = (2022, 2023, 2024, 2025)
YEAR = YEARS[-1]
EARLIER_YEARS = YEARS[-2::-1]
LABOR_YEARS = (2017, 2018, 2019)
LABOR_YEAR = LABOR_YEARS[-1]
SURVEY_AREAS = 16
SURVEY_NAME = "INE, Encuesta Permanente de Hogares Continua (EPHC)"
MANIFEST_LAYER_ORDER = ("population-departments", "population-districts", "indicators")

POVERTY_PAGE = "publicacion/4/pobreza"
INCOME_PAGE = "publicacion/5/ingresos"
POVERTY_REPORT = "publication-single.php?codec=308"
INFORMALITY_REPORT = "publication-single.php?codec=318"


def workbook(filename: str, path: str, publication_path: str) -> Workbook:
    return Workbook(filename, path, publication_path, SURVEY_NAME)


WORKBOOKS: dict[str, Workbook] = {
    "precision": workbook(
        "poverty-precision.xlsx",
        "assets/documento/308/Pobreza_Indicadores de precision en (porcentaje y absoluto), "
        "segun indicador de pobreza y dpto_EPHC 2025.xlsx",
        POVERTY_REPORT,
    ),
    "incidence": workbook(
        "poverty-incidence.xlsx",
        "assets/documento/29/Pobreza_Incidencia de pobreza extrema, pobreza no extrema, "
        "pobre y no pobre (absoluto y relativo), segun dpto y anho EPHC 2022-2025.xlsx",
        POVERTY_PAGE,
    ),
    "gap": workbook(
        "poverty-gap.xls",
        "assets/documento/29/Pobreza_brecha o intensidad de la pobreza total_dpto_EPHC_"
        "2022-2025.xls",
        POVERTY_PAGE,
    ),
    "severity": workbook(
        "poverty-severity.xls",
        "assets/documento/29/Pobreza_severidad de la pobreza total_dpto_EPHC 2022-2025.xls",
        POVERTY_PAGE,
    ),
    "national_poverty": workbook(
        "national-poverty.xlsx",
        "Publicaciones/Biblioteca/documento/308/Pobreza monetaria _EPHC_2025 "
        "Cuadros 1 al 6 y anexos 1 y 2_INE.xlsx",
        POVERTY_REPORT,
    ),
    "national_gap": workbook(
        "national-poverty-gap.xls",
        "assets/documento/11/Pobreza_brecha o intensidad de la pobreza total_py_EPHC "
        "2024_2025.xls",
        POVERTY_PAGE,
    ),
    "national_severity": workbook(
        "national-poverty-severity.xls",
        "assets/documento/11/Pobreza_severidad de la pobreza total_py_EPHC_2024_2025.xls",
        POVERTY_PAGE,
    ),
    "job_income": workbook(
        "main-job-income-by-sex.xls",
        "assets/documento/28/Ingresos_promedio de ingreso segun sexo_dpto_EPHC 2022_2025.xls",
        INCOME_PAGE,
    ),
    "real_job_income": workbook(
        "main-job-income-constant-prices.xls",
        "assets/documento/28/Ingresos_dpto_EPHC_ 2022_2025.xls",
        INCOME_PAGE,
    ),
    "capita_income": workbook(
        "per-capita-income-deciles.xls",
        "assets/documento/28/Ingresos_promedio y distribucion de los ingreso segun deciles_"
        "dpto_EPHC 2022_2025 .xls",
        INCOME_PAGE,
    ),
    "national_capita_income": workbook(
        "national-per-capita-income-deciles.xls",
        "assets/documento/27/Ingresos_promedio y distribución del ingreso según deciles_py_"
        "EPHC 2022_2025.xls",
        INCOME_PAGE,
    ),
    "inequality": workbook(
        "inequality.xls",
        "assets/documento/28/Ingresos_Indicadores de desigualdad de ingresos según "
        "departamento_dpto_EPHC_2022-2025.xls",
        INCOME_PAGE,
    ),
    "national_inequality": workbook(
        "national-inequality.xls",
        "assets/documento/27/Ingresos_Indicadores de desigualdad de ingresos por área de "
        "residencia_py_EPHC_2022-2025.xls",
        INCOME_PAGE,
    ),
    "informality": workbook(
        "informality.xls",
        "assets/documento/318/11_Empleo_ocupación informal según departamento_dpto_EPHC "
        "2022-2025.xls",
        INFORMALITY_REPORT,
    ),
    "national_informality": workbook(
        "informality-report-tables.xls",
        "Publicaciones/Biblioteca/documento/318/Informalidad 2022-2025.xls",
        INFORMALITY_REPORT,
    ),
    "labor": workbook(
        "labor-2017-2019.xls",
        "Publicaciones/Biblioteca/documento/44d4_PRINCIPALES RESULTADOS DEPARTAMENTAL EPHC "
        "2017-2019_1 AL 19.xls",
        "publication-single.php?codec=141",
    ),
    "national_labor": workbook(
        "national-quarterly-rates.xlsx",
        "assets/documento/344/1.Tasas.xlsx",
        "publication-single.php?codec=344",
    ),
}

SHEETS = {
    "precision": "Indicadores de precisión",
    "incidence": "Incidencia absoluta y relativa",
    "gap": "Brecha",
    "severity": "Severidad",
    "national_poverty": "ANEXO_1_CUADRO_1",
    "national_gap": "Brecha",
    "national_severity": "Severidad",
    "job_income": "Promedio de ingreso",
    "real_job_income": "Ingresos  2022 al 2025",
    "capita_income": "Ingresos por deciles",
    "national_capita_income": "Prom y dist del ingreso deciles",
    "inequality": "Gini Dpto",
    "national_inequality": "Gini país",
    "informality": "Ocupados informales",
    "national_informality": "Precisión",
    "labor": "Empleo (1)",
    "national_labor": "Tasas",
}


@dataclass(frozen=True)
class Sheet:
    rows: Rows
    # Zero-based cells INE prints in parentheses: fewer than 30 sample cases.
    small_sample: frozenset[tuple[int, int]] = frozenset()


Series = dict[str, dict[int, float]]
Joiner = Callable[[str, Sequence[str]], list[str]]


def value(cell: Any, where: str) -> float:
    result = number(cell)
    if result is None:
        raise SourceTableError(f"{where}: expected a number, found {cell!r}.")
    return result


def year_of(cell: Any) -> int | None:
    result = number(cell)
    return int(result) if result is not None and result.is_integer() else None


def is_note(name: str) -> bool:
    return name.startswith("Fuente")


def load_crosswalk(path: Path = CROSSWALK_PATH) -> tuple[dict[str, str], list[str]]:
    """Printed name -> department code, and the codes outside the sample."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    lookup: dict[str, str] = {}
    for item in payload["departments"]:
        for name in item["table_names"]:
            if lookup.setdefault(clean(name), item["code"]) != item["code"]:
                raise SourceTableError(f"Crosswalk name {name!r} has two codes.")
    return lookup, [item["code"] for item in payload["outside_sample"]]


def join_names(
    table: str, names: Sequence[str], crosswalk: Mapping[str, str], report: Report
) -> list[str]:
    """Return one code per printed name. Every surveyed department must appear once."""
    unknown = [name for name in names if name not in crosswalk]
    if unknown:
        raise SourceTableError(
            f"{table}: names missing from {CROSSWALK_PATH.name}: {unknown}. "
            "Review them and add the exact spelling to the right department."
        )
    joined = [crosswalk[name] for name in names]
    # INE prints departments in code order, which confirms each name match.
    if joined != sorted(set(crosswalk.values())):
        raise SourceTableError(f"{table}: departments are absent, repeated, or out of order.")
    report.joins.append({"table": table, "rows": len(names), "matched": len(joined)})
    return joined


def named_blocks(rows: Rows, first_row: int) -> list[tuple[str, list[tuple[int, Any]]]]:
    """Split a table into blocks that start with a name and no figure beside it.

    ``first_row`` is one-based. Each block keeps ``(zero-based row, row)`` pairs.
    """
    blocks: list[tuple[str, list[tuple[int, Any]]]] = []
    for index in range(first_row - 1, len(rows)):
        row = rows[index]
        name = clean(row[1])
        if is_note(name):
            return blocks
        if not name:
            continue
        if not clean(row[2]):
            blocks.append((name, []))
        elif blocks:
            blocks[-1][1].append((index, row))
        else:
            raise SourceTableError(f"Row {index + 1}: a figure appears before any name.")
    raise SourceTableError("The table has no closing source note.")


def plain_rows(rows: Rows, first_row: int) -> list[tuple[int, Any]]:
    """Rows with a name and figures, up to the source note."""
    body: list[tuple[int, Any]] = []
    for index in range(first_row - 1, len(rows)):
        name = clean(rows[index][1])
        if is_note(name):
            return body
        if name:
            body.append((index, rows[index]))
    raise SourceTableError("The table has no closing source note.")


def require_years(rows: Rows, row: int, columns: Mapping[int, int]) -> None:
    """Check that one-based ``row`` prints each year in its zero-based column."""
    for column, year in columns.items():
        if year_of(rows[row - 1][column]) != year:
            raise SourceTableError(
                f"Row {row}, column {column}: expected {year}, found {rows[row - 1][column]!r}."
            )


def yearly(row: Any, columns: Mapping[int, int], where: str) -> dict[int, float]:
    return {year: value(row[column], where) for column, year in columns.items()}


ONE_COLUMN_PER_YEAR = {2: 2022, 3: 2023, 4: 2024, 5: 2025}


@dataclass
class Incidence:
    """People and percent by code and year. ``small`` lists flagged extreme rates."""

    poor: Series
    poor_rate: Series
    extreme: Series
    extreme_rate: Series
    population: Series
    small: set[tuple[str, int]]


def parse_incidence(sheet: Sheet, join: Joiner) -> Incidence:
    rows = sheet.rows
    require_title(rows, "Incidencia de pobreza extrema, pobreza no extrema, pobre y no pobre")
    require_headers(
        rows,
        {
            (3, 2): "Pobreza extrema",
            (3, 4): "Pobreza no extrema",
            (3, 6): "Pobre1/",
            (3, 10): "Total",
            (4, 2): "Absoluto",
            (4, 3): "Relativo",
            (4, 6): "Absoluto",
            (4, 7): "Relativo",
        },
    )
    # Here the rows below each name start with a year.
    names: list[str] = []
    blocks: list[list[tuple[int, Any]]] = []
    for index, row in plain_rows(rows, 5):
        if year_of(row[1]) is None:
            names.append(clean(row[1]))
            blocks.append([])
        else:
            blocks[-1].append((index, row))
    result = Incidence({}, {}, {}, {}, {}, set())
    for code, block in zip(join("Poverty incidence", names), blocks, strict=True):
        if [year_of(row[1]) for _, row in block] != list(YEARS):
            raise SourceTableError(f"Poverty incidence, {code}: unexpected years.")
        for series in (
            result.poor,
            result.poor_rate,
            result.extreme,
            result.extreme_rate,
            result.population,
        ):
            series[code] = {}
        for (index, row), year in zip(block, YEARS, strict=True):
            where = f"Poverty incidence, {code}, {year}"
            extreme, not_extreme, poor, not_poor, total = (
                value(row[column], where) for column in (2, 4, 6, 8, 10)
            )
            if extreme + not_extreme != poor or poor + not_poor != total:
                raise SourceTableError(f"{where}: counts do not add up.")
            for part, column in ((extreme, 3), (poor, 7)):
                if abs(100 * part / total - value(row[column], where)) > 0.001:
                    raise SourceTableError(f"{where}: rate and counts differ.")
            result.poor[code][year] = poor
            result.poor_rate[code][year] = value(row[7], where)
            result.extreme[code][year] = extreme
            result.extreme_rate[code][year] = value(row[3], where)
            result.population[code][year] = total
            if (index, 7) in sheet.small_sample:
                raise SourceTableError(f"{where}: the total poverty rate is flagged.")
            if (index, 3) in sheet.small_sample:
                result.small.add((code, year))
    return result


@dataclass(frozen=True)
class Precision:
    estimate: float
    error: float
    variation: float
    low: float
    high: float


def parse_precision(sheet: Sheet, join: Joiner) -> dict[str, dict[str, Precision]]:
    """``{"total" | "extreme": {code: Precision}}`` for the rates in percent."""
    rows = sheet.rows
    require_title(rows, "Indicadores de precisión: Estimación, error muestral")
    require_headers(
        rows,
        {
            (3, 2): "Estimación",
            (3, 3): "Error muestral de la estimación",
            (3, 4): "Coeficiente de variación (%)",
            (3, 5): "Intervalo de confianza (95%)",
            (4, 5): "Límite inferior",
            (4, 6): "Límite superior",
        },
    )
    wanted = {f"Pobreza total {YEAR} (%)": "total", f"Pobreza extrema {YEAR} (%)": "extreme"}
    result: dict[str, dict[str, Precision]] = {}
    for title, block in named_blocks(rows, 5):
        key = wanted.get(title)
        if key is None:
            continue
        codes = join(f"Precision, {title}", [clean(row[1]) for _, row in block])
        result[key] = {
            code: Precision(*(value(row[c], f"{title}, {code}") for c in range(2, 7)))
            for code, (_, row) in zip(codes, block, strict=True)
        }
    if set(result) != set(wanted.values()):
        raise SourceTableError("Precision: a poverty table is missing.")
    return result


def parse_national_poverty(sheet: Sheet) -> dict[str, dict[int, Precision]]:
    rows = sheet.rows
    result: dict[str, dict[int, Precision]] = {"total": {}, "extreme": {}, "poor": {}}
    titles = {
        **{f"Pobreza Total {year} (%)": ("total", year) for year in YEARS},
        **{f"Pobreza Extrema {year} (%)": ("extreme", year) for year in YEARS},
        **{f"Pobreza Total {year} (Absoluto)": ("poor", year) for year in YEARS},
    }
    for index, row in enumerate(rows):
        found = titles.get(clean(row[1]))
        if found is None:
            continue
        below = rows[index + 1]
        if clean(below[1]) != "Total País1/":
            raise SourceTableError(f"{clean(row[1])}: the national row is missing.")
        key, year = found
        result[key][year] = Precision(
            *(value(below[column], clean(row[1])) for column in range(2, 7))
        )
    if any(set(series) != set(YEARS) for series in result.values()):
        raise SourceTableError("National poverty: a year is missing.")
    return result


def parse_yearly_table(sheet: Sheet, title: str, join: Joiner) -> Series:
    """One row per department and one column per year."""
    rows = sheet.rows
    require_title(rows, title)
    require_headers(rows, {(3, 1): "Departamento", (3, 2): "Año de la encuesta"})
    require_years(rows, 4, ONE_COLUMN_PER_YEAR)
    body = plain_rows(rows, 5)
    codes = join(title, [clean(row[1]) for _, row in body])
    return {
        code: yearly(row, ONE_COLUMN_PER_YEAR, f"{title}, {code}")
        for code, (_, row) in zip(codes, body, strict=True)
    }


def national_year_row(sheet: Sheet, title: str) -> dict[int, float]:
    """National figure by year from a table with 2024 and 2025 columns."""
    require_title(sheet.rows, title)
    columns: dict[int, int] = {}
    for row in sheet.rows:
        if not columns and year_of(row[2]) == 2024:
            columns = {2: 2024, 3: YEAR}
            if year_of(row[3]) != YEAR:
                raise SourceTableError(f"{title}: unexpected years.")
        elif columns and clean(row[1]) == "Total País1/":
            return yearly(row, columns, title)
    raise SourceTableError(f"{title}: the national row is missing.")


@dataclass
class JobIncome:
    """Thousands of PYG by group, area code (or ``national``), and year."""

    total: Series
    men: Series
    women: Series


def parse_job_income(sheet: Sheet, join: Joiner) -> JobIncome:
    rows = sheet.rows
    require_title(
        rows,
        "Promedio de ingreso mensual (en miles de guaraníes) en la ocupación principal de "
        "la población de 15 y más años",
    )
    require_years(rows, 5, ONE_COLUMN_PER_YEAR)
    (country, national), *areas = named_blocks(rows, 6)
    if country != "Total país":
        raise SourceTableError("Main-job income: the national block is missing.")
    codes = join("Main-job income by sex", [name for name, _ in areas])
    result = JobIncome({}, {}, {})
    for code, block in zip(
        ("national", *codes), (national, *(block for _, block in areas)), strict=True
    ):
        if [clean(row[1]) for _, row in block] != ["Total", "Hombre", "Mujer"]:
            raise SourceTableError(f"Main-job income, {code}: unexpected rows.")
        groups = (result.total, result.men, result.women)
        for series, (_, row) in zip(groups, block, strict=True):
            series[code] = yearly(row, ONE_COLUMN_PER_YEAR, f"Main-job income, {code}")
        for year in YEARS:
            low, high = sorted((result.men[code][year], result.women[code][year]))
            if not low <= result.total[code][year] <= high:
                raise SourceTableError(f"Main-job income, {code}, {year}: total out of range.")
    return result


def parse_real_job_income(sheet: Sheet, join: Joiner) -> Series:
    """Thousands of constant 2025 PYG."""
    rows = sheet.rows
    require_title(rows, "Principales indicadores de ingresos de la población de 10 y más años")
    require_years(rows, 4, ONE_COLUMN_PER_YEAR)
    if not any(
        f"en la ocupación principal a precios constantes de {YEAR}" in clean(row[1])
        for row in rows
    ):
        raise SourceTableError("Main-job income: the constant-price note is missing.")
    blocks = named_blocks(rows, 5)
    codes = join("Main-job income at constant prices", [name for name, _ in blocks])
    result: Series = {}
    for code, (_, block) in zip(codes, blocks, strict=True):
        label = clean(block[0][1][1])
        expected = (
            "Promedio de Ingreso laboral (en miles de guaraníes) de la ocupación principal1/"
        )
        if label != expected:
            raise SourceTableError(f"Main-job income, {code}: unexpected row {label!r}.")
        result[code] = yearly(block[0][1], ONE_COLUMN_PER_YEAR, label)
    return result


DECILE_ROWS = 11
POOREST = "10% más pobre"
RICHEST = "10% más rico"


def decile_blocks(rows: Rows) -> dict[int, tuple[Any, Any, Any]]:
    """Total, poorest-tenth, and richest-tenth rows by year.

    The rows between them are numbered, and INE misprints some of those numbers,
    so a block is found by its year followed by ``Total``.
    """
    result: dict[int, tuple[Any, Any, Any]] = {}
    for index, row in enumerate(rows[:-DECILE_ROWS]):
        year = year_of(row[1])
        if year not in YEARS or clean(rows[index + 1][1]) != "Total":
            continue
        block = rows[index + 1 : index + 1 + DECILE_ROWS]
        if clean(block[1][1]) != POOREST or clean(block[-1][1]) != RICHEST:
            raise SourceTableError(f"Per-capita income, {year}: unexpected decile rows.")
        result[year] = (block[0], block[1], block[-1])
    if tuple(result) != YEARS:
        raise SourceTableError("Per-capita income: a year is missing.")
    return result


def parse_capita_income(sheet: Sheet, join: Joiner) -> tuple[Series, Series, Series]:
    """PYG per person and month: average, poorest tenth, richest tenth."""
    rows = sheet.rows
    require_title(
        rows, "Promedio y distribución del ingreso mensual per cápita de la población"
    )
    columns = [column for column, cell in enumerate(rows[3]) if column > 1 and clean(cell)]
    for column in columns:
        require_headers(
            rows, {(5, column): "Promedio", (5, column + 1): "Distribución porcentual (peso)"}
        )
    codes = join("Per-capita income by decile", [clean(rows[3][column]) for column in columns])
    result: tuple[Series, Series, Series] = ({}, {}, {})
    blocks = decile_blocks(rows)
    for code, column in zip(codes, columns, strict=True):
        for position, series in enumerate(result):
            series[code] = {
                year: value(block[position][column], f"Per-capita income, {code}, {year}")
                for year, block in blocks.items()
            }
    return result


def parse_national_capita_income(sheet: Sheet) -> dict[int, float]:
    rows = sheet.rows
    require_title(rows, "ingreso mensual per cápita de la población por área de residencia")
    require_headers(rows, {(4, 2): "Total País1/"})
    return {
        year: value(block[0][2], f"National per-capita income, {year}")
        for year, block in decile_blocks(rows).items()
    }


INEQUALITY_MEASURES = ("gini", "gini_top_coded", "log_deviation", "p90_p10")
Inequality = dict[str, Series]


def require_inequality_headers(row: Any, columns: Iterable[int]) -> None:
    # INE prints "P90/P11" and "P90/P12" in some years of the last column.
    starts = ("Coeficiente de Gini", "Coef. Gini Top-coding", "Desviación logarítmica", "Razón")
    for first in columns:
        for offset, start in enumerate(starts):
            if not clean(row[first + offset]).startswith(start):
                raise SourceTableError(
                    f"Inequality: unexpected header {row[first + offset]!r}."
                )


def parse_inequality(sheet: Sheet, join: Joiner) -> Inequality:
    rows = sheet.rows
    require_title(rows, "Indicadores de desigualdad de ingresos por año, según departamento")
    first_columns = {2 + 4 * position: year for position, year in enumerate(YEARS)}
    require_years(rows, 3, first_columns)
    require_inequality_headers(rows[3], first_columns)
    (_, national), *areas = plain_rows(rows, 5)
    if not clean(national[1]).startswith("Total país"):
        raise SourceTableError("Inequality: the national row is missing.")
    codes = join("Income inequality", [clean(row[1]) for _, row in areas])
    return {
        measure: {
            code: {
                year: value(row[first + offset], f"Inequality, {code}, {year}")
                for first, year in first_columns.items()
            }
            for code, row in zip(
                ("national", *codes), (national, *(row for _, row in areas)), strict=True
            )
        }
        for offset, measure in enumerate(INEQUALITY_MEASURES)
    }


def parse_national_inequality(sheet: Sheet) -> dict[str, dict[int, float]]:
    rows = sheet.rows
    require_title(rows, "Indicadores de desigualdad de ingresos por área de residencia")
    require_inequality_headers(rows[3], (2,))
    result: dict[str, dict[int, float]] = {measure: {} for measure in INEQUALITY_MEASURES}
    for _, row in plain_rows(rows, 5):
        year = year_of(row[1])
        if year in YEARS:
            for offset, measure in enumerate(INEQUALITY_MEASURES):
                result[measure][year] = value(row[2 + offset], f"National inequality, {year}")
    return result


@dataclass
class Informality:
    employed: Series
    informal: Series
    rate: Series


def parse_informality(sheet: Sheet, join: Joiner) -> Informality:
    rows = sheet.rows
    require_title(rows, "ocupación informal no agropecuaria, según departamento")
    first_columns = {2 + 3 * position: year for position, year in enumerate(YEARS)}
    require_years(rows, 4, first_columns)
    for first in first_columns:
        require_headers(
            rows,
            {
                (5, first): "Total ocupados",
                (5, first + 1): "Ocupados informales",
                (6, first + 2): "%",
            },
        )
    (_, national), *areas = plain_rows(rows, 7)
    if not clean(national[1]).startswith("Total país"):
        raise SourceTableError("Informality: the national row is missing.")
    codes = join("Informal employment, Cuadro 11", [clean(row[1]) for _, row in areas])
    result = Informality({}, {}, {})
    for code, row in zip(
        ("national", *codes), (national, *(row for _, row in areas)), strict=True
    ):
        for offset, series in enumerate((result.employed, result.informal, result.rate)):
            series[code] = {
                year: value(row[first + offset], f"Informality, {code}, {year}")
                for first, year in first_columns.items()
            }
        for year in YEARS:
            computed = 100 * result.informal[code][year] / result.employed[code][year]
            if abs(computed - result.rate[code][year]) > 0.001:
                raise SourceTableError(f"Informality, {code}, {year}: rate and counts differ.")
    return result


def parse_national_informality(sheet: Sheet) -> dict[int, Precision]:
    rows = sheet.rows
    require_title(rows, "errores de muestreo, errores relativos e intervalos de confianza")
    for index, row in enumerate(rows):
        if clean(row[1]) == "Ocupación informal (%)":
            return {
                int(value(item[1], "Informality precision")): Precision(
                    *(value(item[column], "Informality precision") for column in range(2, 7))
                )
                for item in rows[index + 1 : index + 1 + len(YEARS)]
            }
    raise SourceTableError("Informality precision: the national block is missing.")


LABOR_COLUMNS = {2: 2017, 3: 2018, 4: 2019}
LABOR_ROWS = {
    "Total": "population",
    "Población en Edad de Trabajar (PET)": "working_age",
    "Fuerza de Trabajo": "labor_force",
    "Población fuera de la fuerza de Trabajo": "outside_labor_force",
    "Población Ocupada": "employed",
    "Población desocupada": "unemployed",
    "Subocupación por insuficiencia de tiempo de trabajo": "underemployed",
    "Tasa de la Fuerza de Trabajo": "participation_rate",
    "Tasa de ocupación": "employment_rate",
    "Tasa de desocupación": "unemployment_rate",
    "Tasa de subocupación por insuficiencia de tiempo de trabajo": "underemployment_rate",
}
# Rate, numerator, and the counts that add up to its denominator. INE leaves out
# of the rates the few people whose labor status was not reported.
KNOWN_STATUS = ("labor_force", "outside_labor_force")
LABOR_RATES = (
    ("participation_rate", "labor_force", KNOWN_STATUS),
    ("employment_rate", "employed", KNOWN_STATUS),
    ("unemployment_rate", "unemployed", ("labor_force",)),
    ("underemployment_rate", "underemployed", ("labor_force",)),
)


@dataclass
class Labor:
    series: dict[str, Series]
    small: dict[str, set[tuple[str, int]]]


def parse_labor(sheet: Sheet, join: Joiner) -> Labor:
    rows = sheet.rows
    require_title(rows, "Población de 15 y más años de edad por año, según departamento, sexo")
    require_years(rows, 8, LABOR_COLUMNS)
    blocks = named_blocks(rows, 9)
    codes = join("Labor market 2017-2019, Cuadro 1", [name for name, _ in blocks])
    result = Labor({key: {} for key in LABOR_ROWS.values()}, {})
    for code, (_, block) in zip(codes, blocks, strict=True):
        both_sexes = block[: len(LABOR_ROWS)]
        if [clean(row[1]) for _, row in both_sexes] != list(LABOR_ROWS):
            raise SourceTableError(f"Labor market, {code}: unexpected rows.")
        for key, (index, row) in zip(LABOR_ROWS.values(), both_sexes, strict=True):
            result.series[key][code] = yearly(row, LABOR_COLUMNS, f"Labor market, {code}")
            for column, year in LABOR_COLUMNS.items():
                if (index, column) in sheet.small_sample:
                    result.small.setdefault(key, set()).add((code, year))
        for year in LABOR_YEARS:
            for rate, part, whole in LABOR_RATES:
                denominator = sum(result.series[item][code][year] for item in whole)
                computed = 100 * result.series[part][code][year] / denominator
                # Two 2018 rates include people without a reported status (0.03 points).
                if abs(computed - result.series[rate][code][year]) > 0.05:
                    raise SourceTableError(f"Labor market, {code}, {year}: {rate} differs.")
    return result


def parse_national_labor(sheet: Sheet) -> dict[str, dict[int, float]]:
    """Mean of the four published quarterly national rates of each year."""
    rows = sheet.rows
    require_title(rows, "Tasa de la Fuerza de Trabajo")
    columns: dict[int, list[int]] = {}
    year = 0
    for column, cell in enumerate(rows[2]):
        if clean(cell).startswith("Año "):
            year = int(clean(cell).split()[1])
        if year in LABOR_YEARS and column > 1:
            columns.setdefault(year, []).append(column)
    wanted = {
        "Tasa de la Fuerza de Trabajo": "participation_rate",
        "Tasa de Ocupados": "employment_rate",
        "Tasa de Desocupados": "unemployment_rate",
    }
    result: dict[str, dict[int, float]] = {}
    for row in rows[4:]:
        key = wanted.get(clean(row[1]))
        if key and key not in result:
            result[key] = {}
            for item, positions in columns.items():
                quarters = [
                    value(row[c], f"Quarterly {key}") for c in positions if clean(row[c])
                ]
                if len(quarters) != 4:
                    raise SourceTableError(f"Quarterly {key}, {item}: expected 4 quarters.")
                result[key][item] = sum(quarters) / 4
    if set(result) != set(wanted.values()):
        raise SourceTableError("Quarterly rates: a national row is missing.")
    return result


@dataclass
class Tables:
    incidence: Incidence
    precision: dict[str, dict[str, Precision]]
    national_poverty: dict[str, dict[int, Precision]]
    gap: Series
    national_gap: dict[int, float]
    severity: Series
    national_severity: dict[int, float]
    job_income: JobIncome
    real_job_income: Series
    capita_income: tuple[Series, Series, Series]
    national_capita_income: dict[int, float]
    inequality: Inequality
    national_inequality: dict[str, dict[int, float]]
    informality: Informality
    national_informality: dict[int, Precision]
    labor: Labor
    national_labor: dict[str, dict[int, float]]


def weighted_mean(series: Series, weights: Series, year: int) -> float:
    return sum(series[code][year] * weights[code][year] for code in weights) / sum(
        weights[code][year] for code in weights
    )


def parse_tables(
    sheets: Mapping[str, Sheet], crosswalk: Mapping[str, str], report: Report
) -> Tables:
    def join(table: str, names: Sequence[str]) -> list[str]:
        return join_names(table, names, crosswalk, report)

    return Tables(
        incidence=parse_incidence(sheets["incidence"], join),
        precision=parse_precision(sheets["precision"], join),
        national_poverty=parse_national_poverty(sheets["national_poverty"]),
        gap=parse_yearly_table(
            sheets["gap"], "Evolución de la brecha o intensidad de la pobreza total", join
        ),
        national_gap=national_year_row(
            sheets["national_gap"], "Evolución de la brecha o intensidad de la pobreza total"
        ),
        severity=parse_yearly_table(
            sheets["severity"], "Evolución de la severidad de la pobreza total", join
        ),
        national_severity=national_year_row(
            sheets["national_severity"], "Severidad de la pobreza total"
        ),
        job_income=parse_job_income(sheets["job_income"], join),
        real_job_income=parse_real_job_income(sheets["real_job_income"], join),
        capita_income=parse_capita_income(sheets["capita_income"], join),
        national_capita_income=parse_national_capita_income(sheets["national_capita_income"]),
        inequality=parse_inequality(sheets["inequality"], join),
        national_inequality=parse_national_inequality(sheets["national_inequality"]),
        informality=parse_informality(sheets["informality"], join),
        national_informality=parse_national_informality(sheets["national_informality"]),
        labor=parse_labor(sheets["labor"], join),
        national_labor=parse_national_labor(sheets["national_labor"]),
    )


def check_tables(tables: Tables, report: Report) -> None:
    """Compare the department tables with the national figures INE publishes."""

    def close(name: str, computed: float, published: float, tolerance: float) -> None:
        report.check(
            name,
            computed=rounded(computed),
            published=rounded(published),
            ok=abs(computed - published) <= tolerance,
        )

    incidence = tables.incidence
    for year in YEARS:
        national = {key: series[year] for key, series in tables.national_poverty.items()}
        # Weighted counts are rounded per department, so sums can miss by a few people.
        close(
            f"Poor residents {year}, sum of departments and country",
            sum(series[year] for series in incidence.poor.values()),
            national["poor"].estimate,
            SURVEY_AREAS / 2,
        )
        for key, series in (
            ("total", incidence.poor_rate),
            ("extreme", incidence.extreme_rate),
        ):
            close(
                f"Poverty rate ({key}) {year}, population-weighted mean and country",
                weighted_mean(series, incidence.population, year),
                national[key].estimate,
                0.001,
            )
    for key, series in (("total", incidence.poor_rate), ("extreme", incidence.extreme_rate)):
        largest = max(
            abs(item.estimate - series[code][YEAR])
            for code, item in tables.precision[key].items()
        )
        close(f"Poverty rate ({key}) {YEAR}, incidence and precision tables", largest, 0, 1e-6)
    for year in tables.national_gap:
        close(
            f"Poverty gap {year}, mean weighted by poor residents and country",
            weighted_mean(tables.gap, incidence.poor, year),
            tables.national_gap[year],
            0.001,
        )
        close(
            f"Poverty severity {year}, population-weighted mean and country",
            weighted_mean(tables.severity, incidence.population, year),
            tables.national_severity[year],
            0.001,
        )
    for year in YEARS:
        national_income = tables.national_capita_income[year]
        close(
            f"Per-capita income {year}, population-weighted mean and country, PYG",
            weighted_mean(tables.capita_income[0], incidence.population, year),
            national_income,
            0.005 * national_income,
        )
        for measure in INEQUALITY_MEASURES:
            close(
                f"Inequality ({measure}) {year}, country row in two tables",
                tables.inequality[measure]["national"][year],
                tables.national_inequality[measure][year],
                1e-4,
            )
        informality = tables.informality
        for label, series in (
            ("Employed outside agriculture", informality.employed),
            ("Informally employed", informality.informal),
        ):
            close(
                f"{label} {year}, sum of departments and country",
                sum(item[year] for code, item in series.items() if code != "national"),
                series["national"][year],
                SURVEY_AREAS / 2,
            )
        close(
            f"Informal employment rate {year}, department table and precision table",
            informality.rate["national"][year],
            tables.national_informality[year].estimate,
            1e-4,
        )
        incomes = [
            item[year] for code, item in tables.job_income.total.items() if code != "national"
        ]
        national_job = tables.job_income.total["national"][year]
        report.check(
            f"Main-job income {year}, country value inside the department range",
            computed=[rounded(min(incomes)), rounded(max(incomes))],
            published=rounded(national_job),
            ok=min(incomes) < national_job < max(incomes),
        )
    # INE states no price basis for the income-by-sex table. The ratio to its
    # constant-price table falls to about 1 in the base year, as current prices do.
    ratios = {
        year: sorted(
            tables.real_job_income[code][year] / tables.job_income.total[code][year]
            for code in tables.real_job_income
        )
        for year in YEARS
    }
    medians = [(items[7] + items[8]) / 2 for items in ratios.values()]
    report.check(
        "Main-job income, median ratio of constant 2025 to current prices by year",
        computed=[rounded(item) for item in medians],
        published=None,
        ok=medians == sorted(medians, reverse=True) and abs(medians[-1] - 1) < 0.02,
    )
    labor = tables.labor.series
    for rate, part, whole in LABOR_RATES[:3]:
        close(
            f"Labor market {LABOR_YEAR} ({rate}), sum of departments and mean of the "
            "national quarterly rates",
            100
            * sum(item[LABOR_YEAR] for item in labor[part].values())
            / sum(item[LABOR_YEAR] for key in whole for item in labor[key].values()),
            tables.national_labor[rate][LABOR_YEAR],
            0.5,
        )


SAMPLE_NOTE = (
    "The survey covers Asunción and 15 departments. It leaves out Boquerón, Alto Paraguay, "
    "indigenous communities, and collective dwellings."
)
LIVE_IN_NOTE = "Live-in domestic workers are also left out."
SERIES_NOTE = (
    "INE recalculated 2022 to 2025 with its 2025 population revision, so these years can be "
    "compared. Earlier publications cannot be compared with them."
)
NO_PRECISION_NOTE = (
    "INE publishes no margin of error by department for this figure. Small differences "
    "between departments may not be real."
)
VARIATION_LIMIT = 20
VARIATION_NOTE = (
    "INE calls an estimate unreliable when its coefficient of variation is above "
    f"{VARIATION_LIMIT}%."
)
RELIABILITY = {
    "detail": "variation",
    "limit": VARIATION_LIMIT,
    "label": f"Low reliability (INE limit: {VARIATION_LIMIT}%)",
}
LABOR_NOTE = f"{LABOR_YEAR} is the latest year INE publishes by department."
LABOR_WARNING = (
    f"Do not compare {LABOR_YEAR} with the 2022 to 2025 indicators: they use newer "
    "population weights."
)
OUTLIER_NOTE = (
    "A few very high incomes can move this figure. In Caaguazú and Canindeyú the 2025 Gini "
    "index is far above the version that limits extreme incomes."
)
NATIONAL_NOTE = "The national figure has the same coverage as the survey."


def build_indicators(
    tables: Tables,
    codes: Sequence[str],
    outside_sample: Sequence[str],
    names: Mapping[str, str],
    sources: Mapping[str, Mapping[str, str]],
) -> list[dict[str, Any]]:
    """Build every published indicator in picker order."""
    missing = {code: "outside_sample" for code in outside_sample}

    def column(series: Series, year: int, *, factor: float = 1, places: int = 4) -> dict:
        return {
            code: None if code in missing else rounded(series[code][year] * factor, places)
            for code in codes
        }

    def detail(
        detail_id: str, label: str, unit: str, decimals: int, values: Mapping[str, Any]
    ) -> dict[str, Any]:
        return {
            "id": detail_id,
            "label": label,
            "unit": unit,
            "decimals": decimals,
            "values": values,
        }

    def earlier(
        series: Series, unit: str, decimals: int, years: Iterable[int], **scale: Any
    ) -> list[dict[str, Any]]:
        return [
            detail(f"year-{year}", f"In {year}", unit, decimals, column(series, year, **scale))
            for year in years
        ]

    def small_sample_note(flags: Iterable[tuple[str, int]]) -> list[str]:
        places = [f"{names[code]} {year}" for code, year in sorted(flags)]
        if not places:
            return []
        return [f"Fewer than 30 sample cases, so treat with caution: {', '.join(places)}."]

    def reference(figure: float, *, note: str = NATIONAL_NOTE, **extra: Any) -> dict[str, Any]:
        return {"label": "Paraguay", "value": rounded(figure), "note": note, **extra}

    indicators: list[dict[str, Any]] = []

    def add(
        *, workbook: str, table: str, break_decimals: int | None = None, **fields: Any
    ) -> None:
        decimals = fields["decimals"] if break_decimals is None else break_decimals
        indicators.append(
            build_indicator(
                **{
                    "geography": GEOGRAPHY,
                    "year": YEAR,
                    "basis": "survey_estimate",
                    "source": {**sources[workbook], "table": table},
                    "missing": missing,
                    "breaks": quantile_breaks(fields["values"].values(), decimals=decimals),
                    **fields,
                }
            )
        )

    incidence = tables.incidence
    for key, indicator_id, label, line, series, people, flags in (
        (
            "total",
            "monetary-poverty-rate",
            "Monetary poverty rate",
            "the total poverty line, the cost of a basic basket of food and other goods",
            incidence.poor_rate,
            incidence.poor,
            set(),
        ),
        (
            "extreme",
            "extreme-poverty-rate",
            "Extreme poverty rate",
            "the extreme poverty line, the cost of a basic food basket",
            incidence.extreme_rate,
            incidence.extreme,
            incidence.small,
        ),
    ):
        precision = tables.precision[key]
        national = tables.national_poverty[key][YEAR]
        variation = {
            code: None if code in missing else rounded(precision[code].variation)
            for code in codes
        }
        above = [
            names[code] for code in precision if precision[code].variation > VARIATION_LIMIT
        ]
        within = [
            names[code] for code in precision if precision[code].variation <= VARIATION_LIMIT
        ]
        unreliable = (
            f"every surveyed department except {', '.join(within)}"
            if len(above) > len(within)
            else ", ".join(above)
        )
        add(
            workbook="precision",
            table=f"Indicadores de precisión, pobreza {key if key == 'total' else 'extrema'}",
            indicator_id=indicator_id,
            label=label,
            description=(
                f"Share of residents whose household income per person is below {line}."
            ),
            theme="income-poverty",
            group="Monetary poverty",
            unit="percent",
            decimals=1,
            values=column(series, YEAR),
            intervals={
                code: [rounded(item.low), rounded(item.high)]
                for code, item in precision.items()
            },
            interval_label="95% confidence interval",
            reliability=RELIABILITY,
            reference=reference(
                national.estimate, interval=[rounded(national.low), rounded(national.high)]
            ),
            details=[
                detail("variation", "Coefficient of variation", "percent", 1, variation),
                detail("people", "People below the line", "people", 0, column(people, YEAR)),
                *earlier(series, "percent", 1, EARLIER_YEARS),
            ],
            notes=[
                f"{VARIATION_NOTE} Above that in {YEAR}: {unreliable}.",
                *small_sample_note(flags),
                (
                    f"INE publishes the margin of error by department only for {YEAR}. "
                    "Compare the intervals before ranking departments."
                ),
                SERIES_NOTE,
                SAMPLE_NOTE,
                LIVE_IN_NOTE,
            ],
        )
    add(
        workbook="gap",
        table="Brecha o intensidad de la pobreza total",
        indicator_id="poverty-gap",
        label="Poverty gap among poor residents",
        description=(
            "Average share of the total poverty line that poor households cannot cover with "
            "their income."
        ),
        theme="income-poverty",
        group="Monetary poverty",
        unit="percent",
        decimals=1,
        values=column(tables.gap, YEAR),
        reference=reference(tables.national_gap[YEAR]),
        details=earlier(tables.gap, "percent", 1, EARLIER_YEARS),
        notes=[
            "Describes only poor residents. A department can have few poor and a wide gap.",
            NO_PRECISION_NOTE,
            SERIES_NOTE,
            SAMPLE_NOTE,
            LIVE_IN_NOTE,
        ],
    )
    add(
        workbook="severity",
        table="Severidad de la pobreza total",
        indicator_id="poverty-severity",
        label="Poverty severity",
        description=(
            "Poverty measure that counts all residents and gives more weight to those "
            "furthest below the total poverty line."
        ),
        theme="income-poverty",
        group="Monetary poverty",
        unit="percent",
        decimals=2,
        break_decimals=1,
        values=column(tables.severity, YEAR),
        reference=reference(tables.national_severity[YEAR]),
        details=earlier(tables.severity, "percent", 2, EARLIER_YEARS),
        notes=[
            "This is an index, not a share of people. Higher means deeper, more unequal poverty.",
            NO_PRECISION_NOTE,
            SERIES_NOTE,
            SAMPLE_NOTE,
            LIVE_IN_NOTE,
        ],
    )

    job = tables.job_income
    thousands = {"factor": 1000, "places": 0}
    add(
        workbook="job_income",
        table="Promedio de ingreso mensual en la ocupación principal, por sexo",
        indicator_id="main-job-income",
        label="Average monthly income, main job (current prices)",
        description=(
            "Average monthly income from the main job, in guaraníes at current prices, among "
            "employed residents aged 15 and over with income above zero."
        ),
        theme="income-poverty",
        group="Income",
        unit="guaranies",
        decimals=0,
        break_decimals=-5,
        values=column(job.total, YEAR, **thousands),
        reference={
            "label": "Paraguay",
            "value": rounded(job.total["national"][YEAR] * 1000, 0),
            "note": NATIONAL_NOTE,
        },
        details=[
            detail("men", "Men", "guaranies", 0, column(job.men, YEAR, **thousands)),
            detail("women", "Women", "guaranies", 0, column(job.women, YEAR, **thousands)),
        ],
        notes=[
            (
                "Nominal amounts. INE's table does not state the price basis. Only its 2025 "
                "figures nearly match INE's constant-price table (up to about 0.6% apart), as "
                "current prices would. For changes over time, use the indicator at 2025 prices."
            ),
            "INE replaces outlying incomes with the median.",
            NO_PRECISION_NOTE,
            SAMPLE_NOTE,
        ],
    )
    add(
        workbook="real_job_income",
        table="Principales indicadores de ingresos, ocupación principal",
        indicator_id="main-job-income-real",
        label="Average monthly income, main job (2025 prices)",
        description=(
            "Average usual monthly income from the main job, in guaraníes at constant "
            "2025 prices, among employed residents aged 10 and over."
        ),
        theme="income-poverty",
        group="Income",
        unit="guaranies",
        decimals=0,
        break_decimals=-5,
        values=column(tables.real_job_income, YEAR, **thousands),
        details=earlier(tables.real_job_income, "guaranies", 0, EARLIER_YEARS, **thousands),
        notes=[
            "Real amounts: inflation is removed, so the years can be compared.",
            "INE replaces outlying incomes with the median. It prints no national figure here.",
            NO_PRECISION_NOTE,
            SERIES_NOTE,
            SAMPLE_NOTE,
            LIVE_IN_NOTE,
        ],
    )
    average, poorest, richest = tables.capita_income
    add(
        workbook="capita_income",
        table="Promedio del ingreso mensual per cápita, por deciles",
        indicator_id="per-capita-income",
        label="Average monthly income per person",
        description=(
            "Average monthly household income per resident, in guaraníes of 2025, from work "
            "and all other sources. Residents without income are left out."
        ),
        theme="income-poverty",
        group="Income",
        unit="guaranies",
        decimals=0,
        break_decimals=-5,
        values=column(average, YEAR, places=0),
        reference={
            "label": "Paraguay",
            "value": rounded(tables.national_capita_income[YEAR], 0),
            "note": NATIONAL_NOTE,
        },
        details=[
            detail(
                "poorest-tenth",
                "Poorest 10% of residents",
                "guaranies",
                0,
                column(poorest, YEAR, places=0),
            ),
            detail(
                "richest-tenth",
                "Richest 10% of residents",
                "guaranies",
                0,
                column(richest, YEAR, places=0),
            ),
        ],
        notes=[
            (
                "INE's table does not state whether earlier years are nominal or real, so only "
                "2025 is shown."
            ),
            OUTLIER_NOTE,
            NO_PRECISION_NOTE,
            SAMPLE_NOTE,
            LIVE_IN_NOTE,
        ],
    )

    inequality = tables.inequality
    top_coded_2025 = column(inequality["gini_top_coded"], YEAR)
    inequality_notes = [NO_PRECISION_NOTE, SERIES_NOTE, SAMPLE_NOTE]
    for measure, indicator_id, label, description, decimals, details, notes in (
        (
            "gini",
            "gini-index",
            "Gini index of income inequality",
            (
                "Income inequality from 0, where everyone has the same income, to 1, where one "
                "person has it all."
            ),
            3,
            [detail("top-coded", "With extreme incomes limited", "index", 3, top_coded_2025)],
            [OUTLIER_NOTE],
        ),
        (
            "gini_top_coded",
            "gini-index-top-coded",
            "Gini index, extreme incomes limited",
            (
                "Gini index after INE limits the highest incomes (top-coding), from 0, equal "
                "incomes, to 1, one person has it all."
            ),
            3,
            [],
            [
                "Steadier than the plain Gini index when a few very high incomes enter the sample."
            ],
        ),
        (
            "p90_p10",
            "income-ratio-p90-p10",
            "Income ratio, top to bottom (P90/P10)",
            (
                "Income at the 90th percentile divided by income at the 10th percentile. At 5, "
                "the higher income is five times the lower one."
            ),
            1,
            [],
            [],
        ),
    ):
        add(
            workbook="inequality",
            table="Indicadores de desigualdad de ingresos según departamento",
            indicator_id=indicator_id,
            label=label,
            description=description,
            theme="income-poverty",
            group="Inequality",
            unit="index",
            decimals=decimals,
            values=column(inequality[measure], YEAR),
            reference=reference(inequality[measure]["national"][YEAR]),
            details=[*details, *earlier(inequality[measure], "index", decimals, EARLIER_YEARS)],
            notes=[*notes, *inequality_notes],
        )

    informality = tables.informality
    national_informality = tables.national_informality[YEAR]
    add(
        workbook="informality",
        table="Cuadro 11",
        indicator_id="informal-employment-rate",
        label="Informal employment rate, outside agriculture",
        description=(
            "Employed residents aged 15 and over whose main job is informal, as a share of all "
            "employed residents outside agriculture."
        ),
        theme="employment",
        group="Informality",
        unit="percent",
        decimals=1,
        values=column(informality.rate, YEAR),
        reference=reference(
            national_informality.estimate,
            interval=[rounded(national_informality.low), rounded(national_informality.high)],
        ),
        details=[
            detail(
                "informal",
                "Informally employed",
                "people",
                0,
                column(informality.informal, YEAR),
            ),
            detail(
                "employed",
                "Employed outside agriculture",
                "people",
                0,
                column(informality.employed, YEAR),
            ),
            *earlier(informality.rate, "percent", 1, EARLIER_YEARS),
        ],
        notes=[
            "Farm work is not counted. Jobs located outside Paraguay are not counted either.",
            NO_PRECISION_NOTE,
            SERIES_NOTE,
            SAMPLE_NOTE,
        ],
    )

    labor = tables.labor.series
    for rate, indicator_id, label, description, counts in (
        (
            "participation_rate",
            "labor-force-participation-rate",
            "Labor force participation rate",
            (
                "Residents aged 15 and over who work or look for work, as a share of all residents "
                "in that age group."
            ),
            (("labor_force", "In the labor force"), ("working_age", "Aged 15 and over")),
        ),
        (
            "employment_rate",
            "employment-rate",
            "Employment rate",
            "Residents aged 15 and over who work, as a share of all residents in that age group.",
            (("employed", "Employed"), ("working_age", "Aged 15 and over")),
        ),
        (
            "unemployment_rate",
            "unemployment-rate",
            "Unemployment rate",
            (
                "Residents aged 15 and over who look for work and have none, as a share of the "
                "labor force."
            ),
            (("unemployed", "Unemployed"), ("labor_force", "In the labor force")),
        ),
        (
            "underemployment_rate",
            "underemployment-rate",
            "Underemployment rate, too few hours",
            (
                "Employed residents aged 15 and over who work few hours and want to work more, as a "
                "share of the labor force."
            ),
            (("underemployed", "Underemployed"), ("labor_force", "In the labor force")),
        ),
    ):
        # From 2019 INE counts the hours of one job only, so 2017-2018 differ.
        comparable = () if rate == "underemployment_rate" else LABOR_YEARS[-2::-1]
        shown = {LABOR_YEAR, *comparable}
        flags = {item for item in tables.labor.small.get(rate, set()) if item[1] in shown}
        add(
            workbook="labor",
            table="Cuadro 1",
            indicator_id=indicator_id,
            label=label,
            description=description,
            theme="employment",
            group=f"Labor market, {LABOR_YEAR}",
            unit="percent",
            decimals=1,
            year=LABOR_YEAR,
            values=column(labor[rate], LABOR_YEAR),
            details=[
                *(
                    detail(key, text, "people", 0, column(labor[key], LABOR_YEAR))
                    for key, text in counts
                ),
                *earlier(labor[rate], "percent", 1, comparable),
            ],
            warning=LABOR_WARNING,
            notes=[
                LABOR_NOTE,
                *(
                    []
                    if comparable
                    else [
                        "INE changed how it counts hours in 2019, so earlier years are not shown."
                    ]
                ),
                *small_sample_note(flags),
                *(
                    ["INE leaves people whose labor status was not reported out of the rate."]
                    if counts[1][0] == "working_age"
                    else []
                ),
                "Annual average. INE prints no national figure in this table.",
                NO_PRECISION_NOTE,
                SAMPLE_NOTE,
            ],
        )
    return indicators


def fetch_workbooks(
    download_dir: Path, *, allow_network: bool
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Download missing workbooks. Return source fields and retrieval dates by key."""
    download_dir.mkdir(parents=True, exist_ok=True)
    log_path = download_dir / "sources.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else {}
    sources: dict[str, dict[str, str]] = {}
    for key, item in WORKBOOKS.items():
        path = download_dir / item.filename
        if not path.is_file() or item.filename not in log:
            if not allow_network:
                raise FileNotFoundError(
                    f"{path} is not cached and --offline is set. Source: {item.url}"
                )
            import requests

            response = requests.get(item.url, timeout=120)
            response.raise_for_status()
            signature = b"PK" if path.suffix == ".xlsx" else b"\xd0\xcf\x11\xe0"
            if not response.content.startswith(signature):
                raise RuntimeError(f"{item.url} did not return an Excel file.")
            path.write_bytes(response.content)
            modified = response.headers.get("Last-Modified")
            log[item.filename] = {
                "retrieved": date.today().isoformat(),
                "last_modified": (
                    parsedate_to_datetime(modified).date().isoformat() if modified else ""
                ),
            }
            log_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
        sources[key] = {
            "name": item.name,
            "table": "",
            "url": item.url,
            "publication_url": item.publication_url,
            "last_modified": log[item.filename]["last_modified"],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return sources, {key: log[item.filename]["retrieved"] for key, item in WORKBOOKS.items()}


def prints_parentheses(number_format: str) -> bool:
    r"""True for formats such as ``\(0.0\)``, which wrap a positive number."""
    return number_format.split(";")[0].replace("\\", "").startswith("(")


def read_sheet(path: Path, name: str) -> Sheet:
    small: set[tuple[int, int]] = set()
    if path.suffix == ".xlsx":
        import openpyxl

        sheet = openpyxl.load_workbook(path, data_only=True)[name]
        cells = list(sheet.iter_rows())
        small.update(
            (row_index, column)
            for row_index, row in enumerate(cells)
            for column, cell in enumerate(row)
            if number(cell.value) is not None and prints_parentheses(str(cell.number_format))
        )
        return Sheet([[cell.value for cell in row] for row in cells], frozenset(small))

    import xlrd

    # Cell formats carry the parentheses, so they must be loaded.
    book = xlrd.open_workbook(str(path), formatting_info=True)
    table = book.sheet_by_name(name)
    for row_index in range(table.nrows):
        for column in range(table.ncols):
            if table.cell_type(row_index, column) == xlrd.XL_CELL_NUMBER:
                style = book.xf_list[table.cell_xf_index(row_index, column)]
                if prints_parentheses(book.format_map[style.format_key].format_str):
                    small.add((row_index, column))
    return Sheet([table.row_values(index) for index in range(table.nrows)], frozenset(small))


def export_indicators(*, download_dir: Path, allow_network: bool) -> dict[str, Any]:
    sources, retrieved = fetch_workbooks(download_dir, allow_network=allow_network)
    codes = area_codes(GEOGRAPHY)
    crosswalk, outside_sample = load_crosswalk()
    if set(crosswalk.values()) | set(outside_sample) != set(codes):
        raise SourceTableError("The crosswalk does not cover every department.")
    payload = json.loads(CROSSWALK_PATH.read_text(encoding="utf-8"))
    names = {
        item["code"]: item["label"]
        for item in (*payload["departments"], *payload["outside_sample"])
    }
    sheets = {
        key: read_sheet(download_dir / WORKBOOKS[key].filename, sheet)
        for key, sheet in SHEETS.items()
    }
    report = Report()
    tables = parse_tables(sheets, crosswalk, report)
    check_tables(tables, report)
    indicators = build_indicators(tables, codes, outside_sample, names, sources)
    publish_indicators(REGION_ID, indicators)

    summary = {
        "geography": GEOGRAPHY,
        "areas": len(codes),
        "indicators": [
            {"id": indicator["id"], "year": indicator["year"]} for indicator in indicators
        ],
        "sources": [
            {
                "url": sources[key]["url"],
                "retrieved": retrieved[key],
                "last_modified": sources[key]["last_modified"],
                "sha256": sources[key]["sha256"],
            }
            for key in WORKBOOKS
        ],
        "outside_sample": [{"code": code, "name": names[code]} for code in outside_sample],
        "joins": report.joins,
        "checks": report.checks,
    }
    write_json(
        indicators_dir(REGION_ID) / "reports" / "ine-department-survey-tables.json", summary
    )
    manifest = upsert_manifest_layer(
        manifest_path=OUT_MANIFEST,
        layer=MANIFEST_LAYER,
        updated_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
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
        default=Path(os.environ.get("PARAGUAY_INE_EPHC_DOWNLOAD_DIR", DEFAULT_DOWNLOAD_DIR)),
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
    print(f"Published {len(summary['indicators'])} indicators for {summary['areas']} areas")
    for join in summary["joins"]:
        print(f"  {join['table']}: {join['matched']} of {join['rows']} rows matched")
    for check in summary["checks"]:
        print(f"  {check['check']}: {check['computed']} / {check['published']}")


if __name__ == "__main__":
    main()
