#!/usr/bin/env python3
"""Export INE 2022 indicators for the 68 Asunción neighborhoods.

Reads the official INE workbooks that already publish figures by neighborhood:

- monetary poverty with lower and upper limits (CNPV 2022 and EPHC 2023)
- multidimensional poverty (IPM) and its 13 deprivation rates (CNPV 2022)
- population by sex and median age, Cuadro 1.1 (CNPV 2022)
- school attendance by age group, Cuadro A04 (CNPV 2022)
- disability by type, Cuadro 2 (CNPV 2022)

The workbooks print names, not codes. Names are joined to the official
``CLAVE_BAR`` code through ``scripts/crosswalks/asuncion_neighborhoods.json``.
The match is exact: an unlisted spelling stops the export. Ñu Guasú has no
residents and stays null with the reason ``uninhabited``.

Workbooks are cached under ``data/interim/ine-indicators/downloads/``
(gitignored). Writes committed artifacts under
``public/data/asuncion/indicators/`` (see ``docs/INDICATOR_FORMAT.md``):

- ``values/neighborhood/<id>.json``
- ``index.json``
- ``reports/ine-asuncion-tables.json`` (join result and total checks)

It also lists the index in ``public/data/asuncion/manifest.json`` and keeps the
other layers there.

Dependencies (install once)::

    uv pip install openpyxl requests

Reproduce::

    python scripts/export_asuncion_indicators.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from asuncion_manifest import upsert_manifest_layer  # noqa: E402
from indicator_format import (  # noqa: E402
    MIN_RATE_BASE,
    area_codes,
    build_indicator,
    indicators_dir,
    publish_indicators,
    quantile_breaks,
    rounded,
    write_json,
)

DEFAULT_DOWNLOAD_DIR = ROOT / "data" / "interim" / "ine-indicators" / "downloads"
CROSSWALK_PATH = SCRIPTS_DIR / "crosswalks" / "asuncion_neighborhoods.json"
OUT_MANIFEST = ROOT / "public" / "data" / "asuncion" / "manifest.json"

REGION_ID = "asuncion"
GEOGRAPHY = "asuncion-neighborhood"
CENSUS_YEAR = 2022
UNINHABITED_CODE = "00001064"
EXPECTED_POPULATED = 67
INE_BASE = "https://www.ine.gov.py"
CENSUS_NAME = "INE, Censo Nacional de Población y Viviendas 2022"

MANIFEST_LAYER = {
    "id": "indicators",
    "label": "INE indicators",
    "path": "indicators/index.json",
    "kind": "indicators",
    "meta_path": "indicators/index.json",
}
MANIFEST_LAYER_ORDER = (
    "city-boundary",
    "neighborhoods",
    "census-segments",
    "road-network",
    "satellite",
    "indicators",
)

Row = Sequence[Any]
Rows = Sequence[Row]


@dataclass(frozen=True)
class Workbook:
    filename: str
    path: str
    publication_path: str
    name: str = CENSUS_NAME

    @property
    def url(self) -> str:
        return f"{INE_BASE}/{quote(self.path)}"

    @property
    def publication_url(self) -> str:
        return f"{INE_BASE}/{self.publication_path}"


WORKBOOKS: dict[str, Workbook] = {
    "poverty": Workbook(
        "monetary-poverty.xlsx",
        "Publicaciones/Biblioteca/documento/295/"
        "Cuadro-Incidencia-Pobreza_Monetaria_Distrital.xlsx",
        "publication-single.php?codec=295",
        "INE, Mapa de pobreza monetaria distrital (CNPV 2022 and EPHC 2023)",
    ),
    "ipm": Workbook(
        "multidimensional-poverty.xlsx",
        "Publicaciones/Biblioteca/documento/330/ANEXO IPM CNPV_2022_INE.xlsx",
        "publication-single.php?codec=330",
    ),
    "population": Workbook(
        "population.xlsx",
        "censo2022/documentos/Resultados finales_Estructura de la poblacion "
        "por edad y sexo_2022.xlsx",
        "publicacion/2/poblacion",
    ),
    "education": Workbook(
        "education-annex.xlsx",
        "Publicaciones/Biblioteca/documento/268/ANEXOS DE EDUCACION 2022.xlsx",
        "publicacion/6/educacion",
    ),
    "disability": Workbook(
        "disability.xlsx",
        "Publicaciones/Biblioteca/documento/263/CUADROS DE DISCAPACIDAD_2022.xlsx",
        "publication-single.php?codec=263",
    ),
}

# Published by INE for the whole city in other tables; used only as controls.
CITY_POPULATION = 462_241
CITY_POPULATION_5_PLUS = 436_289  # Education workbook, Cuadro 3
CITY_IPM_INCIDENCE = 2.5  # Informe metodológico IPM distrital, Tabla 3

POVERTY_RANGES = {
    "0 - 5": 0,
    "5 - 15": 1,
    "15 - 25": 2,
    "25 - 35": 3,
    ">= 35": 4,
}
POVERTY_BREAKS: list[float | int] = [5, 15, 25, 35]

AGE_GROUPS = {
    "6 - 14 años": "6-14",
    "15 - 17 años": "15-17",
    "18 y más años": "18-plus",
}


@dataclass(frozen=True)
class Deprivation:
    id: str
    label: str
    source_label: str
    dimension: str
    weight: float
    description: str
    notes: tuple[str, ...] = ()


# Four dimensions weigh 1/4 each, split equally among their indicators.
THREE = 1 / 12
FOUR = 1 / 16
DEPRIVATIONS: tuple[Deprivation, ...] = (
    Deprivation(
        "school-non-attendance",
        "Children out of school",
        "Inasistencia escolar de personas de 6 a 17 años de edad",
        "Education",
        THREE,
        "with at least one child aged 6 to 17 who is not enrolled in school",
    ),
    Deprivation(
        "delayed-schooling",
        "Delayed schooling",
        "Escolarización atrasada",
        "Education",
        THREE,
        "with a student aged 8 to 19 who is two or more years behind the expected grade",
    ),
    Deprivation(
        "incomplete-schooling",
        "Incomplete compulsory schooling or illiteracy",
        "Educación obligatoria incompleta y analfabetismo",
        "Education",
        THREE,
        "where no member has reached the minimum schooling INE sets for their age",
    ),
    Deprivation(
        "improved-water",
        "No improved water",
        "Falta de acceso a agua mejorada",
        "Environment",
        THREE,
        "without water from a network or an artesian well",
    ),
    Deprivation(
        "improved-sanitation",
        "No improved sanitation",
        "Falta de saneamiento mejorado",
        "Environment",
        THREE,
        "without a toilet connected to a sewer, septic tank, or cesspit",
    ),
    Deprivation(
        "solid-cooking-fuel",
        "Charcoal or firewood for cooking",
        "Uso de carbón o leña para cocinar",
        "Environment",
        THREE,
        "that cooks with charcoal or firewood",
    ),
    Deprivation(
        "no-income-earner",
        "No income earner in the household",
        "Carencia de perceptores de ingreso en el hogar",
        "Work and social security",
        FOUR,
        "with no member who works or receives a pension or property income",
    ),
    Deprivation(
        "dependency-per-earner",
        "High dependency per income earner",
        "Dependencia por perceptor",
        "Work and social security",
        FOUR,
        "with more than three people for each income earner",
    ),
    Deprivation(
        "child-work",
        "Work by people aged 10 to 17",
        "Trabajo de personas de 10 a 17 años de edad",
        "Work and social security",
        FOUR,
        "where a child aged 10 to 13 works, or one aged 14 to 17 works and does not study",
    ),
    Deprivation(
        "no-pension",
        "Member aged 65 or over without a pension",
        "Falta de acceso a jubilación o pensión",
        "Work and social security",
        FOUR,
        "with a member aged 65 or over who has no retirement pension",
        (
            (
                "The census does not record non-contributory pensions, so people who receive "
                "only those count as without a pension."
            ),
        ),
    ),
    Deprivation(
        "dwelling-materials",
        "Inadequate dwelling materials",
        "Materiales inadecuados de la vivienda",
        "Housing and services",
        THREE,
        "with inadequate walls or roof, or a dirt floor",
    ),
    Deprivation(
        "overcrowding",
        "Overcrowding",
        "Hacinamiento",
        "Housing and services",
        THREE,
        "with more than three people per bedroom",
    ),
    Deprivation(
        "waste-disposal",
        "Inadequate garbage disposal",
        "Prácticas inadecuadas o falta de servicios para eliminación de basura",
        "Housing and services",
        THREE,
        "that burns, buries, or dumps its garbage",
    ),
)

# INE prints this neighborhood's censored rates as fractions, unlike the other
# 66. Multiplied by 100 they reproduce its published IPM.
CENSORED_RATE_AS_FRACTION = frozenset({"00001001"})
IPM_IDENTITY_TOLERANCE = 0.0005
# INE prints the deprivation rates with five decimals, in percent.
PRINTED_RATE_ERROR = 0.51e-5

IPM_COVERAGE = (
    "The IPM leaves out people in collective dwellings, domestic staff and their relatives, "
    "and homeless people."
)
# INE publishes the intensity itself, so hiding it here would protect nobody.
# It is flagged instead of getting the reason ``small_count``.
INTENSITY_FLAG: dict[str, Any] = {
    "detail": "poor-residents",
    "limit": MIN_RATE_BASE,
    "flag_when": "below",
    "label": f"Low reliability: fewer than {MIN_RATE_BASE} poor residents (our estimate)",
}

# Share of an age group without an answer, in percent, that gets a warning.
NOT_REPORTED_LIMIT = 10


class SourceTableError(ValueError):
    """Raised when an INE table does not have the reviewed layout or totals."""


@dataclass
class Report:
    """Join and total checks collected while the tables are read."""

    joins: list[dict[str, Any]] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)

    def check(self, name: str, *, computed: Any, published: Any, ok: bool) -> None:
        self.checks.append(
            {"check": name, "computed": computed, "published": published, "ok": ok}
        )
        if not ok:
            raise SourceTableError(f"{name}: computed {computed}, published {published}.")

    def equal(self, name: str, computed: Any, published: Any) -> None:
        self.check(name, computed=computed, published=published, ok=computed == published)


def clean(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def count(value: Any) -> int:
    result = number(value)
    if result is None or not result.is_integer():
        raise SourceTableError(f"Expected a whole count, found {value!r}.")
    return int(result)


def load_crosswalk(path: Path = CROSSWALK_PATH) -> dict[str, str]:
    """Printed name -> CLAVE_BAR. A name may map to one code only."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    lookup: dict[str, str] = {}
    for item in payload["neighborhoods"]:
        for name in item["table_names"]:
            if lookup.setdefault(clean(name), item["code"]) != item["code"]:
                raise SourceTableError(f"Crosswalk name {name!r} has two codes.")
    return lookup


def join_names(
    table: str,
    names: Sequence[str],
    crosswalk: Mapping[str, str],
    codes: Sequence[str],
    report: Report,
) -> list[str]:
    """Return one code per name and record every area that did not match."""
    unknown = [name for name in names if name not in crosswalk]
    if unknown:
        msg = (
            f"{table}: names missing from {CROSSWALK_PATH.name}: {unknown}. "
            "Review them and add the exact spelling to the right neighborhood."
        )
        raise SourceTableError(msg)
    joined = [crosswalk[name] for name in names]
    if len(set(joined)) != len(joined):
        raise SourceTableError(f"{table}: two rows join to the same neighborhood.")
    # INE prints neighborhoods in code order, which confirms each name match.
    if joined != sorted(joined):
        raise SourceTableError(f"{table}: rows are not in official code order.")
    without_row = sorted(set(codes) - set(joined))
    if set(without_row) - {UNINHABITED_CODE}:
        raise SourceTableError(f"{table}: neighborhoods without a row: {without_row}.")
    report.joins.append(
        {
            "table": table,
            "rows": len(names),
            "matched": len(joined),
            "unmatched_table_names": [],
            "neighborhoods_without_row": without_row,
        }
    )
    return joined


def require_title(rows: Rows, text: str) -> None:
    if not any(text in clean(cell) for row in rows[:6] for cell in row):
        raise SourceTableError(f"Table title {text!r} not found.")


def require_headers(rows: Rows, headers: Mapping[tuple[int, int], str]) -> None:
    for (row, column), expected in headers.items():
        found = clean(rows[row - 1][column])
        if found != expected:
            msg = f"Row {row}, column {column}: expected {expected!r}, found {found!r}."
            raise SourceTableError(msg)


def body_rows(rows: Rows, first_row: int) -> list[Row]:
    """Rows with a name in the second column, up to the source note."""
    body: list[Row] = []
    for row in rows[first_row - 1 :]:
        name = clean(row[1])
        if name.startswith("Fuente"):
            return body
        if name:
            body.append(row)
    raise SourceTableError("The table has no closing source note.")


@dataclass
class Tables:
    """Parsed tables keyed by CLAVE_BAR, plus the published city rows."""

    poverty: dict[str, tuple[float, float, float]]
    poverty_city: tuple[float, float, float]
    ipm: dict[str, tuple[float, float, float]]
    deprivations: dict[str, dict[str, tuple[float, float]]]
    ipm_covered: dict[str, int]
    population: dict[str, tuple[int, int, int, float]]
    population_city: tuple[int, int, int, float]
    attendance: dict[str, dict[str, tuple[int, int, int, int, int]]]
    attendance_city: dict[str, tuple[int, int, int, int, int]]
    disability: dict[str, tuple[int, int, int, int, int]]
    disability_city: tuple[int, int, int, int, int]


Joiner = Callable[[str, Sequence[str]], list[str]]


def parse_poverty(
    rows: Rows, join: Joiner, report: Report
) -> tuple[dict[str, tuple[float, float, float]], tuple[float, float, float]]:
    require_title(rows, "Asunción. Estimación relativa de la incidencia de pobreza")
    require_headers(
        rows,
        {
            (5, 2): "Incidencia de Pobreza",
            (5, 3): "Límite inferior",
            (5, 4): "Límite superior",
            (5, 5): "Rango",
        },
    )

    def percents(row: Row) -> tuple[float, float, float] | None:
        parts = [number(row[column]) for column in (2, 3, 4)]
        if all(part is None for part in parts):
            return None
        rate, low, high = (100 * part for part in parts if part is not None)
        return rate, low, high

    city, *areas = body_rows(rows, 6)
    city_values = percents(city)
    if clean(city[1]) != "Asunción" or city_values is None:
        raise SourceTableError("Monetary poverty: the city row is missing.")
    table = "Monetary poverty, Cuadro 2"
    codes = join(table, [clean(row[1]) for row in areas])
    result: dict[str, tuple[float, float, float]] = {}
    for code, row in zip(codes, areas, strict=True):
        values = percents(row)
        if values is None:
            continue
        result[code] = values
        printed = POVERTY_RANGES[clean(row[5])]
        if printed != sum(values[0] >= item for item in POVERTY_BREAKS):
            raise SourceTableError(f"{code}: rate is outside its published range.")
    report.equal(f"{table}: rates that fall in the published range", len(result), 67)
    return result, city_values


def parse_ipm(rows: Rows, join: Joiner) -> dict[str, tuple[float, float, float]]:
    require_title(rows, "Asunción. Componentes del IPM H, A y Mo, por barrio")
    require_headers(
        rows,
        {
            (5, 2): "Íncidencia de la Pobreza (H) %",
            (5, 3): "Íntensidad de la Pobreza entre los Pobres (A) %",
            (5, 4): "Índice de Pobreza Multidimensional (IPM) %",
        },
    )
    areas = [row for row in body_rows(rows, 6) if clean(row[1]) != "Asunción"]
    codes = join("Multidimensional poverty, Cuadro 4", [clean(row[1]) for row in areas])
    result: dict[str, tuple[float, float, float]] = {}
    for code, row in zip(codes, areas, strict=True):
        incidence, intensity, index = (number(row[column]) for column in (2, 3, 4))
        if incidence is None or intensity is None or index is None:
            continue
        result[code] = (incidence, intensity, index)
    return result


def parse_deprivations(
    rows: Rows,
    join: Joiner,
    ipm: Mapping[str, tuple[float, float, float]],
    report: Report,
) -> dict[str, dict[str, tuple[float, float]]]:
    """Return ``{code: {deprivation id: (all residents, also poor)}}`` in percent."""
    require_title(rows, "Asunción. Tasa de privaciones por barrio")
    require_headers(
        rows,
        {
            (5, 3): "Indicador",
            (5, 4): "Tasas de privaciones no censuradas",
            (5, 5): "Tasas de privaciones censuradas",
        },
    )
    names: list[str] = []
    blocks: list[list[Row]] = []
    for row in rows[5:]:
        name, indicator = clean(row[1]), clean(row[3])
        if name.startswith("Fuente"):
            break
        if name:
            names.append(name)
            blocks.append([])
        if indicator:
            blocks[-1].append(row)
    codes = join("Deprivation rates, Cuadro 6", names)

    result: dict[str, dict[str, tuple[float, float]]] = {}
    largest_gap = 0.0
    for code, block in zip(codes, blocks, strict=True):
        if [clean(row[3]) for row in block] != [item.source_label for item in DEPRIVATIONS]:
            raise SourceTableError(f"{code}: unexpected deprivation rows.")
        scale = 100 if code in CENSORED_RATE_AS_FRACTION else 1
        rates: dict[str, tuple[float, float]] = {}
        weighted = 0.0
        for item, row in zip(DEPRIVATIONS, block, strict=True):
            everyone, poor = number(row[4]), number(row[5])
            if everyone is None or poor is None or poor * scale > everyone:
                raise SourceTableError(f"{code}: invalid rate for {item.id}.")
            rates[item.id] = (everyone, poor * scale)
            weighted += item.weight * poor * scale
        largest_gap = max(largest_gap, abs(weighted - ipm[code][2]))
        result[code] = rates
    report.check(
        "Deprivation rates: largest gap between the weighted censored rates and "
        "the published IPM, in points",
        computed=round(largest_gap, 6),
        published=0,
        ok=largest_gap < IPM_IDENTITY_TOLERANCE,
    )
    return result


def covered_people(rates: Sequence[float], residents: int) -> int:
    """People covered by the IPM, which INE does not publish.

    Every printed rate is a whole number of people over the same base. The
    smallest base up to ``residents`` that makes all of them whole is taken.
    """
    for base in range(1, residents + 1):
        tolerance = base * PRINTED_RATE_ERROR / 100
        if all(abs(rate * base / 100 - round(rate * base / 100)) <= tolerance for rate in rates):
            return base
    raise SourceTableError(f"No base up to {residents} fits the published IPM rates.")


def parse_population(
    rows: Rows, join: Joiner, report: Report
) -> tuple[dict[str, tuple[int, int, int, float]], tuple[int, int, int, float]]:
    require_title(rows, "Asunción. Población por sexo y edad mediana, según barrio")
    require_headers(
        rows,
        {(5, 2): "Total", (6, 3): "Hombres", (6, 4): "Mujeres", (5, 5): "Edad mediana"},
    )

    def values(row: Row) -> tuple[int, int, int, float]:
        median = number(row[5])
        if median is None:
            raise SourceTableError(f"{clean(row[1])}: median age is missing.")
        total, men, women = (count(row[column]) for column in (2, 3, 4))
        if men + women != total:
            raise SourceTableError(f"{clean(row[1])}: men and women do not add up.")
        return total, men, women, median

    city, *areas = body_rows(rows, 7)
    table = "Population, Cuadro 1.1"
    codes = join(table, [clean(row[1]) for row in areas])
    result = {code: values(row) for code, row in zip(codes, areas, strict=True)}
    published = values(city)
    for index, label in enumerate(("residents", "men", "women")):
        report.equal(
            f"{table}: {label}, sum of neighborhoods and city",
            sum(item[index] for item in result.values()),
            published[index],
        )
    report.equal("Population: city total and Cuadro A1", published[0], CITY_POPULATION)
    return result, published


def parse_attendance(
    rows: Rows, join: Joiner, report: Report
) -> tuple[
    dict[str, dict[str, tuple[int, int, int, int, int]]],
    dict[str, tuple[int, int, int, int, int]],
]:
    """Counts by age group: total, attending, attended before, never, not reported."""
    require_title(rows, "asistencia a una institución de enseñanza formal, según barrio")
    require_headers(
        rows,
        {
            (5, 2): "Total",
            (6, 3): "Asistencia actual",
            (6, 4): "Asistencia anterior",
            (6, 5): "Nunca asistió",
            (6, 6): "No informado",
        },
    )

    def values(row: Row) -> tuple[int, int, int, int, int]:
        total, now, before, never, unknown = (count(row[column]) for column in range(2, 7))
        if now + before + never + unknown != total:
            raise SourceTableError(f"{clean(row[1])}: attendance does not add up.")
        return total, now, before, never, unknown

    names: list[str] = []
    blocks: list[dict[str, tuple[int, int, int, int, int]]] = []
    for row in body_rows(rows, 7):
        name = clean(row[1])
        if name in AGE_GROUPS:
            blocks[-1][AGE_GROUPS[name]] = values(row)
        else:
            names.append(name)
            blocks.append({"6-plus": values(row)})
    for name, block in zip(names, blocks, strict=True):
        if set(block) != {"6-plus", *AGE_GROUPS.values()}:
            raise SourceTableError(f"{name}: an age group is missing.")
        parts = zip(*(block[group] for group in AGE_GROUPS.values()), strict=True)
        if tuple(sum(part) for part in parts) != block["6-plus"]:
            raise SourceTableError(f"{name}: age groups do not add up.")

    if names[0] != "Total":
        raise SourceTableError("School attendance: the city row is missing.")
    table = "School attendance, Cuadro A04"
    result = dict(zip(join(table, names[1:]), blocks[1:], strict=True))
    for group, published in blocks[0].items():
        for index, label in ((0, "population"), (1, "attending"), (4, "not reported")):
            report.equal(
                f"{table}: {label} aged {group}, sum of neighborhoods and city",
                sum(item[group][index] for item in result.values()),
                published[index],
            )
    return result, blocks[0]


def parse_disability(
    rows: Rows, join: Joiner, report: Report
) -> tuple[dict[str, tuple[int, int, int, int, int]], tuple[int, int, int, int, int]]:
    """Counts: any type, motor, visual, hearing, self-care. A person can have several."""
    require_title(rows, "Asunción. Población de 5 y más años de edad con discapacidad")
    require_headers(
        rows,
        {
            (5, 2): "Total",
            (6, 3): "Motriz",
            (6, 4): "Visual",
            (6, 5): "Auditiva",
            (6, 6): "Cuidado personal",
        },
    )

    def values(row: Row) -> tuple[int, int, int, int, int]:
        total, motor, visual, hearing, care = (count(row[c]) for c in range(2, 7))
        if max(motor, visual, hearing, care) > total:
            raise SourceTableError(f"{clean(row[1])}: a type exceeds the total.")
        return total, motor, visual, hearing, care

    city, *areas = body_rows(rows, 7)
    table = "Disability, Cuadro 2"
    codes = join(table, [clean(row[1]) for row in areas])
    result = {code: values(row) for code, row in zip(codes, areas, strict=True)}
    published = values(city)
    for index, label in enumerate(("any type", "motor", "visual", "hearing", "self-care")):
        report.equal(
            f"{table}: {label}, sum of neighborhoods and city",
            sum(item[index] for item in result.values()),
            published[index],
        )
    return result, published


def parse_tables(
    sheets: Mapping[str, Rows],
    crosswalk: Mapping[str, str],
    codes: Sequence[str],
    report: Report,
) -> Tables:
    def join(table: str, names: Sequence[str]) -> list[str]:
        return join_names(table, names, crosswalk, codes, report)

    poverty, poverty_city = parse_poverty(sheets["poverty"], join, report)
    ipm = parse_ipm(sheets["ipm"], join)
    deprivations = parse_deprivations(sheets["deprivations"], join, ipm, report)
    population, population_city = parse_population(sheets["population"], join, report)
    attendance, attendance_city = parse_attendance(sheets["education"], join, report)
    disability, disability_city = parse_disability(sheets["disability"], join, report)

    # The IPM table prints no city row. INE states 2.5% in its methodology report.
    covered = {
        code: covered_people(
            [ipm[code][0], *(rate for pair in rates.values() for rate in pair)],
            population[code][0],
        )
        for code, rates in deprivations.items()
    }
    poor = sum(poor_residents(ipm[code][0], covered[code]) for code in ipm)
    incidence = 100 * poor / sum(covered.values())
    report.check(
        f"Multidimensional poverty: {poor} poor of {sum(covered.values())} covered people "
        "(both inferred from the rates) and city rate",
        computed=round(incidence, 2),
        published=CITY_IPM_INCIDENCE,
        ok=round(incidence, 1) == CITY_IPM_INCIDENCE,
    )
    weighted = sum(poverty[code][0] * population[code][0] for code in poverty) / sum(
        population[code][0] for code in poverty
    )
    report.check(
        "Monetary poverty: resident-weighted rate and city rate",
        computed=round(weighted, 2),
        published=round(poverty_city[0], 2),
        ok=abs(weighted - poverty_city[0]) < 0.25,
    )
    for name, table in (
        ("monetary poverty", poverty),
        ("multidimensional poverty", ipm),
        ("deprivation rates", deprivations),
        ("population", population),
        ("school attendance", attendance),
        ("disability", disability),
    ):
        report.equal(f"Neighborhoods with data: {name}", len(table), EXPECTED_POPULATED)
        if UNINHABITED_CODE in table:
            raise SourceTableError(f"{name}: Ñu Guasú must stay without data.")
    return Tables(
        poverty=poverty,
        poverty_city=poverty_city,
        ipm=ipm,
        deprivations=deprivations,
        ipm_covered=covered,
        population=population,
        population_city=population_city,
        attendance=attendance,
        attendance_city=attendance_city,
        disability=disability,
        disability_city=disability_city,
    )


def poor_residents(incidence: float, covered: int) -> int:
    return round(incidence * covered / 100)


def percent(part: float, whole: float) -> float | int:
    return rounded(100 * part / whole)


def build_indicators(
    tables: Tables, codes: Sequence[str], sources: Mapping[str, Mapping[str, str]]
) -> list[dict[str, Any]]:
    """Build every published indicator in picker order."""

    def series(
        pick: Callable[[str], float | int | None],
    ) -> dict[str, float | int | None]:
        return {code: None if code == UNINHABITED_CODE else pick(code) for code in codes}

    def detail(
        detail_id: str,
        label: str,
        unit: str,
        decimals: int,
        pick: Callable[[str], float | int | None],
    ) -> dict[str, Any]:
        return {
            "id": detail_id,
            "label": label,
            "unit": unit,
            "decimals": decimals,
            "values": series(pick),
        }

    def source(workbook: str, table: str) -> dict[str, str]:
        return {**sources[workbook], "table": table}

    def city(value: float, **extra: Any) -> dict[str, Any]:
        return {"label": "Asunción", "value": value, **extra}

    def add(**arguments: Any) -> None:
        values = arguments["values"]
        missing = {UNINHABITED_CODE: "uninhabited", **arguments.pop("missing", {})}
        arguments.setdefault(
            "breaks", quantile_breaks(values.values(), decimals=arguments["decimals"])
        )
        indicators.append(
            build_indicator(
                geography=GEOGRAPHY,
                year=CENSUS_YEAR,
                missing=missing,
                **{"basis": "census", **arguments},
            )
        )

    indicators: list[dict[str, Any]] = []

    population = tables.population
    total, men, women, median = tables.population_city
    population_source = source("population", "Cuadro 1.1")
    sex_details = [
        detail("men", "Men", "people", 0, lambda code: population[code][1]),
        detail("women", "Women", "people", 0, lambda code: population[code][2]),
    ]
    add(
        indicator_id="median-age",
        label="Median age",
        description="Age that splits the residents into two halves of equal size.",
        theme="population",
        unit="years",
        decimals=0,
        source=population_source,
        values=series(lambda code: rounded(population[code][3])),
        reference=city(rounded(median)),
        details=[
            detail("residents", "Residents", "people", 0, lambda code: population[code][0]),
            *sex_details,
        ],
    )
    add(
        indicator_id="population-total",
        label="Residents",
        description="People counted in the census, all ages.",
        theme="population",
        unit="people",
        decimals=0,
        source=population_source,
        values=series(lambda code: population[code][0]),
        breaks=[3000, 5000, 7500, 12000],
        reference=city(total),
        details=sex_details,
        notes=["A count, not a density: large neighborhoods can hold more people."],
    )
    add(
        indicator_id="sex-ratio",
        label="Men per 100 women",
        description="Number of male residents for every 100 female residents.",
        theme="population",
        unit="men_per_100_women",
        decimals=1,
        source=population_source,
        values=series(lambda code: percent(population[code][1], population[code][2])),
        breaks=[80, 85, 90, 100],
        reference=city(percent(men, women)),
        details=sex_details,
    )

    poverty = tables.poverty
    rate, low, high = tables.poverty_city
    add(
        indicator_id="monetary-poverty-rate",
        label="Monetary poverty rate",
        description=(
            "Estimated share of residents whose household income is below the poverty line."
        ),
        theme="income-poverty",
        group="Monetary poverty",
        unit="percent",
        decimals=2,
        basis="model_estimate",
        source=source("poverty", "Cuadro 2"),
        values=series(lambda code: rounded(poverty[code][0])),
        breaks=POVERTY_BREAKS,
        reference=city(rounded(rate), interval=[rounded(low), rounded(high)]),
        intervals={
            code: [rounded(values[1]), rounded(values[2])]
            for code, values in poverty.items()
        },
        interval_label="Confidence limits",
        notes=[
            (
                "Estimate, not a count. INE models it from the 2022 census and the 2023 "
                "household survey (EPHC). Classes are the ranges INE publishes."
            ),
            (
                "Compare the confidence limits before ranking neighborhoods. INE publishes "
                "some lower limits below zero, which the model allows; read those as zero."
            ),
            (
                "Leaves out the indigenous population, people in collective dwellings, and "
                "people without a dwelling."
            ),
        ],
    )

    ipm = tables.ipm
    ipm_source = source("ipm", "Cuadro 4")
    no_poor = {code: "not_applicable" for code, values in ipm.items() if values[0] == 0}
    ipm_notes = [
        IPM_COVERAGE,
        "Census measure. It is not comparable with the yearly IPM from the household survey.",
    ]
    flag_note = (
        f"The intensity is flagged where it describes fewer than {MIN_RATE_BASE} poor residents. "
        "INE does not publish that number. We estimate it as the rate (H) times the people the "
        "IPM covers, a base we infer from INE's published rates."
    )

    def intensity(code: str) -> float | int | None:
        return None if code in no_poor else rounded(ipm[code][1])

    intensity_detail = detail("intensity", "Average intensity (A)", "percent", 1, intensity)
    poor_detail = detail(
        "poor-residents",
        "Poor residents (our estimate)",
        "people",
        0,
        lambda code: poor_residents(ipm[code][0], tables.ipm_covered[code]),
    )
    intensity_row_flag = {**INTENSITY_FLAG, "applies_to": "intensity"}

    add(
        indicator_id="ipm-incidence",
        label="Multidimensional poverty rate (H)",
        description=(
            "Share of the people covered by INE's IPM whose household is deprived in at least "
            "26% of the weighted census indicators."
        ),
        theme="income-poverty",
        group="Multidimensional poverty (IPM)",
        unit="percent",
        decimals=2,
        source=ipm_source,
        values=series(lambda code: rounded(ipm[code][0])),
        reference=city(
            CITY_IPM_INCIDENCE, note="Rounded figure from the INE methodology report."
        ),
        details=[
            intensity_detail,
            detail(
                "index", "IPM (H × A)", "percent", 2, lambda code: rounded(ipm[code][2])
            ),
            poor_detail,
        ],
        reliability=intensity_row_flag,
        notes=[*ipm_notes, flag_note],
    )
    add(
        indicator_id="ipm-intensity",
        label="Intensity of multidimensional poverty (A)",
        description=(
            "Average share of weighted deprivations among multidimensionally poor residents."
        ),
        theme="income-poverty",
        group="Multidimensional poverty (IPM)",
        unit="percent",
        decimals=1,
        source=ipm_source,
        values=series(intensity),
        missing=no_poor,
        notes=[
            *ipm_notes,
            flag_note,
            "Not defined in neighborhoods with no multidimensionally poor residents.",
        ],
        reliability=INTENSITY_FLAG,
        details=[
            detail(
                "incidence",
                "Multidimensional poverty rate (H)",
                "percent",
                2,
                lambda code: rounded(ipm[code][0]),
            ),
            poor_detail,
        ],
    )
    add(
        indicator_id="ipm-index",
        label="Multidimensional poverty index (IPM)",
        description="Poverty rate (H) multiplied by its average intensity (A).",
        theme="income-poverty",
        group="Multidimensional poverty (IPM)",
        unit="percent",
        decimals=2,
        source=ipm_source,
        values=series(lambda code: rounded(ipm[code][2])),
        notes=[*ipm_notes, flag_note],
        reliability=intensity_row_flag,
        details=[
            detail(
                "incidence",
                "Multidimensional poverty rate (H)",
                "percent",
                2,
                lambda code: rounded(ipm[code][0]),
            ),
            intensity_detail,
            poor_detail,
        ],
    )

    def deprivation_rate(item: Deprivation, position: int) -> Callable[[str], float | int]:
        return lambda code: rounded(tables.deprivations[code][item.id][position])

    for item in DEPRIVATIONS:
        add(
            indicator_id=f"deprivation-{item.id}",
            label=item.label,
            description=(
                "Share of the people covered by INE's IPM who live in a household "
                f"{item.description}."
            ),
            theme="income-poverty",
            group=f"IPM deprivations: {item.dimension}",
            unit="percent",
            decimals=1,
            source=source("ipm", "Cuadro 6"),
            values=series(deprivation_rate(item, 0)),
            details=[
                detail(
                    "also-poor",
                    "Deprived and multidimensionally poor",
                    "percent",
                    2,
                    deprivation_rate(item, 1),
                )
            ],
            notes=[
                (
                    "Counts everyone the IPM covers, whether or not they are "
                    f"multidimensionally poor. {IPM_COVERAGE}"
                ),
                *item.notes,
            ],
        )

    attendance = tables.attendance

    def attendance_count(group: str, index: int) -> Callable[[str], int]:
        return lambda code: attendance[code][group][index]

    def answered(counts: tuple[int, int, int, int, int]) -> int:
        return counts[0] - counts[4]

    def not_reported_share(group: str) -> Callable[[str], float | int]:
        return lambda code: percent(attendance[code][group][4], attendance[code][group][0])

    education_source = source("education", "Cuadro A04")
    for group, ages in (
        ("6-14", "ages 6 to 14"),
        ("15-17", "ages 15 to 17"),
        ("18-plus", "ages 18 and over"),
        ("6-plus", "ages 6 and over"),
    ):
        published = tables.attendance_city[group]
        add(
            indicator_id=f"school-attendance-{group}",
            label=f"School attendance, {ages}",
            description=(
                f"Residents {ages.replace('ages', 'aged')} who attend a formal school or "
                "university, as a share of those whose attendance was reported."
            ),
            theme="education",
            group="School attendance",
            unit="percent",
            decimals=1,
            source=education_source,
            values=series(
                lambda code, group=group: percent(
                    attendance[code][group][1], answered(attendance[code][group])
                )
            ),
            reference=city(percent(published[1], answered(published))),
            details=[
                detail(
                    "not-reported",
                    "Attendance not reported",
                    "percent",
                    1,
                    not_reported_share(group),
                ),
                detail("attending", "Attending", "people", 0, attendance_count(group, 1)),
                detail(
                    "reported",
                    "Attendance reported",
                    "people",
                    0,
                    lambda code, group=group: answered(attendance[code][group]),
                ),
                detail(
                    "population", "Whole age group", "people", 0, attendance_count(group, 0)
                ),
            ],
            reliability={
                "detail": "not-reported",
                "limit": NOT_REPORTED_LIMIT,
                "label": f"Attendance not reported for over {NOT_REPORTED_LIMIT}% of the age group",
            },
            warning=(
                f"Leaves out the {percent(published[4], published[0]):.1f}% of the city's age "
                "group whose attendance was not reported."
            ),
            notes=[
                (
                    "Where many people did not report attendance, the rate describes only the "
                    "rest of the age group, who may differ."
                )
            ],
        )
    published = tables.attendance_city["6-plus"]
    add(
        indicator_id="school-attendance-not-reported",
        label="Attendance not reported, ages 6 and over",
        description="Residents aged 6 and over whose school attendance was not reported.",
        theme="education",
        group="Data quality",
        unit="percent",
        decimals=1,
        source=education_source,
        values=series(not_reported_share("6-plus")),
        reference=city(percent(published[4], published[0])),
        details=[
            detail(
                "not-reported", "Not reported", "people", 0, attendance_count("6-plus", 4)
            ),
            detail(
                "population", "Aged 6 and over", "people", 0, attendance_count("6-plus", 0)
            ),
        ],
    )

    disability = tables.disability

    def disabled(index: int) -> Callable[[str], int]:
        return lambda code: disability[code][index]

    def disabled_share(index: int) -> Callable[[str], float | int]:
        return lambda code: percent(disability[code][index], population[code][0])

    city_rate = 100 * tables.disability_city[0] / CITY_POPULATION_5_PLUS
    for index, (suffix, label, meaning) in enumerate(
        (
            ("any", "Any disability", "move, see, hear, or care for themselves"),
            ("motor", "Motor disability", "move"),
            ("visual", "Visual disability", "see"),
            ("hearing", "Hearing disability", "hear"),
            ("self-care", "Self-care disability", "care for themselves"),
        )
    ):
        notes = [
            (
                "INE publishes these counts for ages 5 and over but no neighborhood total for "
                "that age group, so the denominator is residents of all ages (Cuadro 1.1)."
            )
        ]
        if index == 0:
            notes.append(
                f"For the whole city, the rate among residents aged 5 and over is "
                f"{city_rate:.1f}%."
            )
        else:
            notes.append("One person can have more than one type of disability.")
        add(
            indicator_id=f"disability-{suffix}",
            label=f"{label}, share of all residents",
            description=(
                f"Residents aged 5 and over who cannot {meaning}, or do so with great difficulty, "
                "as a share of residents of all ages."
            ),
            theme="disability",
            unit="percent",
            decimals=1,
            source=source("disability", "Cuadro 2"),
            values=series(disabled_share(index)),
            reference=city(percent(tables.disability_city[index], total)),
            details=[
                detail("people", "People aged 5 and over", "people", 0, disabled(index)),
                detail(
                    "residents", "Residents", "people", 0, lambda code: population[code][0]
                ),
            ],
            notes=notes,
        )
    return indicators


def fetch_workbooks(
    download_dir: Path,
    *,
    allow_network: bool,
    workbooks: Mapping[str, Workbook] = WORKBOOKS,
) -> dict[str, dict[str, str]]:
    """Download missing workbooks and return the source fields for each one."""
    download_dir.mkdir(parents=True, exist_ok=True)
    log_path = download_dir / "sources.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else {}
    sources: dict[str, dict[str, str]] = {}
    for key, workbook in workbooks.items():
        path = download_dir / workbook.filename
        if not path.is_file() or workbook.filename not in log:
            if not allow_network:
                msg = f"{path} is not cached and --offline is set. Source: {workbook.url}"
                raise FileNotFoundError(msg)
            import requests

            response = requests.get(workbook.url, timeout=120)
            response.raise_for_status()
            if not response.content.startswith(b"PK"):
                raise RuntimeError(f"{workbook.url} did not return an XLSX file.")
            path.write_bytes(response.content)
            modified = response.headers.get("Last-Modified")
            log[workbook.filename] = {
                "retrieved": date.today().isoformat(),
                "last_modified": (
                    parsedate_to_datetime(modified).date().isoformat() if modified else ""
                ),
            }
            log_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
        sources[key] = {
            "name": workbook.name,
            "table": "",
            "url": workbook.url,
            "publication_url": workbook.publication_url,
            "last_modified": log[workbook.filename]["last_modified"],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return sources


def read_sheets(download_dir: Path) -> dict[str, Rows]:
    import openpyxl

    wanted = {
        "poverty": ("poverty", "Asunción"),
        "ipm": ("ipm", "Asunción"),
        "deprivations": ("ipm", "Tasa de priv_Asun_barrio"),
        "population": ("population", "C1.1_ASUNCIÓN"),
        "education": ("education", "A04"),
        "disability": ("disability", "Cuadro 2"),
    }
    sheets: dict[str, Rows] = {}
    for key, (workbook, sheet) in wanted.items():
        book = openpyxl.load_workbook(
            download_dir / WORKBOOKS[workbook].filename, data_only=True
        )
        sheets[key] = [
            list(row) for row in book[sheet].iter_rows(max_col=17, values_only=True)
        ]
    return sheets


def export_indicators(*, download_dir: Path, allow_network: bool) -> dict[str, Any]:
    sources = fetch_workbooks(download_dir, allow_network=allow_network)
    retrieved = json.loads((download_dir / "sources.json").read_text(encoding="utf-8"))
    codes = area_codes(GEOGRAPHY)
    report = Report()
    tables = parse_tables(read_sheets(download_dir), load_crosswalk(), codes, report)
    indicators = build_indicators(tables, codes, sources)
    publish_indicators(REGION_ID, indicators)

    names = {
        item["code"]: item["label"]
        for item in json.loads(CROSSWALK_PATH.read_text(encoding="utf-8"))["neighborhoods"]
    }
    summary = {
        "geography": GEOGRAPHY,
        "areas": len(codes),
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
        "neighborhoods_without_data": [
            {
                "code": code,
                "name": names[code],
                "indicator": indicator["id"],
                "reason": reason,
            }
            for indicator in indicators
            for code, reason in indicator["missing"].items()
        ],
        "ipm_covered_people": {
            "note": (
                "INE does not publish these bases. Each is the smallest number of people that "
                "turns every published IPM and deprivation rate of the neighborhood into "
                "whole people."
            ),
            "by_code": dict(sorted(tables.ipm_covered.items())),
        },
        "source_corrections": [
            {
                "code": code,
                "name": names[code],
                "table": "Deprivation rates, Cuadro 6",
                "correction": (
                    "INE prints the censored rates of this neighborhood as fractions. "
                    "They are multiplied by 100, which reproduces its published IPM."
                ),
            }
            for code in sorted(CENSORED_RATE_AS_FRACTION)
        ],
        "joins": report.joins,
        "checks": report.checks,
    }
    write_json(indicators_dir(REGION_ID) / "reports" / "ine-asuncion-tables.json", summary)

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
        default=Path(
            os.environ.get("PARAGUAY_INE_INDICATORS_DOWNLOAD_DIR", DEFAULT_DOWNLOAD_DIR)
        ),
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
        print(
            f"  {join['table']}: {join['matched']} of {join['rows']} rows matched; "
            f"no row for {join['neighborhoods_without_row'] or 'none'}"
        )
    for check in summary["checks"]:
        print(f"  {check['check']}: {check['computed']} / {check['published']}")


if __name__ == "__main__":
    main()
