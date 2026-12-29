"""Compare the REDATAM counts with the figures INE published from the same census.

Reads INE's published workbooks and writes ``checks/validation.csv`` (one row per
compared figure) and ``checks/summary.json``. District figures are compared for
every district. The published tables print names only, so each name must match an
official district name inside its department; an unknown spelling stops the run.

Extra dependency: openpyxl. Download the workbooks in ``PUBLISHED_FILES`` into one
folder under the names used there, then::

    python -m scripts.redatam.validate --output data/raw/redatam --published data/raw/ine-published
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import astuple, dataclass, fields
from pathlib import Path
from typing import Any

from scripts.redatam.areas import plain, write_csv
from scripts.redatam.catalog import (
    DEFICIT_FIELDS,
    GOODS,
    TABLES,
    TABLES_BY_ID,
    WORK_AGE_DEFINES,
)
from scripts.redatam.extract import DEFAULT_OUTPUT, read_gzip_json
from scripts.redatam.tables import Key, cells, check_marginals, counts_by_area
from scripts.redatam.tidy import (
    entity_totals,
    persons_by_age,
    read_areas,
    sum_by_district,
)

SITE = "https://www.ine.gov.py"
PUBLISHED_FILES = {
    "pop.xlsx": f"{SITE}/censo2022/documentos/Resultados%20finales_Estructura%20de%20la%20poblacion"
    "%20por%20edad%20y%20sexo_2022.xlsx",
    "housing.xlsx": f"{SITE}/censo2022/documentos/Resultados%20finales_Caracterizacion%20de%20"
    "viviendas%20y%20hogar_2022.xlsx",
    "edu.xlsx": f"{SITE}/Publicaciones/Biblioteca/documento/268/Cuadros%20%20Educaci%C3%B3n_"
    "CNPV%202022.xlsx",
    "nbi.xlsx": f"{SITE}/Publicaciones/Biblioteca/documento/262/Paraguay.Hogares_por_Necesidades_"
    "Basicas_Insatisfechas(NBI).xlsx",
    "mig.xlsx": f"{SITE}/Publicaciones/Biblioteca/documento/279/Cuadros_de_Migracion.xlsx",
    "labor.xlsx": f"{SITE}/Publicaciones/Biblioteca/documento/281/Datos%20de%20%20Actividad%20"
    "Laboral.xlsx",
}

DEPARTMENTS = (
    "Asunción", "Concepción", "San Pedro", "Cordillera", "Guairá", "Caaguazú", "Caazapá",
    "Itapúa", "Misiones", "Paraguarí", "Alto Paraná", "Central", "Ñeembucú", "Amambay",
    "Canindeyú", "Presidente Hayes", "Boquerón", "Alto Paraguay",
)

# "Déficit habitacional" 2022 report, table of occupied private dwellings by type of
# deficit and department (page 30). Columns follow DEFICIT_FIELDS.
PUBLISHED_DEFICIT = {
    "00": (9904, 37903, 1356, 34583, 1964), "01": (3453, 38626, 388, 35367, 2871),
    "02": (3701, 85885, 353, 79442, 6090), "03": (2856, 33025, 1492, 29048, 2485),
    "04": (2470, 37555, 261, 35323, 1971), "05": (7238, 96867, 391, 91231, 5245),
    "06": (1727, 35313, 91, 33090, 2132), "07": (5057, 88617, 711, 83720, 4186),
    "08": (1042, 15398, 386, 14214, 798), "09": (2050, 27932, 868, 25321, 1743),
    "10": (15678, 155146, 766, 147172, 7208), "11": (36010, 209353, 7536, 187243, 14574),
    "12": (1375, 16225, 143, 15424, 658), "13": (5445, 38619, 123, 36403, 2093),
    "14": (3105, 47615, 129, 44493, 2993), "15": (3877, 24011, 195, 21270, 2546),
    "16": (2618, 16640, 7, 15275, 1358), "17": (1072, 3804, 3, 3386, 415),
}


class PublishedTableError(ValueError):
    """A published workbook does not have the expected rows."""


@dataclass(frozen=True)
class Check:
    table: str
    level: str
    area_code: str
    measure: str
    extracted: float
    published: float
    source: str
    tolerance: float = 0.0

    @property
    def difference(self) -> float:
        return round(self.extracted - self.published, 6)

    @property
    def passed(self) -> bool:
        return abs(self.difference) <= self.tolerance


def number(value: Any) -> float:
    """Published zero cells are written as a dash."""
    if value is None or (isinstance(value, str) and value.strip() in {"", "-", "–"}):
        return 0.0
    return float(value)


def published_rows(
    rows: Iterable[Sequence[Any]],
    names: Mapping[str, str],
    columns: Sequence[int],
    aliases: Mapping[str, str] | None = None,
) -> dict[str, list[float]]:
    """District code -> figures, for one department table. ``names`` is plain name -> code."""
    aliases = aliases or {}
    found: dict[str, list[float]] = {}
    started = False
    for row in rows:
        label = str(row[1]).strip() if len(row) > 1 and row[1] is not None else ""
        if not started:
            started = label.lower() == "total"
            continue
        # The migration workbook ends with people whose usual district is unknown.
        if not label or plain(label) == plain("Distrito no informado"):
            continue
        # The labor workbook lists the districts again after "Urbana" and "Rural".
        if label.startswith(("Fuente", "(", "Nota", "Urbana")):
            break
        key = aliases.get(plain(label), plain(label))
        if key not in names:
            raise PublishedTableError(f"No official district is called {label!r}")
        found[names[key]] = [number(row[column]) for column in columns]
    if set(found) != set(names.values()):
        raise PublishedTableError(f"Districts absent: {sorted(set(names.values()) - set(found))}")
    return found


Selector = Callable[[Key], bool]


def pick(counts: Mapping[Key, int], selector: Selector) -> int:
    return sum(count for key, count in counts.items() if selector(key))


class Extracted:
    """District and national counts of any raw table, summed from barrios."""

    def __init__(self, raw: Path) -> None:
        self.raw = raw
        self._cache: dict[str, dict[str, Counter[Key]]] = {}

    def districts(self, table_id: str) -> dict[str, Counter[Key]]:
        if table_id not in self._cache:
            scope = "asuncion" if TABLES_BY_ID[table_id].in_geoportal else "national"
            payload = read_gzip_json(self.raw / scope / f"{table_id}.json.gz")["tables"]
            barrios = counts_by_area(payload["BYBARRIO"])
            self._cache[table_id] = sum_by_district(
                {f"{code:07d}": counts for code, counts in barrios.items()}
            )
        return self._cache[table_id]

    def total(self, table_id: str, selector: Selector) -> int:
        return sum(pick(counts, selector) for counts in self.districts(table_id).values())


def everything(_: Key) -> bool:
    return True


def one_of(*codes: int) -> Selector:
    return lambda key: key[0] in codes


def adults(*codes: int) -> Selector:
    return lambda key: key[0] in codes and key[1] >= 3


def aged_5(*codes: int) -> Selector:
    return lambda key: key[0] in codes and key[1] >= 2


def aged_15_working(*codes: int) -> Selector:
    return lambda key: key[0] in codes and key[1] == 2


def aged_15(key: Key) -> bool:
    return key[1] == 2


# Published column -> selector, by table, for the department worksheets.
EDUCATION_LEVELS = {3: 1, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 2, 10: 9}
DWELLING_TYPES = {3: 11, 4: 16, 5: 13, 6: 12, 7: 14, 8: 15}
TIC_COLUMNS = {2: "V1401", 3: "V1402", 4: "V1412", 5: "V1413", 6: "V1414"}
COMFORT_COLUMNS = {
    2: "V1403", 3: "V1404", 4: "V1405", 5: "V1406", 6: "V1407", 7: "VEH", 8: "V1411", 9: "V1415",
}
NBI_COLUMNS = {
    3: "nbi-any", 4: "nbi-dwelling-quality", 5: "nbi-sanitation", 6: "nbi-education",
    7: "nbi-subsistence",
}

# Published spellings that differ from the official district list by more than accents.
DISTRICT_ALIASES = {
    plain("Tte. 1ro Manuel Irala Fernández"): plain("Tte. 1° Manuel Irala Fernández"),
}


def deficit_by_district(raw: Path) -> dict[str, dict[str, int]]:
    tables = read_gzip_json(raw / "district" / "district-housing-deficit.json.gz")["tables"]
    return {
        row["values"][0]: dict(
            zip(DEFICIT_FIELDS, (int(value) for value in row["values"][2:]), strict=True)
        )
        for row in tables["DEFICIT"]["data"]
    }


def compare(output: Path, published: Path) -> list[Check]:
    import openpyxl

    raw = output / "raw"
    books = {
        name: openpyxl.load_workbook(published / name, read_only=True, data_only=False)
        for name in PUBLISHED_FILES
    }
    sheets: dict[tuple[str, str], list[tuple[Any, ...]]] = {}

    def rows(book: str, sheet: str) -> list[tuple[Any, ...]]:
        key = (book, sheet)
        if key not in sheets:
            names = {name.strip(): name for name in books[book].sheetnames}
            sheets[key] = list(books[book][names[sheet]].iter_rows(values_only=True))
        return sheets[key]

    def labelled(book: str, sheet: str, label: str, column: int) -> float:
        for row in rows(book, sheet):
            if len(row) > column and row[1] and plain(str(row[1])).startswith(plain(label)):
                return number(row[column])
        raise PublishedTableError(f"{book} {sheet} has no row {label!r}")

    data = Extracted(raw)
    controls = {
        name: {f"{code:04d}": counts for code, counts in counts_by_area(table).items()}
        for name, table in read_gzip_json(
            raw / "district" / "control-dwelling-goods.json.gz"
        )["tables"].items()
    }
    residence = read_gzip_json(raw / "district" / "control-usual-residence.json.gz")["tables"]
    birthplace = {
        f"{code:04d}": counts for code, counts in counts_by_area(residence["BIRTHPLACE"]).items()
    }
    moved = {
        f"{code:04d}": counts
        for code, counts in counts_by_area(residence["RESIDENCE2017"]).items()
    }

    checks: list[Check] = []

    def add(
        table: str, level: str, area: str, measure: str, extracted: float, value: float,
        source: str, tolerance: float = 0.0,
    ) -> None:
        checks.append(Check(table, level, area, measure, extracted, value, source, tolerance))

    names_by_department: dict[str, dict[str, str]] = defaultdict(dict)
    for area in read_areas(output):
        names_by_department[area["department_code"]][plain(area["district_name"])] = area[
            "district_code"
        ]

    def by_district(book: str, sheet: str, department: str, columns: Sequence[int]):
        return published_rows(
            rows(book, sheet), names_by_department[department], columns, DISTRICT_ALIASES
        )

    for index, department in enumerate(DEPARTMENTS):
        code = f"{index:02d}"
        if code == "00":
            continue
        housing = f"{department} {index + 2}"
        education = f"Cuadro {index + 3}"
        sheet = f"C1.{index + 1}_{department.upper()}"
        for district, values in by_district("pop.xlsx", sheet, code, (3, 4)).items():
            counts = data.districts("age-sex")[district]
            for measure, sex, value in (("men", 1, values[0]), ("women", 6, values[1])):
                add("age-sex", "district", district, measure,
                    pick(counts, lambda key, sex=sex: key[1] == sex), value, f"pop {sheet}")

        # The housing workbook has no sheets for Alto Paraguay.
        if f"{housing}.1" in {name.strip() for name in books["housing.xlsx"].sheetnames}:
            columns = list(DWELLING_TYPES)
            table = by_district("housing.xlsx", f"{housing}.1", code, columns)
            for district, values in table.items():
                for column, value in zip(columns, values, strict=True):
                    kind = DWELLING_TYPES[column]
                    add("dwelling-type", "district", district, f"occupied, type {kind}",
                        controls["DTYPE"][district][(1, kind)], value, f"housing {housing}.1")
            table = by_district("housing.xlsx", f"{housing}.2", code, (4,))
            for district, values in table.items():
                add("sanitation", "district", district, "dwellings with sewer or cesspit",
                    controls["DDRAIN"][district][(1,)], values[0], f"housing {housing}.2")
            for suffix, goods in (("4", TIC_COLUMNS), ("5", COMFORT_COLUMNS)):
                table = by_district("housing.xlsx", f"{housing}.{suffix}", code, list(goods))
                for district, values in table.items():
                    for variable, value in zip(goods.values(), values, strict=True):
                        name = GOODS.get(variable, "car_truck_or_pickup")
                        add("durable-goods", "district", district, f"dwellings with {name}",
                            controls[f"D{variable}"][district][(1,)], value,
                            f"housing {housing}.{suffix}")

        columns = list(EDUCATION_LEVELS)
        for district, values in by_district("edu.xlsx", f"{education}.2", code, columns).items():
            levels = data.districts("education-level")[district]
            for column, value in zip(columns, values, strict=True):
                level = EDUCATION_LEVELS[column]
                add("education-level", "district", district, f"ages 5+, level {level}",
                    pick(levels, aged_5(level)), value, f"edu {education}.2")
        table = by_district("edu.xlsx", f"{education}.3", code, (4, 8, 5, 9, 6, 10, 11))
        for district, values in table.items():
            source = f"edu {education}.3"
            literacy = data.districts("literacy")[district]
            for offset, (measure, answer) in enumerate(
                (("literate", 1), ("illiterate", 6), ("not reported", 9))
            ):
                add("literacy", "district", district, f"ages 15+, {measure}",
                    pick(literacy, adults(answer)), values[2 * offset] + values[2 * offset + 1],
                    source)
            add("years-of-study", "district", district, "ages 15+, mean years",
                mean_years(data.districts("years-of-study")[district]), values[6], source, 0.0005)

        sheet = f"Cuadro {index + 4}.1 {department}"
        for district, values in by_district("labor.xlsx", sheet, code, (3, 4, 5)).items():
            activity = data.districts("activity-condition")[district]
            for measure, codes, value in (
                ("in the labor force", (1, 2), values[0]),
                ("outside the labor force", (3,), values[1]),
                ("not reported", (9,), values[2]),
            ):
                add("activity-condition", "district", district, measure,
                    pick(activity, aged_15_working(*codes)), value, f"labor {sheet}")

        sheet = f"Cuadro {index + 7}.1"
        for district, values in by_district("mig.xlsx", sheet, code, (3, 4, 5, 6)).items():
            for answer, value in zip((1, 2, 3, 9), values, strict=True):
                add("birthplace", "district", district,
                    f"residents wherever counted, answer {answer}",
                    birthplace.get(district, Counter())[(answer,)], value, f"mig {sheet}")
        sheet = f"Cuadro {index + 7}.2"
        for district, values in by_district("mig.xlsx", sheet, code, (2, 3)).items():
            counts = moved.get(district, Counter())
            add("residence-department-2017", "district", district, "same department",
                pick(counts, one_of(index)), values[0], f"mig {sheet}")
            add("residence-department-2017", "district", district, "other department",
                pick(counts, lambda key, index=index: key[0] < 88 and key[0] != index),
                values[1], f"mig {sheet}")

    compare_nbi(rows("nbi.xlsx", "NBI"), names_by_department, data, add)
    compare_city_and_country(labelled, data, controls, birthplace, residence, raw, add)

    deficit: dict[str, Counter[str]] = defaultdict(Counter)
    for district, values in deficit_by_district(raw).items():
        deficit[district[:2]].update(values)
    for department, values in PUBLISHED_DEFICIT.items():
        for name, value in zip(DEFICIT_FIELDS, values, strict=True):
            add("district-housing-deficit", "department", department, DEFICIT_FIELDS[name][0],
                deficit[department][name], value, "deficit report p. 30")
    return checks


def mean_years(counts: Mapping[Key, int]) -> float:
    """Mean years of study at ages 15 and over among persons who reported them."""
    reported = {
        key: count for key, count in counts.items() if key[1] >= 3 and key[0] not in (88, 99)
    }
    total = sum(reported.values())
    return sum(key[0] * count for key, count in reported.items()) / total if total else 0.0


def compare_nbi(
    sheet: list[tuple[Any, ...]],
    names_by_department: Mapping[str, Mapping[str, str]],
    data: Extracted,
    add: Callable[..., None],
) -> None:
    department = ""
    for row in sheet[8:]:
        label = str(row[1]).strip() if row[1] else ""
        if not label or label.startswith("Total"):
            continue
        if label.startswith(("Fuente", "(", "Nota")):
            break
        if label.startswith("Departamento "):
            name = plain(label.removeprefix("Departamento "))
            department = f"{[plain(item) for item in DEPARTMENTS].index(name):02d}"
            continue
        name = DISTRICT_ALIASES.get(plain(label), plain(label))
        code = "0000" if label == "Asunción" else names_by_department[department].get(name)
        if code is None:
            raise PublishedTableError(f"NBI table: no official district is called {label!r}")
        for column, table_id in NBI_COLUMNS.items():
            counts = data.districts(table_id)[code]
            add(table_id, "district", code, "households", counts.total(), number(row[2]), "nbi 1")
            share = pick(counts, one_of(1)) / counts.total() * 100
            add(table_id, "district", code, "percent with the need", share, number(row[column]),
                "nbi 1", 0.0005)


def compare_city_and_country(
    labelled: Callable[[str, str, str, int], float],
    data: Extracted,
    controls: Mapping[str, Mapping[str, Counter[Key]]],
    birthplace: Mapping[str, Counter[Key]],
    residence: Mapping[str, Any],
    raw: Path,
    add: Callable[..., None],
) -> None:
    """Asunción and national figures, and the published universe behind every table."""
    city = {table.id: data.districts(table.id)["0000"] for table in TABLES}
    ages = persons_by_age(raw)
    totals = entity_totals(raw)

    def city_check(table: str, measure: str, extracted: float, value: float, source: str,
                   tolerance: float = 0.0) -> None:
        add(table, "city", "0000", measure, extracted, value, source, tolerance)

    def national(table: str, measure: str, extracted: float, value: float, source: str,
                 tolerance: float = 0.0) -> None:
        add(table, "national", "", measure, extracted, value, source, tolerance)

    for sheet, scope, report, counts in (
        ("Cuadro 3", "city", city_check, lambda table, rule: pick(city[table], rule)),
        ("Cuadro 2", "national", national, data.total),
    ):
        for label, level in (("Ninguno", 1), ("Educación inicial", 3),
                             ("Educación primaria 1", 4), ("Educación primaria 3", 5),
                             ("Educación secundaria", 6), ("Educación terciaria", 7),
                             ("Otros programas", 2), ("No informado", 9)):
            report("education-level", f"ages 5+, level {level}",
                   counts("education-level", aged_5(level)),
                   labelled("edu.xlsx", sheet, label, 2), f"edu {sheet}")
        report("literacy-by-grade", "ages 15+, below second grade",
               counts("literacy-by-grade", one_of(1)),
               labelled("edu.xlsx", sheet, "Población de 15 y más años de edad que tiene menos", 2),
               f"edu {sheet}")
        years: Counter[Key] = Counter()
        for code, item in data.districts("years-of-study").items():
            if scope == "national" or code == "0000":
                years.update(item)
        report("years-of-study", "ages 15+, mean years", mean_years(years),
               labelled("edu.xlsx", sheet, "Promedio de años de estudio", 2), f"edu {sheet}",
               0.0005)
    national("literacy", "ages 15+, illiterate", data.total("literacy", adults(6)),
             labelled("edu.xlsx", "Cuadro 2", "Población analfabeta", 2), "edu Cuadro 2")
    for label, answer in (("Alfabeta", 1), ("Analfabeta", 6), ("No informado", 9)):
        city_check("literacy", f"ages 15+, answer {answer}", pick(city["literacy"], adults(answer)),
                   labelled("edu.xlsx", "Cuadro 3.2", label, 2), "edu Cuadro 3.2")

    # Asunción housing, from the published 2.x sheets.
    types = controls["DTYPE"]["0000"]
    for kind, value in {11: 100744, 16: 3772, 13: 16545, 12: 7643, 14: 383, 15: 719}.items():
        city_check("dwelling-type", f"occupied, type {kind}", types[(1, kind)], value,
                   "housing Asunción 2.1")
    for table, codes, label in (
        ("water-source", (1, 2, 3, 4), "Agua corriente"),
        ("waste-disposal", (2,), "Recolección de basuras"),
        ("electricity", (1, 8, 9), "Energía eléctrica"),
    ):
        city_check(table, label, pick(city[table], one_of(*codes)),
                   labelled("housing.xlsx", "Asunción 2.2", label, 2), "housing Asunción 2.2")
    city_check("sanitation", "dwellings with sewer or cesspit", controls["DDRAIN"]["0000"][(1,)],
               labelled("housing.xlsx", "Asunción 2.2", "Desagüe sanitario", 2),
               "housing Asunción 2.2")
    for variable, value in {
        "V1401": 119368, "V1402": 108843, "V1412": 74533, "V1413": 38703, "V1414": 102853,
        "V1403": 102805, "V1404": 49873, "V1405": 94006, "V1406": 54187, "V1407": 26495,
        "VEH": 77570, "V1411": 86030, "V1415": 105256,
    }.items():
        name = GOODS.get(variable, "car_truck_or_pickup")
        city_check("durable-goods", f"dwellings with {name}", controls[f"D{variable}"]["0000"][(1,)],
                   value, "housing Asunción 2.4 and 2.5")
    for answer, value in {1: 303874, 2: 98255, 3: 19437, 9: 21275}.items():
        city_check("birthplace", f"residents wherever counted, answer {answer}",
                   birthplace["0000"][(answer,)], value, "mig Cuadro 7.1")
    for measure, codes, value in (("employed", (1,), 264603), ("unemployed", (2,), 4867),
                                  ("outside the labor force", (3,), 104136),
                                  ("not reported", (9,), 6)):
        city_check("activity-condition", measure,
                   pick(city["activity-condition"], aged_15_working(*codes)), value, "labor Cuadro 4.1")

    national_lists(labelled, data, residence, national)

    # Universe of every table against the published size of that universe.
    occupied = {"city": 129806, "national": 1749336}
    households = {"city": 133620, "national": 1770885}
    nbi = {"city": 133600, "national": 1770755}
    employed = {"city": 264603, "national": 2948781}
    adults_15 = {"city": 373612, "national": 4580873}
    everyone = {"city": 462241, "national": 6109903}
    published: dict[str, dict[str, int]] = {}
    for table in TABLES:
        if table.id in ("dwelling-type", "dwelling-occupancy", "area", "household-size",
                        "households-by-children", "children-ever-born"):
            continue
        if table.entity == "VIVIENDA":
            published[table.id] = occupied
        elif table.id in ("household-type", "household-head-sex"):
            published[table.id] = households
        elif table.entity == "HOGAR":
            published[table.id] = nbi
        elif table.id == "activity-condition" or table.min_age == 15:
            published[table.id] = adults_15
        elif table.defines == WORK_AGE_DEFINES:
            published[table.id] = employed
        elif table.entity == "PERSONA" and table.min_age == 0:
            published[table.id] = everyone
    for table_id, expected in published.items():
        labor = TABLES_BY_ID[table_id].defines == WORK_AGE_DEFINES
        rule = aged_15 if labor else everything
        city_check(table_id, "universe", pick(city[table_id], rule), expected["city"], "universe")
        if not TABLES_BY_ID[table_id].in_geoportal:
            national(table_id, "universe", data.total(table_id, rule), expected["national"],
                     "universe")
    five = {"city": 436289, "national": 5644232}
    for scope, expected in five.items():
        extracted = sum(
            count for code, item in ages.items() for (_, age), count in item.items()
            if age >= 5 and (scope == "national" or code.startswith("0000"))
        )
        (city_check if scope == "city" else national)(
            "base-ages", "persons aged 5 and over", extracted, expected, "edu Cuadro 2 and 3"
        )
    national("base-totals", "persons", sum(totals["PERSONA"].values()), 6109903, "pop C1")


def national_lists(
    labelled: Callable[[str, str, str, int], float],
    data: Extracted,
    residence: Mapping[str, Any],
    national: Callable[..., None],
) -> None:
    """Occupation, industry, and country of birth: match categories by published total."""
    for table_id, sheet, labels in (
        ("occupation", "Cuadro 3", {
            1: "Directores y gerentes", 2: "Profesionales científicos", 3: "Técnicos y prof",
            4: "Personal de apoyo", 5: "Trabajadores de los servicios", 6: "Agricultores",
            7: "Oficiales, operarios", 8: "Operadores de instalaciones", 9: "Ocupaciones elem",
            10: "Ocupaciones militares",
        }),
        ("industry", "Cuadro 4", {
            1: "Agricultura", 2: "Explotación de minas", 3: "Industria Manufacturera",
            4: "Suministro de electricidad", 5: "Suministro de agua", 6: "Construcción",
            7: "Comercio al por mayor", 8: "Transporte", 9: "Alojamiento", 10: "Información",
            11: "Actividades financieras", 12: "Actividades inmobiliarias",
            13: "Actividades profesionales", 14: "Actividades administrativas",
            15: "Administración pública", 16: "Enseñanza", 17: "Salud humana", 18: "Arte",
            19: "Otras actividades de servicios", 20: "Actividades de los hogares",
            21: "Actividades de organizaciones", 99: "Actividad no especificada",
        }),
    ):
        for code, label in labels.items():
            national(table_id, label, data.total(table_id, aged_15_working(code)),
                     labelled("labor.xlsx", sheet, label, 2), f"labor {sheet}")
    countries: Counter[int] = Counter()
    for (department, country), count in cells(residence["COUNTRY"]):
        # 88 is people who live abroad and 99 is an unknown usual residence.
        if department < 88:
            countries[country] += count
    names = {
        plain(str(label)): int(code)
        for code, label in zip(
            residence["COUNTRY"]["metadata"]["dimensions"][1]["values"],
            residence["COUNTRY"]["metadata"]["dimensions"][1]["labels"],
            strict=True,
        )
    }
    for label in ("Argentina", "Brasil", "Bolivia", "Chile", "Uruguay", "Perú", "Colombia",
                  "Venezuela", "Estados Unidos", "Alemania", "España"):
        code = next((code for name, code in names.items() if name.startswith(plain(label))), None)
        national("birth-country", f"usual residents born in {label}",
                 countries[code] if code is not None else 0,
                 labelled("mig.xlsx", "Cuadro 6", label, 2), "mig Cuadro 6")


def compare_scopes(raw: Path) -> list[str]:
    """The Asunción pass must equal the Asunción part of the national pass."""
    problems = []
    for table in TABLES:
        city = read_gzip_json(raw / "asuncion" / f"{table.id}.json.gz")["tables"]
        problems += [
            f"{table.id}: {item}" for item in check_marginals(city["BYBARRIO"], city["OVERALL"])
        ]
        if table.in_geoportal:
            continue
        country = read_gzip_json(raw / "national" / f"{table.id}.json.gz")["tables"]
        city_counts = counts_by_area(city["BYBARRIO"])
        country_counts = {
            code: counts for code, counts in counts_by_area(country["BYBARRIO"]).items()
            if code < 100000
        }
        if city_counts != country_counts:
            problems.append(table.id)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--published", type=Path, required=True)
    args = parser.parse_args(argv)
    for name, url in PUBLISHED_FILES.items():
        if not (args.published / name).exists():
            parser.error(f"{args.published / name} is missing. Download {url}")

    checks = compare(args.output, args.published)
    names = [item.name for item in fields(Check)]
    write_csv(
        args.output / "checks" / "validation.csv",
        [*names, "difference", "passed"],
        (
            dict(zip(names, astuple(check), strict=True))
            | {"difference": check.difference, "passed": check.passed}
            for check in checks
        ),
    )
    grouped: dict[str, dict[str, Any]] = {}
    for check in checks:
        entry = grouped.setdefault(
            f"{check.table} / {check.level}",
            {"compared": 0, "equal": 0, "largest_difference": 0.0},
        )
        entry["compared"] += 1
        entry["equal"] += check.passed
        if abs(check.difference) > abs(entry["largest_difference"]) and not check.passed:
            entry["largest_difference"] = check.difference
    summary = {
        "compared": len(checks),
        "equal": sum(check.passed for check in checks),
        "asuncion_pass_differs_from_national_pass": compare_scopes(args.output / "raw"),
        "tables_without_any_published_control": sorted(
            set(TABLES_BY_ID) - {check.table for check in checks}
        ),
        "by_table": grouped,
        "published_files": PUBLISHED_FILES,
    }
    path = args.output / "checks" / "summary.json"
    path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "published_files"},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
