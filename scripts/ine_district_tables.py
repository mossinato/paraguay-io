"""Read the INE 2022 tables that publish figures by district.

INE splits most tables into one sheet per department plus a transposed sheet
for Asunción. Each reader checks the title and the column headers, resolves the
printed names to official codes, and returns one ``Table`` with districts,
department totals, and the national total. ``add_table_checks`` compares the
three levels. Any difference stops the export.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from district_codes import DistrictCodes, clean_name
from export_asuncion_indicators import (
    DEPRIVATIONS,
    IPM_IDENTITY_TOLERANCE,
    POVERTY_BREAKS,
    POVERTY_RANGES,
    Report,
    SourceTableError,
    number,
)
from fetch_ine_census_population import DEPARTMENT_CODES, normalize_label

CAPITAL = "0000"
Numbers = tuple[float | None, ...]
Row = Sequence[Any]

# Header names INE uses for a department besides its own name.
DEPARTMENT_ALIASES = {"PDTE HAYES": "15", "CIUDAD DEL ESTE": "10"}
INTERIOR = [code for code in DEPARTMENT_CODES.values() if code != "00"]

# INE's Cuadro 5 of the IPM annex misplaces the censored rates of three
# districts. The weighted censored rates must equal the published IPM. Acahay's
# rows hold the rates of Caapucú (they reproduce its IPM), Caapucú's rows repeat
# those of Caballero, and Nueva Londres' reproduce no IPM at any scale.
CENSORED_RATES_FROM: dict[str, str | None] = {"0508": None, "0902": None, "0903": "0902"}


@dataclass
class Table:
    """Values by district code, by department code, and for the country."""

    name: str
    columns: tuple[str, ...]
    districts: dict[str, Numbers] = field(default_factory=dict)
    departments: dict[str, Numbers] = field(default_factory=dict)
    national: Numbers | None = None
    # Published rows that belong to no district, such as "Distrito no informado".
    unassigned: dict[str, Numbers] = field(default_factory=dict)

    def column(self, name: str) -> dict[str, float | None]:
        index = self.columns.index(name)
        return {code: values[index] for code, values in self.districts.items()}

    def total(self, name: str) -> float:
        value = self.national[self.columns.index(name)] if self.national else None
        if value is None:
            raise SourceTableError(f"{self.name}: no national value for {name}.")
        return value


class Workbooks:
    """Cached sheets by workbook key and sheet name, ignoring stray spaces."""

    def __init__(self, paths: Mapping[str, Path]) -> None:
        self._paths = paths
        self._sheets: dict[str, dict[str, list[Row]]] = {}

    def _load(self, workbook: str) -> dict[str, list[Row]]:
        if workbook not in self._sheets:
            import openpyxl

            book = openpyxl.load_workbook(self._paths[workbook], data_only=True)
            self._sheets[workbook] = {
                clean_name(item.title): [
                    tuple(row) for row in item.iter_rows(max_col=40, values_only=True)
                ]
                for item in book.worksheets
            }
        return self._sheets[workbook]

    def rows(self, workbook: str, sheet: str) -> list[Row]:
        sheets = self._load(workbook)
        if sheet not in sheets:
            raise SourceTableError(f"{workbook}: sheet {sheet!r} not found.")
        return sheets[sheet]

    def find(self, workbook: str, *, prefix: str = "", suffix: str = "") -> str:
        """The only sheet whose name starts with ``prefix`` and ends with ``suffix``."""
        names = [
            name
            for name in self._load(workbook)
            if name.startswith(prefix) and name.endswith(suffix)
        ]
        if len(names) != 1:
            raise SourceTableError(
                f"{workbook}: {len(names)} sheets match {prefix!r} and {suffix!r}."
            )
        return names[0]


def header_text(value: Any) -> str:
    """Header without its footnote mark or letter case: 'Alfabeta (a)' is 'alfabeta'."""
    return re.sub(r"\s*\([a-zA-Z*]\)$", "", clean_name(value)).lower()


def require_layout(
    where: str, rows: Sequence[Row], title: str, headers: Mapping[int, str]
) -> None:
    """Check the title, and that each column carries its header above the body."""
    if not any(title.lower() in clean_name(cell).lower() for row in rows[:4] for cell in row):
        raise SourceTableError(f"{where}: title {title!r} not found.")
    for column, expected in headers.items():
        found = {header_text(row[column]) for row in rows[3:8]}
        if expected.lower() not in found:
            raise SourceTableError(
                f"{where}: column {column} should be {expected!r}, found {sorted(found)}."
            )


def read_numbers(row: Row, columns: Iterable[int], *, dash_is_zero: bool = False) -> Numbers:
    values: list[float | None] = []
    for column in columns:
        cell = row[column]
        if dash_is_zero and clean_name(cell) == "-":
            cell = 0
        values.append(number(cell))
    return tuple(values)


def body(rows: Sequence[Row], first: int = 5) -> list[Row]:
    """Named rows with at least one figure, up to the source note."""
    result: list[Row] = []
    for row in rows[first:]:
        name = clean_name(row[1])
        if name.startswith("Fuente"):
            return result
        if name and any(number(cell) is not None or clean_name(cell) == "-" for cell in row[2:]):
            result.append(row)
    raise SourceTableError("The table has no closing source note.")


def labeled_values(where: str, rows: Sequence[Row], labels: Sequence[str], column: int) -> Numbers:
    """Read a transposed table: one figure per row label."""
    found: dict[str, float | None] = {}
    for row in body(rows, 4):
        found.setdefault(header_text(row[1]), number(row[column]))
    missing = [label for label in labels if found.get(label.lower()) is None]
    if missing:
        raise SourceTableError(f"{where}: rows not found: {missing}.")
    return tuple(found[label.lower()] for label in labels)


def department_from_header(name: str) -> str | None:
    label = re.sub("^(DEPARTAMENTO|DPTO) ", "", normalize_label(name))
    return DEPARTMENT_CODES.get(label) or DEPARTMENT_ALIASES.get(label)


class Reader:
    """Read every district table from the cached INE workbooks."""

    def __init__(self, books: Workbooks, codes: DistrictCodes, report: Report) -> None:
        self.books = books
        self.codes = codes
        self.report = report

    def _joined(self, table: Table, *, without: Sequence[str] = ()) -> Table:
        """Record the join and require every district except ``without``."""
        absent = sorted(set(self.codes.labels) - set(table.districts))
        if absent != sorted(without):
            raise SourceTableError(f"{table.name}: districts without a row: {absent}.")
        self.report.joins.append(
            {
                "table": table.name,
                "matched": len(table.districts),
                "unmatched_table_names": [],
                "districts_without_row": absent,
                "rows_outside_districts": sorted(table.unassigned),
            }
        )
        return table

    def _add(self, table: Table, department: str, row: Row, values: Numbers) -> None:
        code = self.codes.resolve(department, row[1])
        if code in table.districts:
            raise SourceTableError(f"{table.name}: {code} appears twice.")
        table.districts[code] = values

    def by_department(
        self,
        name: str,
        workbook: str,
        sheets: Mapping[str, str],
        title: str,
        columns: Mapping[str, tuple[int, str]],
        *,
        capital: Numbers,
        national: Numbers | None,
        dash_is_zero: bool = False,
    ) -> Table:
        """One sheet per department, with a total row and then its districts."""
        table = Table(name, tuple(columns), national=national)
        positions = [position for position, _header in columns.values()]
        for department, sheet in sheets.items():
            rows = self.books.rows(workbook, sheet)
            where = f"{name}, {sheet}"
            require_layout(where, rows, title, dict(columns.values()))
            total, *districts = body(rows)
            if clean_name(total[1]) != "Total":
                raise SourceTableError(f"{where}: the department total is missing.")
            table.departments[department] = read_numbers(
                total, positions, dash_is_zero=dash_is_zero
            )
            for row in districts:
                values = read_numbers(row, positions, dash_is_zero=dash_is_zero)
                if clean_name(row[1]).lower().startswith("distrito no informado"):
                    table.unassigned[department] = values
                else:
                    self._add(table, department, row, values)
        table.districts[CAPITAL] = table.departments["00"] = capital
        return self._joined(table)

    def country_table(
        self,
        name: str,
        workbook: str,
        sheet: str,
        title: str,
        columns: Mapping[str, tuple[int, str]],
        *,
        without: Sequence[str] = (),
    ) -> Table:
        """One sheet for the country, with department headers above the districts."""
        rows = self.books.rows(workbook, sheet)
        require_layout(name, rows, title, dict(columns.values()))
        table = Table(name, tuple(columns))
        positions = [position for position, _header in columns.values()]
        department: str | None = None
        opened: set[str] = set()
        for row in rows[5:]:
            label = clean_name(row[1])
            if label.startswith("Fuente"):
                break
            if not label:
                continue
            values = read_numbers(row, positions)
            has_values = any(value is not None for value in values)
            header = department_from_header(label)
            is_header = header is not None and (
                not has_values or normalize_label(label).startswith(("DEPARTAMENTO ", "DPTO "))
            )
            if label == "Total País":
                table.national = values
            elif header == "00" and has_values:
                table.districts[CAPITAL] = table.departments["00"] = values
            elif is_header and header is not None:
                if header in opened:
                    raise SourceTableError(f"{name}: department {header} appears twice.")
                opened.add(header)
                department = header
                if has_values:
                    table.departments[header] = values
            elif department is None:
                raise SourceTableError(f"{name}: {label!r} is outside any department.")
            else:
                self._add(table, department, row, values)
        return self._joined(table, without=without)

    # Population

    def population(self) -> Table:
        """Cuadro A1: residents by urban and rural area."""
        return self.country_table(
            "Population by area, Cuadro A1",
            "population",
            "CA1",
            "Población total por área urbana-rural, según departamento y distrito",
            {"total": (2, "Total"), "urban": (3, "Urbana"), "rural": (4, "Rural")},
        )

    def population_by_sex(self) -> Table:
        columns = {
            "total": (2, "Total"),
            "men": (3, "Hombres"),
            "women": (4, "Mujeres"),
            "median_age": (5, "Edad mediana"),
        }
        sheets = {
            department: self.books.find("population", prefix=f"C1.{index}_")
            for index, department in enumerate(INTERIOR, start=2)
        }
        capital = body(self.books.rows("population", "C1.1_ASUNCIÓN"))[0]
        national = body(self.books.rows("population", "C1 TOTAL PAIS"))[0]
        if clean_name(capital[1]) != "Total" or clean_name(national[1]) != "Total":
            raise SourceTableError("Population by sex: a total row is missing.")
        return self.by_department(
            "Population by sex and median age, Cuadros 1.1 to 1.18",
            "population",
            sheets,
            "Población por sexo y edad mediana, según distrito",
            columns,
            capital=read_numbers(capital, range(2, 6)),
            national=read_numbers(national, range(2, 6)),
        )

    def _blocks(
        self,
        name: str,
        workbook: str,
        sheets: Mapping[str, str],
        title: str,
        headers: Mapping[int, str],
        groups: Mapping[str, str],
        fields: Mapping[str, int],
    ) -> Table:
        """Sheets where each district row is followed by one row per age group."""
        columns = tuple(f"{group}:{item}" for group in ("all", *groups.values()) for item in fields)
        table = Table(name, columns)
        for department, sheet in sheets.items():
            rows = self.books.rows(workbook, sheet)
            where = f"{name}, {sheet}"
            require_layout(where, rows, title, headers)
            blocks: list[tuple[Row, list[float | None]]] = []
            expected = ["", *groups]
            for index, row in enumerate(body(rows)):
                # One sheet prints "6 a 14 años" instead of "6 - 14 años".
                label = re.sub(r"^(\d+) a (\d+)", r"\1 - \2", clean_name(row[1]))
                position = index % len(expected)
                if position == 0:
                    blocks.append((row, []))
                elif label != expected[position]:
                    raise SourceTableError(
                        f"{where}: expected {expected[position]!r}, found {label!r}."
                    )
                blocks[-1][1].extend(read_numbers(row, fields.values()))
            for index, (row, values) in enumerate(blocks):
                if len(values) != len(columns):
                    raise SourceTableError(f"{where}: {row[1]!r} is missing an age group.")
                if index > 0:
                    self._add(table, department, row, tuple(values))
                elif department == "":
                    table.national = tuple(values)
                    break
                else:
                    table.departments[department] = tuple(values)
                    if department == "00":
                        table.districts[CAPITAL] = tuple(values)
                        break
        return self._joined(table)

    def ages(self) -> Table:
        sheets = {
            "": "CA2",
            **{code: f"CA{index}" for index, code in enumerate(["00", *INTERIOR], start=3)},
        }
        return self._blocks(
            "Population by age group and area, Cuadros A3 to A20",
            "population",
            sheets,
            "Población total por área urbana-rural",
            {2: "Total", 3: "Urbana", 4: "Rural"},
            {
                "0 - 14 años": "0-14",
                "15 - 64 años": "15-64",
                "65 años y más": "65-plus",
            },
            {"total": 2, "urban": 3, "rural": 4},
        )

    # Education

    def attendance(self) -> Table:
        sheets = {
            "": "A02",
            **{code: f"A{index:02d}" for index, code in enumerate(["00", *INTERIOR], start=4)},
        }
        return self._blocks(
            "School attendance by age group, Cuadros A04 to A21",
            "education-annex",
            sheets,
            "Población de 6 y más años de edad por sexo y asistencia",
            {
                3: "Asistencia actual",
                4: "Asistencia anterior",
                5: "Nunca asistió",
                6: "No informado",
            },
            {
                "6 - 14 años": "6-14",
                "15 - 17 años": "15-17",
                "18 y más años": "18-plus",
            },
            {"total": 2, "attending": 3, "before": 4, "never": 5, "unknown": 6},
        )

    EDUCATION_LEVELS: ClassVar[dict[str, str]] = {
        "none": "Ninguno",
        "initial": "Educación inicial",
        "primary_1_2": "Educación primaria 1º y 2º ciclo",
        "primary_3": "Educación primaria 3º ciclo",
        "secondary": "Educación secundaria",
        "tertiary": "Educación terciaria universitaria y no universitaria",
        "other": "Otros programas",
        "unknown": "No informado",
    }

    def education_level(self) -> Table:
        labels = ["Población de 5 y más años de edad", *self.EDUCATION_LEVELS.values()]
        return self.by_department(
            "Education level, Cuadros 3 to 20.2",
            "education",
            {code: f"Cuadro {index}.2" for index, code in enumerate(INTERIOR, start=4)},
            "Población de 5 y más años de edad por nivel de educación, según distrito",
            {
                "total": (2, "Total"),
                **{
                    key: (index, label)
                    for index, (key, label) in enumerate(self.EDUCATION_LEVELS.items(), start=3)
                },
            },
            capital=labeled_values(
                "Education level", self.books.rows("education", "Cuadro 3"), labels, 2
            ),
            national=labeled_values(
                "Education level", self.books.rows("education", "Cuadro 2"), labels, 2
            ),
        )

    def literacy(self) -> Table:
        """Ages 15 and over. INE prints literacy by sex; both sexes are added here."""
        name = "Literacy and years of schooling, Cuadros 3.2 to 20.3"
        parts = {
            "total": (2, "Total"),
            "men_illiterate": (5, "Analfabeta"),
            "men_unknown": (6, "No informado"),
            "women_illiterate": (9, "Analfabeta"),
            "women_unknown": (10, "No informado"),
            "years": (11, "Total"),
            "years_men": (12, "Hombres"),
            "years_women": (13, "Mujeres"),
        }

        def capital(label: str, column: int) -> float | None:
            rows = self.books.rows("education", "Cuadro 3.2")
            return labeled_values(name, rows, [label], column)[0]

        years = "Promedio de años de estudio"
        source = self.by_department(
            name,
            "education",
            {code: f"Cuadro {index}.3" for index, code in enumerate(INTERIOR, start=4)},
            "alfabetismo y promedio de años de estudio, según distrito",
            parts,
            capital=(
                capital("Total", 2),
                capital("Analfabeta", 3),
                capital("No informado", 3),
                capital("Analfabeta", 4),
                capital("No informado", 4),
                capital(years, 2),
                capital(years, 3),
                capital(years, 4),
            ),
            national=None,
        )

        def add_sexes(values: Numbers) -> Numbers:
            total, men, men_unknown, women, women_unknown, *averages = values
            if None in (men, men_unknown, women, women_unknown):
                raise SourceTableError(f"{name}: a literacy count is missing.")
            return (
                total,
                (men or 0) + (women or 0),
                (men_unknown or 0) + (women_unknown or 0),
                *averages,
            )

        rows = self.books.rows("education", "Cuadro 2")
        population, illiterate = labeled_values(
            name,
            rows,
            [
                "Población de 15 y más años de edad",
                "Población analfabeta(b) de 15 y más años de edad",
            ],
            2,
        )
        averages = [
            labeled_values(
                name,
                rows,
                ["Promedio de años de estudios de la población de 15 y más años de edad"],
                column,
            )[0]
            for column in (2, 3, 4)
        ]
        return Table(
            name,
            ("total", "illiterate", "unknown", "years", "years_men", "years_women"),
            {code: add_sexes(values) for code, values in source.districts.items()},
            {code: add_sexes(values) for code, values in source.departments.items()},
            (population, illiterate, None, *averages),
        )

    # Housing

    def _housing(
        self,
        name: str,
        part: int,
        title: str,
        columns: Mapping[str, tuple[int, str]],
        capital_labels: Sequence[str],
        national: Numbers | None,
        *,
        dash_is_zero: bool = False,
    ) -> Table:
        return self.by_department(
            name,
            "housing",
            {
                code: self.books.find("housing", suffix=f" {index}.{part}")
                for index, code in enumerate(INTERIOR, start=3)
            },
            title,
            columns,
            capital=labeled_values(
                name, self.books.rows("housing", f"Asunción 2.{part}"), capital_labels, 2
            ),
            national=national,
            dash_is_zero=dash_is_zero,
        )

    DWELLING_TYPES: ClassVar[dict[str, str]] = {
        "house": "Casa",
        "rancho": "Rancho",
        "apartment": "Departamento o piso",
        "rented_room": "Pieza de inquilinato",
        "improvised": "Improvisada",
        "other": "Otro",
    }

    def dwelling_type(self) -> Table:
        """INE prints a dash for no dwellings; the row totals confirm that."""
        total, apartment, room = labeled_values(
            "Dwelling type",
            self.books.rows("housing", "Paraguay 1"),
            ["Total", "Departamento o piso", "Pieza de inquilinato"],
            5,
        )
        table = self._housing(
            "Dwelling type, Cuadros 2.1 to 19.1",
            1,
            "Viviendas particulares ocupadas por tipo de vivienda, según distrito",
            {
                "total": (2, "Total"),
                **{
                    key: (index, label)
                    for index, (key, label) in enumerate(self.DWELLING_TYPES.items(), start=3)
                },
            },
            ["Total", *self.DWELLING_TYPES.values()],
            (total, None, None, apartment, room, None, None),
            dash_is_zero=True,
        )
        return table

    def services(self) -> Table:
        national = labeled_values(
            "Basic services",
            self.books.rows("housing", "Paraguay 1.1"),
            [
                "Total",
                "Agua corriente",
                "Desagüe sanitario",
                "Recolección de basuras",
                "Enegía eléctrica",
            ],
            6,
        )
        return self._housing(
            "Basic services, Cuadros 2.2 to 19.2",
            2,
            "Viviendas particulares ocupadas por servicios básicos",
            {
                "dwellings": (2, "Viviendas particulares ocupadas"),
                "water": (3, "Agua corriente"),
                "sanitation": (4, "Desagüe sanitario"),
                "waste": (5, "Recolección de basura"),
                "electricity": (6, "Energía eléctrica"),
                "people_per_dwelling": (7, "Promedio de personas por vivienda"),
            },
            [
                "Total de viviendas",
                "Agua corriente",
                "Desagüe sanitario",
                "Recolección de basuras",
                "Energía eléctrica",
                "Promedio de personas por viviendas",
            ],
            (*national, None),
        )

    def household_heads(self) -> Table:
        labels = ["Total", "Hombres", "Mujeres"]
        return self._housing(
            "Household heads by sex, Cuadros 2.3 to 19.3",
            3,
            "jefatura de hogar",
            {"total": (2, "Total"), "men": (3, "Hombres"), "women": (4, "Mujeres")},
            labels,
            labeled_values("Heads", self.books.rows("housing", "Paraguay 1.2"), labels, 6),
        )

    TECHNOLOGY: ClassVar[dict[str, str]] = {
        "smartphone": "Teléfono celular con pantalla táctil",
        "flat_tv": "Televisor con pantalla plana",
        "computer": "Computadora o notebook",
        "tablet": "Tablet o similares",
        "internet": "Conexión a Internet",
    }
    GOODS: ClassVar[dict[str, str]] = {
        "washing_machine": "Lavarropa automática",
        "dryer": "Secarropa",
        "electric_shower": "Ducha eléctrica",
        "water_heater": "Termocalefón",
        "motorcycle": "Motocicleta",
        "car": "Automóvil, camión o camioneta",
        "microwave": "Microondas",
        "air_conditioner": "Acondicionador de aire",
    }

    def technology(self) -> Table:
        return self._housing(
            "Technology, Cuadros 2.4 to 19.4",
            4,
            "Viviendas particulares ocupadas con acceso a TIC",
            {key: (index, label) for index, (key, label) in enumerate(self.TECHNOLOGY.items(), 2)},
            list(self.TECHNOLOGY.values()),
            None,
        )

    def goods(self) -> Table:
        return self._housing(
            "Household goods, Cuadros 2.5 to 19.5",
            5,
            "Viviendas particulares ocupadas con tenencia de bienes de confort",
            {key: (index, label) for index, (key, label) in enumerate(self.GOODS.items(), 2)},
            list(self.GOODS.values()),
            None,
        )

    # Employment

    LABOR_COLUMNS = ("total", "in", "out", "unknown", "rate", "rate_out")

    def labor(self) -> Table:
        """Ages 15 and over. Each sheet repeats its districts for urban and rural."""
        name = "Labor force, Cuadros 4.1 to 21.1"
        columns = tuple(
            f"{area}:{item}" for area in ("all", "urban", "rural") for item in self.LABOR_COLUMNS
        )
        size = len(self.LABOR_COLUMNS)
        headers = {
            2: "Total",
            3: "Población en la fuerza de trabajo",
            4: "Población fuera de la fuerza de trabajo",
            5: "Condición de actividad no informada",
            6: "Tasa de la fuerza de trabajo",
            7: "Tasa fuera de la fuerza de trabajo",
        }
        areas = {"Total": 0, "Urbana": 1, "Rural": 2}
        table = Table(name, columns)
        for index, department in enumerate(INTERIOR, start=5):
            sheet = self.books.find("labor", prefix=f"Cuadro {index}.1 ")
            rows = self.books.rows("labor", sheet)
            require_layout(
                f"{name}, {sheet}",
                rows,
                "por condición de actividad, según área urbana-rural y distrito",
                headers,
            )
            found: dict[str, list[float | None]] = {}
            seen: list[int] = []
            for row in body(rows):
                label = clean_name(row[1])
                if label in areas:
                    seen.append(areas[label])
                    key = department
                else:
                    key = self.codes.resolve(department, label)
                start = seen[-1] * size
                values = found.setdefault(key, [None] * len(columns))
                if values[start] is not None:
                    raise SourceTableError(f"{name}, {sheet}: {label} appears twice in an area.")
                values[start : start + size] = read_numbers(row, range(2, 8))
            if seen != [0, 1, 2]:
                raise SourceTableError(f"{name}, {sheet}: an area block is missing.")
            for key, values in found.items():
                target = table.departments if len(key) == 2 else table.districts
                target[key] = tuple(values)

        capital_rows = self.books.rows("labor", "Cuadro 4.1 Asunción")
        require_layout(
            f"{name}, Asunción",
            capital_rows,
            "Asunción. Población de 15 y más años de edad por condición de actividad",
            {1: "Total", 5: "Población fuera de la fuerza de trabajo"},
        )
        capital = next(row for row in capital_rows if number(row[1]) is not None)
        in_all = read_numbers(capital, (1, 2, 5, 6, 7, 9))
        # The whole city is urban.
        values = (*in_all, *in_all, *([None] * size))
        table.districts[CAPITAL] = table.departments["00"] = values

        national = {
            clean_name(row[1]): read_numbers(row, range(2, 8))
            for row in body(self.books.rows("labor", "Cuadro 2"))
        }
        table.national = tuple(value for area in areas for value in national[area])
        return self._joined(table)

    # Migration

    def birthplace(self) -> Table:
        name = "Place of birth, Cuadros 7.1 to 24.1"
        return self.by_department(
            name,
            "migration",
            {code: f"Cuadro {index}.1" for index, code in enumerate(INTERIOR, start=8)},
            "Población total por lugar de nacimiento, según distrito de residencia",
            {
                "total": (2, "Total"),
                "here": (3, "En este municipio o distrito"),
                "elsewhere": (4, "En otro municipio o distrito"),
                "abroad": (5, "En otro país"),
                "unknown": (6, "No informado"),
            },
            capital=labeled_values(
                name,
                self.books.rows("migration", "Cuadro 7.1"),
                ["Total", "En este lugar", "En otro lugar", "En otro país", "No informado"],
                2,
            ),
            national=None,
        )

    MIGRATION: ClassVar[dict[str, str]] = {
        "stayed": "No migrante (interdepartamental)",
        "in": "Inmigrantes (interdepartamental)",
        "out": "Emigrantes (interdepartamental)",
        "net": "Migración neta",
        "residents_2017": "Residentes en 2017",
        "residents_2022": "Residentes en 2022",
    }

    def recent_migration(self) -> Table:
        name = "Migration between departments 2017 to 2022, Cuadros 7.2 to 24.2"
        national = body(self.books.rows("migration", "Cuadro 3"))[0]
        return self.by_department(
            name,
            "migration",
            {code: f"Cuadro {index}.2" for index, code in enumerate(INTERIOR, start=8)},
            "Población de 5 y más años de edad por condición migratoria interna, según distrito",
            {key: (index, label) for index, (key, label) in enumerate(self.MIGRATION.items(), 2)},
            capital=labeled_values(
                name,
                self.books.rows("migration", "Cuadro 7.2"),
                list(self.MIGRATION.values()),
                2,
            ),
            national=read_numbers(national, range(2, 8)),
        )

    def published_migration_rates(self) -> dict[str, Numbers]:
        """INE's own department rates per 1,000: arrivals and departures."""
        rates: dict[str, Numbers] = {}
        for row in body(self.books.rows("migration", "Cuadro 3")):
            code = DEPARTMENT_CODES.get(normalize_label(clean_name(row[1])))
            if code:
                rates[code] = read_numbers(row, (8, 9))
        return rates

    # Disability

    def disability(self) -> Table:
        name = "Disability by type, Cuadros 2 to 36"
        capital = body(self.books.rows("disability", "Cuadro 2"))[0]
        national = body(self.books.rows("disability", "Cuadro A1"))[0]
        if clean_name(national[1]) != "Total País" or clean_name(capital[1]) != "Total":
            raise SourceTableError(f"{name}: a total row is missing.")
        return self.by_department(
            name,
            "disability",
            {code: f"Cuadro {index * 2}" for index, code in enumerate(INTERIOR, start=2)},
            "Población de 5 y más años de edad con discapacidad (a) por tipo",
            {
                "any": (2, "Total"),
                "motor": (3, "Motriz"),
                "visual": (4, "Visual"),
                "hearing": (5, "Auditiva"),
                "self-care": (6, "Cuidado personal"),
            },
            capital=read_numbers(capital, range(2, 7)),
            national=(number(national[2]), None, None, None, None),
        )

    # Poverty

    def basic_needs(self) -> Table:
        return self.country_table(
            "Unsatisfied basic needs (NBI), Cuadro 1",
            "nbi",
            "NBI",
            "Hogares por Necesidades Básicas Insatisfechas (NBI) según departamento y distrito",
            {
                "households": (2, "Total de hogares"),
                "any": (3, "% Al menos una NBI"),
                "housing-quality": (4, "Calidad de la vivienda"),
                "sanitation": (5, "Infraestructura sanitaria"),
                "education": (6, "Acceso a la educación"),
                "subsistence": (7, "Capacidad de subsistencia"),
            },
        )

    def monetary_poverty(self) -> Table:
        """Rate and limits in percent. INE prints fractions."""
        name = "Monetary poverty, Cuadro 1"
        source = self.country_table(
            name,
            "poverty",
            "Distrital",
            "Estimación relativa de la incidencia de pobreza monetaria, según distrito",
            {
                "rate": (2, "Incidencia de Pobreza"),
                "low": (3, "Límite inferior"),
                "high": (4, "Límite superior"),
            },
        )
        percents: dict[str, Numbers] = {}
        for code, values in source.districts.items():
            if None in values:
                raise SourceTableError(f"{name}: {code} has no estimate.")
            percents[code] = tuple(100 * value for value in values if value is not None)
        printed: dict[str, int] = {}
        department = "00"
        for row in self.books.rows("poverty", "Distrital")[5:]:
            label = clean_name(row[1])
            if label and number(row[2]) is None:
                department = department_from_header(label) or department
            elif label:
                printed[self.codes.resolve(department, label)] = POVERTY_RANGES[clean_name(row[5])]
        in_range = sum(
            printed[code] == sum((values[0] or 0) >= item for item in POVERTY_BREAKS)
            for code, values in percents.items()
        )
        self.report.equal(f"{name}: rates that fall in the published range", in_range, 263)
        return Table(name, source.columns, percents)

    def ipm(self) -> Table:
        """H, A, and IPM by area. A and IPM print 0 where H prints a dash."""
        parts = {
            "H": (
                "Incidencia de la Pobreza (H)",
                "Incidencia de la Pobreza (H), por área según distrito",
            ),
            "A": (
                "Inten. de Pobreza entre Pobres",
                "Intensidad de la Pobreza entre los Pobres (A), por área según distrito",
            ),
            "M": ("Tasa Recuento Ajustada IPM=Mo", "(IPM)(%), por área según distrito"),
        }
        columns = {"all": (2, "Total"), "urban": (3, "Urbana"), "rural": (4, "Rural")}
        tables = {
            key: self.country_table(
                f"Multidimensional poverty ({key}), Cuadro {index}",
                "ipm",
                sheet,
                title,
                columns,
                without=[CAPITAL],
            )
            for index, (key, (sheet, title)) in enumerate(parts.items(), start=1)
        }
        joined = Table(
            "Multidimensional poverty, Cuadros 1 to 3",
            tuple(f"{key}:{area}" for key in parts for area in columns),
        )
        gap = 0.0
        for code in tables["H"].districts:
            rate, intensity, index = (list(tables[key].districts[code]) for key in parts)
            for area in range(3):
                if rate[area] is None:
                    if intensity[area] or index[area]:
                        raise SourceTableError(f"{code}: intensity without a poverty rate.")
                    intensity[area] = index[area] = None
                else:
                    product = (rate[area] or 0) * (intensity[area] or 0) / 100
                    gap = max(gap, abs(product - (index[area] or 0)))
            joined.districts[code] = (*rate, *intensity, *index)
        self.report.check(
            "Multidimensional poverty: largest gap between H × A and the published IPM, in points",
            computed=round(gap, 6),
            published=0,
            ok=gap < IPM_IDENTITY_TOLERANCE,
        )
        return joined

    def deprivations(self, ipm: Table) -> dict[str, dict[str, tuple[float, float | None]]]:
        """``{code: {deprivation id: (all residents, also poor)}}`` in percent."""
        name = "Deprivation rates, Cuadro 5"
        rows = self.books.rows("ipm", "Tasa de priv_distrito")
        require_layout(
            name,
            rows,
            "Tasa de privaciones por departamento e indicador",
            {
                3: "Indicador",
                4: "Tasas de privaciones no censuradas",
                5: "Tasas de privaciones censuradas",
            },
        )
        blocks: dict[str, list[Row]] = {}
        department = code = ""
        for row in rows[5:]:
            label = clean_name(row[1])
            if label.startswith("Fuente"):
                break
            if label and not row[3]:
                department = department_from_header(label) or ""
            elif label:
                code = self.codes.resolve(department, label)
                if code in blocks:
                    raise SourceTableError(f"{name}: {code} appears twice.")
                blocks[code] = []
            if row[3]:
                blocks[code].append(row)
        table = Table(name, (), {code: () for code in blocks})
        self._joined(table, without=[CAPITAL])

        published = ipm.column("M:all")
        everyone: dict[str, list[float]] = {}
        poor: dict[str, list[float]] = {}
        for code, block in blocks.items():
            if [clean_name(row[3]) for row in block] != [d.source_label for d in DEPRIVATIONS]:
                raise SourceTableError(f"{name}: unexpected rows for {code}.")
            pairs = [(number(row[4]), number(row[5])) for row in block]
            everyone[code] = [a for a, _b in pairs if a is not None]
            poor[code] = [b for _a, b in pairs if b is not None]
            if len(everyone[code]) != 13 or len(poor[code]) != 13:
                raise SourceTableError(f"{name}: {code} has an empty rate.")

        def matches(rates: Sequence[float], code: str) -> bool:
            weighted = sum(d.weight * r for d, r in zip(DEPRIVATIONS, rates, strict=True))
            within = all(r <= a for r, a in zip(rates, everyone[code], strict=True))
            return within and abs(weighted - (published[code] or 0)) < IPM_IDENTITY_TOLERANCE

        misprinted = sorted(code for code in blocks if not matches(poor[code], code))
        self.report.equal(
            f"{name}: districts whose censored rates do not reproduce their IPM",
            misprinted,
            sorted(CENSORED_RATES_FROM),
        )
        fractions = [
            code for code in blocks if matches([100 * rate for rate in poor[code]], code)
        ]
        self.report.equal(f"{name}: districts with rates printed as fractions", fractions, [])

        result: dict[str, dict[str, tuple[float, float | None]]] = {}
        reproduced = 0
        for code in blocks:
            origin = CENSORED_RATES_FROM.get(code, code)
            rates: Sequence[float | None] = [None] * 13
            if origin is not None:
                if not matches(poor[origin], code):
                    raise SourceTableError(f"{name}: rates of {origin} do not fit {code}.")
                rates = poor[origin]
                reproduced += 1
            result[code] = {
                item.id: (total, rate)
                for item, total, rate in zip(DEPRIVATIONS, everyone[code], rates, strict=True)
            }
        self.report.equal(
            f"{name}: published districts whose censored rates reproduce their IPM",
            reproduced,
            260,
        )
        return result

    # Projections

    def projections(self) -> Table:
        """Mid-year population by year, 2000 to 2035."""
        years = range(2000, 2036)
        return self.country_table(
            "Population projections, revision 2025, Cuadro 1",
            "projections",
            "Poblac a mitad de año 2000-2035",
            "Estimaciones y proyecciones de la población distrital, 2000-2035",
            {str(year): (index, str(year)) for index, year in enumerate(years, start=2)},
        )


def add_table_checks(
    report: Report,
    table: Table,
    columns: Sequence[str],
    *,
    tolerance: float = 0,
    national: bool = True,
) -> None:
    """Districts must add up to each department, and departments to the country."""
    for column in columns:
        index = table.columns.index(column)

        def value(values: Numbers, position: int = index) -> float:
            return values[position] or 0

        sums = dict.fromkeys(table.departments, 0.0)
        for code, values in table.districts.items():
            sums[code[:2]] += value(values)
        for code, values in table.unassigned.items():
            sums[code] += value(values)
        gaps = {
            code: sums[code] - value(values)
            for code, values in table.departments.items()
            if abs(sums[code] - value(values)) > tolerance
        }
        report.check(
            f"{table.name}: {column}, departments equal to the sum of their districts",
            computed=len(table.departments) - len(gaps),
            published=18,
            ok=not gaps and len(table.departments) == 18,
        )
        published = table.national[index] if table.national else None
        if national and published is not None:
            total = sum(value(values) for values in table.departments.values())
            report.check(
                f"{table.name}: {column}, sum of departments and national total",
                computed=round(total, 4),
                published=published,
                ok=abs(total - published) <= tolerance,
            )


def add_parts_check(report: Report, table: Table, total: str, parts: Sequence[str]) -> None:
    """The parts of every row must add up to its total."""
    indexes = [table.columns.index(part) for part in parts]
    whole = table.columns.index(total)
    rows = [*table.districts.values(), *table.departments.values()]
    exact = sum(sum(row[index] or 0 for index in indexes) == (row[whole] or 0) for row in rows)
    report.equal(f"{table.name}: rows where the parts add up to {total}", exact, len(rows))
