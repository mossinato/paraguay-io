#!/usr/bin/env python3
"""Export businesses, workers, and revenue by district from the 2011 census.

INE's Censo Económico Nacional 2011 describes the year 2010. Two tables are read:

- Cuadro 5: economic units and workers, by sector
- Cuadro 6: economic units and revenue, by sector

The census lists 238 districts and today's map has 263. The 25 others stay null
with the reason ``not_listed``, and a note names the districts that included
their area (``scripts/crosswalks/later_districts.json``, checked by
``scripts/later_districts.py``). Their figures are never split or estimated.
INE withholds some sectors of small districts with ``*``; those stay null with
the reason ``suppressed``.

The tables print names, not codes. ``scripts/district_codes.py`` maps every
printed spelling to its official code and any other spelling stops the export.

Workbooks are cached under ``data/interim/ine-cen-2011/`` (gitignored). Writes
``values/district/<id>.json``, ``index.json``, and
``reports/ine-economic-census-2011.json`` under
``public/data/paraguay/indicators/`` (see ``docs/INDICATOR_FORMAT.md``).

Reproduce::

    uv pip install openpyxl requests
    python scripts/export_district_economy.py
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from district_codes import DEPARTMENT_CODES, DistrictCodes, normalize_label  # noqa: E402
from export_asuncion_indicators import (  # noqa: E402
    Report,
    Rows,
    SourceTableError,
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
from ine_downloads import CachedFile, fetch, ine_url  # noqa: E402
from later_districts import LaterDistricts, census_area_notes  # noqa: E402

DEFAULT_DOWNLOAD_DIR = ROOT / "data" / "interim" / "ine-cen-2011"
REGION_ID = "paraguay"
GEOGRAPHY = "paraguay-district"
YEAR = 2010
SOURCE_NAME = "INE, Censo Económico Nacional 2011"
PUBLICATION_URL = ine_url("publicacion/20/censo-economico-nacional")
FILES = {
    "Cuadro 5": "assets/documento/21177CEN2011_DIST_CUADRO_5.xlsx",
    "Cuadro 6": "assets/documento/f590eCEN2011_DIST_CUADRO_6.xlsx",
}
CAPITAL = "0000"
WITHHELD = "*"
SECTORS = ("total", "industry", "commerce", "services")
SECTOR_NAMES = ["Industria", "Comercio", "Servicios"]


@dataclass(frozen=True)
class Layout:
    title: str
    #: One-based row of the national total.
    total_row: int
    #: Measures printed for every sector, in column order.
    measures: tuple[str, ...]
    #: One-based row and header text of each measure in the first column block.
    headers: tuple[tuple[int, str], ...]


LAYOUTS = {
    "Cuadro 5": Layout(
        "Cuadro 5. Total de unidades económicas, personal ocupado por sexo y remuneraciones",
        8,
        ("businesses", "workers", "men", "women", "pay"),
        (
            (5, "Unidades económicas"),
            (6, "Total"),
            (6, "Hombre"),
            (6, "Mujer"),
            (5, "Total de Remuneraciones"),
        ),
        ),
    "Cuadro 6": Layout(
        "Cuadro 6. Total de unidades económicas, gastos por compras",
        9,
        ("businesses", "purchases", "revenue"),
        (
            (6, "Unidades económicas"),
            (6, "Gastos por compras de bienes y servicios"),
            (6, "Ingresos por suministro de bienes y servicios"),
        ),
    ),
}

#: measure -> sector -> figure, or None where INE withholds it.
Figures = dict[str, dict[str, float | None]]


@dataclass
class Table:
    country: Figures = field(default_factory=dict)
    departments: dict[str, Figures] = field(default_factory=dict)
    districts: dict[str, Figures] = field(default_factory=dict)


def read_figures(row: Sequence[Any], layout: Layout, where: str) -> Figures:
    result: Figures = {measure: {} for measure in layout.measures}
    width = len(layout.measures)
    for position, sector in enumerate(SECTORS):
        for offset, measure in enumerate(layout.measures):
            cell = row[1 + position * width + offset]
            figure = number(cell)
            if figure is None and clean(cell) != WITHHELD:
                raise SourceTableError(f"{where}, {sector} {measure}: unexpected {cell!r}.")
            result[measure][sector] = figure
        # INE still prints some zeros beside a withheld sector. Together with the
        # total they would reveal the figure it protects.
        if result["businesses"][sector] is None:
            for measure in layout.measures:
                result[measure][sector] = None
    return result


def is_department(name: str) -> bool:
    return name == name.upper() and normalize_label(name) in DEPARTMENT_CODES


def parse_table(name: str, rows: Rows, codes: DistrictCodes, report: Report) -> Table:
    layout = LAYOUTS[name]
    require_title(rows, layout.title)
    require_title(rows, f"Año {YEAR}")
    width = len(layout.measures)
    require_headers(
        rows,
        {
            (row, 1 + position * width + offset): text
            for position in range(len(SECTORS))
            for offset, (row, text) in enumerate(layout.headers)
        },
    )
    sector_row = next(row for row in rows if "Industria" in map(clean, row))
    if [clean(sector_row[1 + position * width]) for position in (1, 2, 3)] != SECTOR_NAMES:
        raise SourceTableError(f"{name}: the sectors are not in the reviewed order.")
    result = Table()
    department = ""
    joined = 0
    for index, row in enumerate(rows[layout.total_row - 1 :], start=layout.total_row):
        printed = clean(row[0])
        if printed.startswith("Censo Económico"):
            break
        if not printed:
            continue
        figures = read_figures(row, layout, f"{name}, row {index}, {printed}")
        if index == layout.total_row:
            if normalize_label(printed) != normalize_label("Total"):
                raise SourceTableError(f"{name}: expected the national total, found {printed!r}.")
            result.country = figures
        elif is_department(printed):
            department = DEPARTMENT_CODES[normalize_label(printed)]
            result.departments[department] = figures
            if department == CAPITAL[:2]:
                result.districts[CAPITAL] = figures
                joined += 1
        else:
            code = codes.resolve(department, printed)
            if code in result.districts:
                raise SourceTableError(f"{name}: {printed!r} repeats district {code}.")
            result.districts[code] = figures
            joined += 1
    else:
        raise SourceTableError(f"{name}: the closing source line is missing.")
    if len(result.departments) != len(set(DEPARTMENT_CODES.values())):
        raise SourceTableError(f"{name}: a department is missing.")
    report.joins.append({"table": name, "rows": joined, "matched": len(result.districts)})
    return result


def check_table(name: str, table: Table, report: Report) -> None:
    """Compare districts, departments, and sectors with the totals INE prints."""
    for measure, country in table.country.items():
        for sector in SECTORS:
            published = country[sector]
            assert published is not None
            parts = [figures[measure][sector] for figures in table.departments.values()]
            computed = sum(part for part in parts if part is not None)
            report.check(
                f"{name}, {measure}, {sector}: sum of departments and country",
                computed=rounded(computed),
                published=rounded(published),
                ok=None not in parts and abs(computed - published) <= max(1, 1e-6 * published),
            )
    gaps = 0
    for code, department in table.departments.items():
        inside = [f for key, f in table.districts.items() if key[:2] == code]
        for measure, sectors in department.items():
            for sector in SECTORS:
                published = sectors[sector]
                assert published is not None
                parts = [figures[measure][sector] for figures in inside]
                shown = sum(part for part in parts if part is not None)
                slack = max(1, 1e-6 * published)
                complete = None not in parts
                if shown > published + slack or (complete and shown < published - slack):
                    gaps += 1
    report.check(
        f"{name}: department totals that differ from their districts",
        computed=gaps,
        published=0,
        ok=gaps == 0,
    )
    uneven = 0
    for figures in (table.country, *table.departments.values(), *table.districts.values()):
        for sectors in figures.values():
            total = sectors["total"]
            parts = [sectors[sector] for sector in SECTORS[1:]]
            if total is None:
                uneven += 1
            elif None not in parts:
                difference = abs(total - sum(part for part in parts if part is not None))
                uneven += difference > max(1, 1e-6 * total)
            else:
                # One withheld sector could be worked out from the others.
                uneven += parts.count(None) < 2
    report.check(
        f"{name}: rows whose sectors do not add up, or whose withheld sector can be derived",
        computed=uneven,
        published=0,
        ok=uneven == 0,
    )


SCOPE_NOTE = (
    "Counts businesses with a fixed place in industry, commerce, and services. Farming, "
    "public administration, and political, union, and religious organizations are left out."
)
COMPANY_NOTE = (
    "Construction and finance are counted once per company, not once per branch."
)
DISTRICT_NOTE = (
    "The census lists 238 of today's 263 districts. The other 25 have no figure. Click one to "
    "see which districts included its area in 2010."
)
WITHHELD_NOTE = "INE withholds sectors with very few businesses to protect them."
WARNING = (
    "Reference year 2010. Use it as dated context, not as today's economy."
)

SECTOR_TEXT = {
    "total": ("All sectors", "in industry, commerce, and services"),
    "industry": ("Industry", "in industry"),
    "commerce": ("Commerce", "in commerce"),
    "services": ("Services", "in services"),
}
MEASURES: tuple[dict[str, Any], ...] = (
    {
        "id": "businesses",
        "table": "Cuadro 5",
        "label": "Businesses",
        "group": "Number of businesses, 2010",
        "description": "Economic units {where} in 2010.",
        "unit": "businesses",
        "decimals": 0,
        "break_decimals": -1,
        "scale": 1,
        "notes": (),
    },
    {
        "id": "workers",
        "table": "Cuadro 5",
        "label": "Workers",
        "group": "Workers, 2010",
        "description": (
            "People who worked in businesses {where}, on average over 2010, counted where the "
            "business is."
        ),
        "unit": "workers",
        "decimals": 0,
        "break_decimals": -1,
        "scale": 1,
        "notes": ("Counts workers at the business, not the residents of the district.",),
    },
    {
        "id": "revenue",
        "table": "Cuadro 6",
        "label": "Revenue",
        "group": "Business revenue, 2010",
        "description": (
            "Income from goods and services supplied in 2010 by businesses {where}, in billions "
            "(thousand millions) of guaraníes."
        ),
        "unit": "billion_guaranies",
        "decimals": 2,
        "break_decimals": 1,
        # INE prints thousands of guaraníes.
        "scale": 1e-6,
        "notes": (
            "Amounts of 2010, not adjusted for inflation.",
            "A few large companies can make up most of a district's revenue.",
        ),
    },
)


def build_indicators(
    tables: Mapping[str, Table],
    codes: Sequence[str],
    sources: Mapping[str, Mapping[str, str]],
    area_notes: Mapping[str, str],
) -> list[dict[str, Any]]:
    indicators: list[dict[str, Any]] = []
    for measure in MEASURES:
        table = tables[measure["table"]]

        def series(
            key: str, sector: str, table: Table = table, measure: Mapping[str, Any] = measure
        ) -> dict[str, float | int | None]:
            places = 3 if measure["decimals"] else 0
            result: dict[str, float | int | None] = {}
            for code in codes:
                figures = table.districts.get(code)
                figure = figures[key][sector] if figures else None
                result[code] = (
                    None if figure is None else rounded(figure * measure["scale"], places)
                )
            return result

        def detail(
            key: str, sector: str, label: str, measure: Mapping[str, Any] = measure, **data: Any
        ) -> dict[str, Any]:
            return {
                "id": f"{key}-{sector}" if key != measure["id"] else sector,
                "label": label,
                "unit": measure["unit"],
                "decimals": measure["decimals"],
                "values": series(key, sector),
                **data,
            }

        for sector in SECTORS:
            name, where = SECTOR_TEXT[sector]
            values = series(measure["id"], sector)
            totals = series(measure["id"], "total")
            details = (
                [
                    detail(measure["id"], part, f"In {SECTOR_TEXT[part][0].lower()}")
                    for part in SECTORS[1:]
                ]
                if sector == "total"
                else [
                    {
                        "id": "share",
                        "label": f"Share of the district's {measure['label'].lower()}",
                        "unit": "percent",
                        "decimals": 1,
                        "values": {
                            code: rounded(100 * value / total)
                            if value is not None and (total := totals[code])
                            else None
                            for code, value in values.items()
                        },
                    }
                ]
            )
            if measure["id"] == "workers":
                details += [
                    detail("men", sector, "Men"),
                    detail("women", sector, "Women"),
                ]
            country = table.country[measure["id"]][sector]
            assert country is not None
            indicators.append(
                build_indicator(
                    indicator_id=f"{measure['id']}-2010"
                    + ("" if sector == "total" else f"-{sector}"),
                    label=f"{measure['label']}: {name.lower()} (2010)",
                    description=measure["description"].format(where=where),
                    theme="economy",
                    group=measure["group"],
                    geography=GEOGRAPHY,
                    unit=measure["unit"],
                    decimals=measure["decimals"],
                    year=YEAR,
                    basis="census",
                    source={**sources[measure["table"]], "table": measure["table"]},
                    values=values,
                    missing={
                        code: "suppressed" if code in table.districts else "not_listed"
                        for code, value in values.items()
                        if value is None
                    },
                    breaks=quantile_breaks(values.values(), decimals=measure["break_decimals"]),
                    details=details,
                    reference={
                        "label": "Paraguay",
                        "value": rounded(country * measure["scale"], 0),
                        "note": "Total of the whole country, not an average district.",
                    },
                    warning=WARNING,
                    area_notes=area_notes,
                    notes=[
                        *measure["notes"],
                        DISTRICT_NOTE,
                        *([] if sector == "total" else [WITHHELD_NOTE]),
                        SCOPE_NOTE,
                        COMPANY_NOTE,
                    ],
                )
            )
    return indicators


def read_rows(path: Path) -> Rows:
    import openpyxl

    book = openpyxl.load_workbook(path, data_only=True)
    if len(book.worksheets) != 1:
        raise SourceTableError(f"{path.name}: expected one sheet, found {book.sheetnames}.")
    return [list(row) for row in book.worksheets[0].iter_rows(values_only=True)]


def export_indicators(*, download_dir: Path, allow_network: bool) -> dict[str, Any]:
    files: dict[str, CachedFile] = {
        name: fetch(path, folder=download_dir, signature=b"PK", allow_network=allow_network)
        for name, path in FILES.items()
    }
    codes = area_codes(GEOGRAPHY)
    crosswalk = DistrictCodes.load()
    crosswalk.require_all(codes)
    report = Report()
    tables: dict[str, Table] = {}
    for name, file in files.items():
        tables[name] = parse_table(name, read_rows(file.path), crosswalk, report)
        check_table(name, tables[name], report)
    five, six = (tables[name].districts for name in FILES)
    report.equal(
        "Districts whose number of businesses differs between the two tables",
        sum(five[code]["businesses"] != six[code]["businesses"] for code in five)
        + len(set(five) ^ set(six)),
        0,
    )
    later = LaterDistricts.load()
    report.equal(
        "Districts of today without a census row, all listed in later_districts.json",
        sorted(set(codes) - set(five)),
        sorted(later.origins),
    )
    sources = {
        name: {
            "name": SOURCE_NAME,
            "table": name,
            "url": file.url,
            "publication_url": PUBLICATION_URL,
            "last_modified": file.last_modified,
            "sha256": file.sha256,
        }
        for name, file in files.items()
    }
    indicators = build_indicators(
        tables, codes, sources, census_area_notes(later, crosswalk.labels)
    )
    publish_indicators(REGION_ID, indicators)
    summary = {
        "geography": GEOGRAPHY,
        "areas": len(codes),
        "indicators": [
            {
                "id": indicator["id"],
                "year": indicator["year"],
                "with_value": sum(v is not None for v in indicator["values"].values()),
                "suppressed": sum(r == "suppressed" for r in indicator["missing"].values()),
                "not_listed": sum(r == "not_listed" for r in indicator["missing"].values()),
            }
            for indicator in indicators
        ],
        "sources": [file.as_report() for file in files.values()],
        "not_listed": [
            {"code": code, "name": crosswalk.labels[code], "counted_in": list(parents)}
            for code, parents in later.origins.items()
        ],
        "joins": report.joins,
        "checks": report.checks,
    }
    write_json(indicators_dir(REGION_ID) / "reports" / "ine-economic-census-2011.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-dir", type=Path, default=DEFAULT_DOWNLOAD_DIR)
    parser.add_argument("--offline", action="store_true", help="Use cached workbooks only")
    args = parser.parse_args(argv)
    summary = export_indicators(
        download_dir=args.download_dir.expanduser().resolve(), allow_network=not args.offline
    )
    for item in summary["indicators"]:
        print(item)
    for join in summary["joins"]:
        print(f"  {join['table']}: {join['matched']} of {join['rows']} rows matched")
    for check in summary["checks"]:
        print(f"  {check['check']}: {check['computed']} / {check['published']}")


if __name__ == "__main__":
    main()
