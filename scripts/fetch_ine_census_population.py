#!/usr/bin/env python3
"""Download INE Censo 2022 Cuadro A1 and write normalized population tables.

Source (primary when configured): INE SIEPY Open API (requires a free API key).
Source (default HTTP fallback): official INE XLSX publication for Cuadro A1, discovered
from the population publications index. datos.gov.py JSON is attempted first when
available; as of late 2025 that portal is often in maintenance.

Outputs (gitignored under ``data/interim/ine-census/``):

- ``district_population_2022.parquet``
- ``department_population_2022.parquet``
- ``sources.json``

Dependencies (install once, e.g. ``uv pip install pandas pyarrow openpyxl requests``):

- requests
- openpyxl
- pandas
- pyarrow

Reproduce::

    python scripts/fetch_ine_census_population.py

Optional: set ``SIEPY_API_KEY`` to prefer the SIEPY Open API when the census table
is published in the catalog.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any
import openpyxl
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "interim" / "ine-census"
RAW_DIR = ROOT / "data" / "raw"

SIEPY_BASE = "https://siepy.ine.gov.py"
SIEPY_OPEN_API = f"{SIEPY_BASE}/api/v1/open"

PUBLICATION_INDEX_URL = "https://www.ine.gov.py/publicacion/2/poblacion"

DATOS_GOV_JSON_URL = (
    "https://www.datos.gov.py/sites/default/files/"
    "Cuadro%20A1.%20Paraguay.%20Poblaci%C3%B3n%20total%20por%20%C3%A1rea%20urbana-rural%2C%20"
    "seg%C3%BAn%20departamento%20y%20distrito%2C%202022.json"
)

CANONICAL_TITLE = (
    "Cuadro A1. Paraguay. Población total por área urbana-rural, "
    "según departamento y distrito, 2022"
)
EXPECTED_NATIONAL_POPULATION = 6_109_903
CENSUS_YEAR = 2022

DEPARTMENT_CODES: dict[str, str] = {
    "ASUNCION": "00",
    "CONCEPCION": "01",
    "SAN PEDRO": "02",
    "CORDILLERA": "03",
    "GUAIRA": "04",
    "CAAGUAZU": "05",
    "CAAZAPA": "06",
    "ITAPUA": "07",
    "MISIONES": "08",
    "PARAGUARI": "09",
    "ALTO PARANA": "10",
    "CENTRAL": "11",
    "NEEMBUCU": "12",
    "AMAMBAY": "13",
    "CANINDEYU": "14",
    "PRESIDENTE HAYES": "15",
    "BOQUERON": "16",
    "ALTO PARAGUAY": "17",
}


@dataclass
class FetchResult:
    """Raw table bytes and the URLs that supplied them."""

    content: bytes
    content_type: str
    source_urls: list[str]
    parser: str
    notes: list[str]


def normalize_label(value: str) -> str:
    text = unicodedata.normalize("NFKD", value)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.replace("'", "").replace("`", "")
    text = re.sub(r"[^A-Za-z0-9]+", " ", text).upper().strip()
    return text


def department_code_from_row(label: str) -> str:
    normalized = normalize_label(label)
    if normalized == "ASUNCION":
        return "00"
    if not normalized.startswith("DEPARTAMENTO "):
        msg = f"Not a department header row: {label!r}"
        raise ValueError(msg)
    dept_name = normalized[len("DEPARTAMENTO ") :]
    for key, code in DEPARTMENT_CODES.items():
        if dept_name == key or dept_name.startswith(key):
            return code
    msg = f"Unknown department label {label!r} (normalized {dept_name!r})"
    raise ValueError(msg)


def row_text_label(row: tuple[Any, ...]) -> str | None:
    for cell in row:
        if isinstance(cell, str) and cell.strip():
            return cell.strip()
    return None


def row_numeric_triplet(row: tuple[Any, ...]) -> tuple[int, int, int] | None:
    numbers = [int(value) for value in row if isinstance(value, (int, float))]
    if len(numbers) < 3:
        return None
    return numbers[0], numbers[1], numbers[2]


class CartographyIndex:
    """District code lookup from local INE KMZ archives (ZIP layers only)."""

    def __init__(self) -> None:
        self._exact: dict[tuple[str, str], str] = {}
        self._by_dept: dict[str, list[tuple[str, str]]] = {}
        self._load_from_raw()

    def _load_from_raw(self) -> None:
        if not RAW_DIR.is_dir():
            return
        for path in sorted(RAW_DIR.glob("*.ZIP")):
            dept_code = path.name[:2]
            try:
                with zipfile.ZipFile(path) as archive:
                    layer_names = [
                        name
                        for name in archive.namelist()
                        if "Distrito" in name and name.lower().endswith(".kml")
                    ]
                    if not layer_names:
                        continue
                    text = archive.read(layer_names[0]).decode(
                        "utf-8", errors="replace"
                    )
            except zipfile.BadZipFile:
                continue
            for block in re.finditer(
                r"<Placemark>.*?</Placemark>", text, flags=re.DOTALL
            ):
                placemark = block.group(0)
                code_match = re.search(
                    r'<SimpleData name="DISTRITO">(\d+)</SimpleData>', placemark
                )
                name_match = re.search(
                    r'<SimpleData name="DIST_DESC">([^<]*)</SimpleData>', placemark
                )
                if not code_match or not name_match:
                    continue
                district_code = code_match.group(1).zfill(2)
                district_name = normalize_label(name_match.group(1))
                self._exact[(dept_code, district_name)] = district_code
                self._by_dept.setdefault(dept_code, []).append(
                    (district_name, district_code)
                )

    def resolve(self, department_code: str, district_name: str) -> str | None:
        if department_code == "00":
            return "00"
        key = (department_code, normalize_label(district_name))
        if key in self._exact:
            return self._exact[key]
        candidates = self._by_dept.get(department_code, [])
        if not candidates:
            return None
        labels = [label for label, _code in candidates]
        match = difflib.get_close_matches(key[1], labels, n=1, cutoff=0.78)
        if not match:
            return None
        for label, code in candidates:
            if label == match[0]:
                return code
        return None


def http_get(url: str, timeout: float = 120.0) -> requests.Response:
    response = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "paraguay-io-census-fetch/1.0"},
    )
    response.raise_for_status()
    return response


def try_siepy(api_key: str) -> FetchResult | None:
    notes: list[str] = []
    catalog_url = f"{SIEPY_OPEN_API}/stat-tables"
    catalog = http_get(
        f"{catalog_url}?keyword=censo&language=es&numOfRows=50"
    ).json()
    rows = catalog.get("rows", [])
    table_id: str | None = None
    for row in rows:
        name = row.get("displayName", "")
        if "Cuadro A1" in name or (
            "Cuadro 1" in name and "departamento y distrito" in name.lower()
        ):
            table_id = str(row["tableId"])
            break
    if not table_id:
        notes.append(
            "SIEPY catalog returned no Cuadro A1 table during this run; "
            "using HTTP fallback."
        )
        return None

    data_url = (
        f"{SIEPY_OPEN_API}/stat-tables/{table_id}/data"
        "?periodStart=2022&periodEnd=2022&language=es&format=json"
    )
    response = requests.get(
        data_url,
        timeout=180.0,
        headers={
            "User-Agent": "paraguay-io-census-fetch/1.0",
            "Authorization": f"ApiKey {api_key}",
        },
    )
    response.raise_for_status()
    return FetchResult(
        content=response.content,
        content_type="application/json",
        source_urls=[catalog_url, data_url],
        parser="siepy_json",
        notes=notes,
    )


def discover_ine_xlsx_url() -> str:
    html = http_get(PUBLICATION_INDEX_URL, timeout=60.0).content.decode(
        "utf-8", errors="replace"
    )
    pattern = re.compile(
        r'href="(https://www\.ine\.gov\.py/[^"]*Cuadro A1[^"]*\.xlsx)"',
        flags=re.IGNORECASE,
    )
    match = pattern.search(html)
    if not match:
        msg = "Could not discover Cuadro A1 XLSX URL from INE publications page."
        raise RuntimeError(msg)
    return match.group(1)


def try_datos_gov_json() -> FetchResult | None:
    response = requests.get(
        DATOS_GOV_JSON_URL,
        timeout=60.0,
        headers={"User-Agent": "paraguay-io-census-fetch/1.0"},
    )
    if response.status_code != 200:
        return None
    snippet = response.text[:500].lower()
    if "mantenimiento" in snippet or not response.text.strip().startswith(("{", "[")):
        return None
    return FetchResult(
        content=response.content,
        content_type="application/json",
        source_urls=[DATOS_GOV_JSON_URL],
        parser="datos_json",
        notes=["datos.gov.py JSON served successfully."],
    )


def try_ine_xlsx() -> FetchResult:
    xlsx_url = discover_ine_xlsx_url()
    response = http_get(xlsx_url, timeout=120.0)
    if not response.content.startswith(b"PK"):
        msg = f"INE XLSX URL did not return an Excel file: {xlsx_url}"
        raise RuntimeError(msg)
    return FetchResult(
        content=response.content,
        content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        source_urls=[PUBLICATION_INDEX_URL, xlsx_url],
        parser="ine_xlsx",
        notes=[
            "Official INE XLSX publication for Cuadro A1 (urban/rural population "
            "by department and district)."
        ],
    )


def acquire_source() -> FetchResult:
    api_key = os.environ.get("SIEPY_API_KEY", "").strip()
    notes: list[str] = []
    if api_key:
        try:
            siepy = try_siepy(api_key)
            if siepy:
                return siepy
        except requests.RequestException as exc:
            notes.append(f"SIEPY request failed ({exc}); using HTTP fallback.")
    else:
        notes.append(
            "SIEPY_API_KEY not set; skipped Open API. "
            f"Free keys: {SIEPY_BASE}/portal/open-api"
        )

    try:
        datos = try_datos_gov_json()
        if datos:
            datos.notes.extend(notes)
            return datos
    except requests.RequestException as exc:
        notes.append(f"datos.gov.py JSON unavailable ({exc}).")

    ine = try_ine_xlsx()
    ine.notes.extend(notes)
    return ine


def parse_ine_xlsx(content: bytes) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    workbook = openpyxl.load_workbook(
        BytesIO(content), read_only=True, data_only=True
    )
    sheet = workbook.active
    department_rows: list[dict[str, Any]] = []
    district_rows: list[dict[str, Any]] = []
    national_total: int | None = None

    current_department_code: str | None = None
    current_department_name: str | None = None
    district_seq = 0
    cartography = CartographyIndex()

    department_header = re.compile(r"^Departamento\s+", re.IGNORECASE)

    for row in sheet.iter_rows(values_only=True):
        label = row_text_label(row)
        if not label:
            continue
        if label.lower().startswith("fuente:"):
            break
        counts = row_numeric_triplet(row)
        if not counts:
            continue
        population_total, population_urban, population_rural = counts

        if label == "Total País":
            national_total = population_total
            continue

        if normalize_label(label) == "ASUNCION":
            current_department_code = "00"
            current_department_name = "Asunción"
            department_rows.append(
                {
                    "department_code": "00",
                    "department_name": "Asunción",
                    "population_total": population_total,
                    "population_urban": population_urban,
                    "population_rural": population_rural,
                }
            )
            district_rows.append(
                {
                    "department_code": "00",
                    "department_name": "Asunción",
                    "district_code": "00",
                    "district_name": "Asunción",
                    "population_total": population_total,
                    "population_urban": population_urban,
                    "population_rural": population_rural,
                }
            )
            district_seq = 0
            continue

        if department_header.match(label):
            current_department_name = department_header.sub("", label).strip()
            current_department_code = department_code_from_row(label)
            district_seq = 0
            department_rows.append(
                {
                    "department_code": current_department_code,
                    "department_name": current_department_name,
                    "population_total": population_total,
                    "population_urban": population_urban,
                    "population_rural": population_rural,
                }
            )
            continue

        if current_department_code is None or current_department_name is None:
            continue

        district_seq += 1
        district_code = cartography.resolve(current_department_code, label)
        code_source = "cartography"
        if district_code is None:
            district_code = str(district_seq).zfill(2)
            code_source = "census_table_order"

        district_rows.append(
            {
                "department_code": current_department_code,
                "department_name": current_department_name,
                "district_code": district_code,
                "district_name": label,
                "population_total": population_total,
                "population_urban": population_urban,
                "population_rural": population_rural,
                "_district_code_source": code_source,
            }
        )

    if national_total is None:
        msg = "National total row missing from Cuadro A1."
        raise ValueError(msg)

    districts = pd.DataFrame(district_rows)
    departments = pd.DataFrame(department_rows)

    if "_district_code_source" in districts.columns:
        districts = districts.drop(columns=["_district_code_source"])

    return districts, departments, national_total


def parse_datos_json(content: bytes) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    payload = json.loads(content.decode("utf-8"))
    # datos.gov.py exports vary; delegate to XLSX if structure is unfamiliar.
    if isinstance(payload, dict) and "rows" in payload:
        rows = payload["rows"]
    elif isinstance(payload, list):
        rows = payload
    else:
        msg = "Unsupported datos.gov.py JSON layout; refresh from INE XLSX."
        raise ValueError(msg)

    district_records: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if "population_total" not in row and "total" in row:
            row = {
                **row,
                "population_total": row.get("total"),
                "population_urban": row.get("urban") or row.get("urbana"),
                "population_rural": row.get("rural"),
            }
        if "department_code" not in row or "district_name" not in row:
            continue
        district_records.append(
            {
                "department_code": str(row["department_code"]).zfill(2),
                "department_name": row.get("department_name", ""),
                "district_code": str(row.get("district_code", "")).zfill(2),
                "district_name": row["district_name"],
                "population_total": int(row["population_total"]),
                "population_urban": int(row["population_urban"])
                if row.get("population_urban") is not None
                else None,
                "population_rural": int(row["population_rural"])
                if row.get("population_rural") is not None
                else None,
            }
        )

    if not district_records:
        msg = "datos.gov.py JSON did not contain expected district rows."
        raise ValueError(msg)

    districts = pd.DataFrame(district_records)
    departments = (
        districts.groupby(
            ["department_code", "department_name"], as_index=False
        )[["population_total", "population_urban", "population_rural"]]
        .sum()
        .astype(
            {
                "population_total": "int64",
                "population_urban": "Int64",
                "population_rural": "Int64",
            }
        )
    )
    national_total = int(departments["population_total"].sum())
    return districts, departments, national_total


def parse_siepy_json(content: bytes) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    # SIEPY layout is not stable for census during beta; require XLSX fallback.
    msg = (
        "SIEPY JSON parsing for Cuadro A1 is not implemented in this release; "
        "re-run without SIEPY_API_KEY to use the INE XLSX fallback."
    )
    raise NotImplementedError(msg)


def write_outputs(
    districts: pd.DataFrame,
    departments: pd.DataFrame,
    fetch: FetchResult,
    national_total: int,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    districts.to_parquet(output_dir / "district_population_2022.parquet", index=False)
    departments.to_parquet(
        output_dir / "department_population_2022.parquet", index=False
    )

    dept_sum = int(departments["population_total"].sum())
    join_note = (
        "Join census tables to INE cartography with (department_code, district_code). "
        "District codes prefer local KMZ Distrito layers under data/raw/ when present; "
        "when cartography is missing (e.g. RAR-only archives) or names diverge, "
        "district_code falls back to the row order within each department in Cuadro A1. "
        "Normalize unicode and accents before matching district_name to DIST_DESC."
    )

    sources = {
        "census_year": CENSUS_YEAR,
        "publication_title": CANONICAL_TITLE,
        "source_urls": fetch.source_urls,
        "retrieved_at": date.today().isoformat(),
        "parser": fetch.parser,
        "expected_national_population_total": EXPECTED_NATIONAL_POPULATION,
        "computed_national_population_total": national_total,
        "department_population_sum": dept_sum,
        "department_count": int(len(departments)),
        "district_count": int(len(districts)),
        "api_key_required": fetch.parser == "siepy_json",
        "siepy_open_api_documentation": f"{SIEPY_BASE}/portal/open-api",
        "http_fallback_urls": [
            PUBLICATION_INDEX_URL,
            DATOS_GOV_JSON_URL,
        ],
        "notes": fetch.notes
        + [
            join_note,
            (
                "Department codes follow INE cartography (00 Asunción, 01 Concepción, …, "
                "17 Alto Paraguay)."
            ),
        ],
    }
    (output_dir / "sources.json").write_text(
        json.dumps(sources, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def validate(
    districts: pd.DataFrame, departments: pd.DataFrame, national_total: int
) -> None:
    asuncion = districts[districts["department_code"] == "00"]
    if asuncion.empty or int(asuncion["population_total"].iloc[0]) <= 0:
        msg = "Asunción district population missing or non-positive."
        raise ValueError(msg)

    if len(departments) != 18:
        msg = f"Expected 18 department rows, got {len(departments)}."
        raise ValueError(msg)

    dept_sum = int(departments["population_total"].sum())
    if dept_sum != national_total:
        msg = (
            f"Department totals ({dept_sum}) do not match national total "
            f"from source ({national_total})."
        )
        raise ValueError(msg)

    if national_total != EXPECTED_NATIONAL_POPULATION:
        msg = (
            f"National population {national_total} differs from published "
            f"Cuadro A1 total {EXPECTED_NATIONAL_POPULATION}."
        )
        raise ValueError(msg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for interim parquet files and sources.json",
    )
    args = parser.parse_args()
    output_dir = args.output_dir

    fetch = acquire_source()

    if fetch.parser == "ine_xlsx":
        districts, departments, national_total = parse_ine_xlsx(fetch.content)
    elif fetch.parser == "datos_json":
        districts, departments, national_total = parse_datos_json(fetch.content)
    elif fetch.parser == "siepy_json":
        districts, departments, national_total = parse_siepy_json(fetch.content)
    else:
        msg = f"Unknown parser {fetch.parser!r}"
        raise RuntimeError(msg)

    validate(districts, departments, national_total)
    write_outputs(districts, departments, fetch, national_total, output_dir)
    print(
        f"Wrote {len(districts)} districts and {len(departments)} departments to "
        f"{output_dir}"
    )


if __name__ == "__main__":
    main()