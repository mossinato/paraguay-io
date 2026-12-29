"""Prepare the CNPV 2022 tabulations for the shared indicator format.

Writes one file per indicator and geography::

    indicators/<geography>/<indicator id>.json

Its ``build_indicator`` object holds the exact keyword arguments of
``scripts/indicator_format.build_indicator``. Values are not masked. The
``disclosure`` object lists the areas that fall under the recommended
minimum-count rule, and ``quality`` the areas where many people did not answer.
``apply_minimum_count`` applies the rule at publication time. Nothing is written
under ``public/``. Standard library only::

    python -m scripts.redatam.indicators --output data/raw/redatam
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.indicator_format import quantile_breaks, rounded
from scripts.redatam.areas import write_csv
from scripts.redatam.catalog import (
    ENTITY_LABELS,
    NOT_INVESTIGATED,
    NOT_REPORTED,
    TABLES_BY_ID,
    VALID,
)
from scripts.redatam.client import PORTAL_URL
from scripts.redatam.extract import DEFAULT_OUTPUT, read_gzip_json, write_gzip_json
from scripts.redatam.tables import Key
from scripts.redatam.tidy import read_areas

YEAR = 2022
QUERY_URL = f"{PORTAL_URL}#/2/spc/spc/cen22"

GEOGRAPHY_LEVELS = {
    "asuncion-neighborhood": "barrio",
    "paraguay-neighborhood": "barrio",
    "paraguay-district": "district",
}
# Suggested registry entry: the shared format has no national barrio geography yet.
PROPOSED_GEOGRAPHY = {
    "id": "paraguay-neighborhood",
    "region_id": "paraguay",
    "level": "neighborhood",
    "label": "Neighborhoods and localities of Paraguay",
    "boundary_url": "/data/paraguay/neighborhoods.geojson",
    "code_properties": ["clave_bar"],
    "name_property": "name",
    "parent_name_property": "district_name",
    "area_count": 7994,
    "area_names": None,
}

MIN_BASE = 50
MIN_BASE_SENSITIVE = 100
MIN_CASES_SENSITIVE = 5
HIGH_NON_RESPONSE = 0.2

# The registry has no reason for "nobody answered"; the closest honest one is this.
FORMAT_REASONS = {NOT_REPORTED: "not_applicable"}

Condition = Mapping[int, Collection[int]]
AGE_15_PLUS = (3, 4, 5)
AGE_25_PLUS = (4, 5)
WORK_AGE = 2


@dataclass(frozen=True)
class Definition:
    """A share (or a mean) computed from one tidy table.

    ``part`` and ``base`` map a column position to the accepted codes. Cases that
    did not answer are left out of the base.
    """

    id: str
    label: str
    description: str
    table: str
    part: Condition
    base: Condition | None = None
    group: str | None = None
    unit: str = "percent"
    decimals: int = 1
    mean: bool = False


def share(
    indicator_id: str, label: str, description: str, table: str, codes: Collection[int],
    group: str | None = None, base: Condition | None = None,
) -> Definition:
    return Definition(indicator_id, label, description, table, {0: codes}, base, group)


CHILDREN = "Households with children"
SIZE = "Household size"
LEVEL = "Education level"
LABOR = "Employment status"
WORK = "Occupation and industry"
LANGUAGES = "Languages spoken"
NBI = "Unmet basic needs (NBI)"

ADULTS = {1: AGE_15_PLUS}
ADULTS_25 = {1: AGE_25_PLUS}
WORKERS = {1: (WORK_AGE,)}

DEFINITIONS: tuple[Definition, ...] = (
    share("share-aged-0-4", "Residents aged 0 to 4",
          "Residents aged 0 to 4 as a share of all residents.", "age-sex", (1,),
          "Detailed age groups"),
    share("share-aged-5-9", "Residents aged 5 to 9",
          "Residents aged 5 to 9 as a share of all residents.", "age-sex", (2,),
          "Detailed age groups"),
    share("share-aged-10-14", "Residents aged 10 to 14",
          "Residents aged 10 to 14 as a share of all residents.", "age-sex", (3,),
          "Detailed age groups"),
    share("share-aged-15-19", "Residents aged 15 to 19",
          "Residents aged 15 to 19 as a share of all residents.", "age-sex", (4,),
          "Detailed age groups"),
    share("share-aged-20-29", "Residents aged 20 to 29",
          "Residents aged 20 to 29 as a share of all residents.", "age-sex", (5, 6),
          "Detailed age groups"),
    share("share-aged-30-44", "Residents aged 30 to 44",
          "Residents aged 30 to 44 as a share of all residents.", "age-sex", (7, 8, 9),
          "Detailed age groups"),
    share("share-aged-45-64", "Residents aged 45 to 64",
          "Residents aged 45 to 64 as a share of all residents.", "age-sex", range(10, 14),
          "Detailed age groups"),
    share("share-aged-65-79", "Residents aged 65 to 79",
          "Residents aged 65 to 79 as a share of all residents.", "age-sex", range(14, 17),
          "Detailed age groups"),
    share("share-aged-80-plus", "Residents aged 80 and over",
          "Residents aged 80 and over as a share of all residents.", "age-sex", (17,),
          "Detailed age groups"),
    share("households-with-children", "Households with someone under 18",
          "Households with at least one member under 18.", "households-by-children",
          (1, 2, 3, 4), CHILDREN),
    share("households-with-3-plus-children", "Households with 3 or more under 18",
          "Households with at least three members under 18.", "households-by-children",
          (3, 4), CHILDREN),
    share("grandchildren-of-head", "Children living as grandchildren of the head",
          "Residents under 18 who are grandchildren of the household head.",
          "relationship-under-18", (5,), CHILDREN),
    Definition("mean-children-ever-born", "Children ever born per woman",
               "Average number of children ever born alive to women aged 12 and over. It rises "
               "with the age of the women, so compare it together with the age groups.",
               "children-ever-born", {}, None, CHILDREN, "children_per_woman", 2, True),
    share("households-6-plus-members", "Households with 6 or more members",
          "Households with at least six members.", "household-size", range(6, 11), SIZE),
    share("tertiary-education-25-plus", "Tertiary education, ages 25 and over",
          "Residents aged 25 and over whose highest level is university or other tertiary.",
          "education-level", (7,), LEVEL, ADULTS_25),
    share("up-to-primary-25-plus", "Primary education or less, ages 25 and over",
          "Residents aged 25 and over with no schooling, initial, or primary education (including "
          "the third cycle).", "education-level", (1, 3, 4, 5), LEVEL, ADULTS_25),
    Definition("mean-years-of-study", "Years of study, ages 15 and over",
               "Average completed years of study of residents aged 15 and over.",
               "years-of-study", {}, ADULTS, LEVEL, "years", 1, True),
    share("illiteracy-15-plus", "Cannot read and write, ages 15 and over",
          "Residents aged 15 and over who cannot read and write.", "literacy", (6,), LEVEL, ADULTS),
    share("labor-force-participation", "Labor force participation, ages 15 and over",
          "Residents aged 15 and over who work or look for work.", "activity-condition", (1, 2),
          LABOR, WORKERS),
    Definition("unemployment-rate", "Unemployment rate, ages 15 and over",
               "Unemployed residents as a share of the labor force aged 15 and over.",
               "activity-condition", {0: (2,)}, {0: (1, 2), 1: (WORK_AGE,)}, LABOR),
    share("self-employed", "Self-employed workers",
          "Employed residents aged 15 and over who work on their own account.",
          "employment-category", (1,), LABOR, WORKERS),
    share("public-employees", "Public employees",
          "Employed residents aged 15 and over who work for the public sector.",
          "employment-category", (3,), LABOR, WORKERS),
    share("professionals-and-managers", "Managers and professionals",
          "Employed residents aged 15 and over who are managers or science and intellectual "
          "professionals.", "occupation", (1, 2), WORK, WORKERS),
    share("elementary-occupations", "Elementary occupations",
          "Employed residents aged 15 and over in elementary occupations.", "occupation", (9,),
          WORK, WORKERS),
    share("works-in-agriculture", "Work in agriculture",
          "Employed residents aged 15 and over in agriculture, livestock, forestry, or fishing.",
          "industry", (1,), WORK, WORKERS),
    share("works-in-commerce", "Work in commerce",
          "Employed residents aged 15 and over in wholesale or retail trade and vehicle repair.",
          "industry", (7,), WORK, WORKERS),
    share("born-abroad", "Born abroad", "Residents born in another country.", "birthplace", (3,)),
    share("born-in-other-district", "Born in another district",
          "Residents born in another district of Paraguay.", "birthplace", (2,)),
    share("moved-since-2017", "Lived elsewhere in 2017",
          "Residents aged 5 and over who lived in another district or country in 2017.",
          "residence-2017", (2, 3)),
    share("speaks-guarani", "Speaks Guaraní",
          "Residents aged 3 and over who speak Guaraní. The indigenous census did not ask this.",
          "speaks-guarani", (1,), LANGUAGES),
    share("speaks-spanish", "Speaks Spanish",
          "Residents aged 3 and over who speak Spanish. The indigenous census did not ask this.",
          "speaks-spanish", (2,), LANGUAGES),
    share("speaks-portuguese", "Speaks Portuguese",
          "Residents aged 3 and over who speak Portuguese. The indigenous census did not ask this.",
          "speaks-portuguese", (4,), LANGUAGES),
    share("speaks-english", "Speaks English",
          "Residents aged 3 and over who speak English. The indigenous census did not ask this.",
          "speaks-english", (6,), LANGUAGES),
    share("indigenous-residents", "Indigenous residents",
          "Residents who belong to an indigenous people.", "indigenous-belonging", (1,)),
    share("nbi-any", "At least one unmet basic need",
          "Households with at least one of INE's four unmet basic needs.", "nbi-any", (1,), NBI),
    share("nbi-dwelling-quality", "Unmet need: dwelling quality",
          "Households with an unmet need in dwelling quality.", "nbi-dwelling-quality", (1,), NBI),
    share("nbi-sanitation", "Unmet need: sanitary infrastructure",
          "Households with an unmet need in sanitary infrastructure.", "nbi-sanitation", (1,), NBI),
    share("nbi-education", "Unmet need: access to education",
          "Households with an unmet need in access to education.", "nbi-education", (1,), NBI),
    share("nbi-subsistence", "Unmet need: subsistence capacity",
          "Households with an unmet need in subsistence capacity.", "nbi-subsistence", (1,), NBI),
    share("households-with-death-2021", "Households with a death in 2021",
          "Households that reported a member's death between January and December 2021.",
          "household-deaths", (1,)),
)


def accepts(condition: Condition | None, key: Key) -> bool:
    return all(key[position] in codes for position, codes in (condition or {}).items())


@dataclass(frozen=True)
class Estimate:
    value: float | None
    base: int
    cases: int
    not_reported: int


def estimate(
    definition: Definition, counts: Mapping[Key, int], statuses: Mapping[int, str]
) -> Estimate:
    """Value of one area. The base holds only cases that answered the question."""
    base = cases = not_reported = 0
    weighted = 0
    age_only = {
        position: codes for position, codes in (definition.base or {}).items() if position
    }
    for key, count in counts.items():
        status = statuses[key[0]]
        if status == NOT_REPORTED and accepts(age_only, key):
            not_reported += count
        if status != VALID or not accepts(definition.base, key):
            continue
        base += count
        weighted += key[0] * count
        if accepts(definition.part, key):
            cases += count
    if not base:
        return Estimate(None, 0, 0, not_reported)
    value = weighted / base if definition.mean else cases / base * 100
    return Estimate(value, base, base if definition.mean else cases, not_reported)


def disclosure_reason(item: Estimate, sensitive: bool) -> str | None:
    """Why a published value could point to a few people, or None."""
    if item.value is None:
        return None
    if item.base < (MIN_BASE_SENSITIVE if sensitive else MIN_BASE):
        return "small_base"
    if sensitive and 0 < item.cases < MIN_CASES_SENSITIVE:
        return "few_cases"
    return None


def apply_minimum_count(payload: Mapping[str, Any], reason: str) -> dict[str, Any]:
    """``build_indicator`` arguments with the flagged areas set to missing.

    ``reason`` has to be registered in ``MISSING_REASONS``. "suppressed" means that the
    source withheld the value, which is not the case here, so register one for our rule.
    """
    arguments = dict(payload["build_indicator"])
    flagged = payload["disclosure"]["flagged"]
    arguments["values"] = {
        code: None if code in flagged else value for code, value in arguments["values"].items()
    }
    arguments["missing"] = arguments["missing"] | dict.fromkeys(flagged, reason)
    return arguments


def read_tidy(path: Path) -> dict[str, Counter[Key]]:
    areas: dict[str, Counter[Key]] = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for area, *codes, count, _ in reader:
            counts = areas.setdefault(area, Counter())
            if count and count != "0":
                counts[tuple(int(code) for code in codes)] += int(count)
    return areas


def read_reasons(path: Path) -> dict[str, str]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return {
            row["area_code"]: row["missing_reason"]
            for row in csv.DictReader(handle)
            if row["missing_reason"]
        }


def build_payload(
    definition: Definition,
    geography: str,
    counts: Mapping[str, Mapping[Key, int]],
    reasons: Mapping[str, str],
    statuses: Mapping[int, str],
    source: Mapping[str, str],
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    table = TABLES_BY_ID[definition.table]
    estimates = {area: estimate(definition, item, statuses) for area, item in counts.items()}
    values: dict[str, float | int | None] = {}
    missing: dict[str, str] = {}
    flagged: dict[str, str] = {}
    high_non_response: dict[str, float] = {}
    for area, item in estimates.items():
        if item.value is None:
            reason = reasons.get(area, "not_applicable")
            values[area] = None
            missing[area] = FORMAT_REASONS.get(reason, reason)
            continue
        values[area] = rounded(item.value)
        problem = disclosure_reason(item, table.sensitive)
        if problem:
            flagged[area] = problem
        rate = item.not_reported / (item.base + item.not_reported)
        if rate > HIGH_NON_RESPONSE:
            high_non_response[area] = rounded(rate * 100, 1)

    classified = [value for area, value in values.items() if area not in flagged]
    entity = ENTITY_LABELS[table.entity]
    notes = [f"Universe: {table.universe}."]
    if any(item.not_reported for item in estimates.values()):
        notes.append(f"{entity.capitalize()} that did not answer are left out of the base.")
    notes += table.notes
    return {
        "build_indicator": {
            "indicator_id": definition.id,
            "label": definition.label,
            "description": definition.description,
            "theme": table.theme,
            "group": definition.group,
            "geography": geography,
            "unit": definition.unit,
            "decimals": definition.decimals,
            "year": YEAR,
            "basis": "census",
            "source": dict(source),
            "values": values,
            "missing": missing,
            "breaks": quantile_breaks(classified, decimals=definition.decimals),
            "notes": notes,
            "reference": dict(reference),
        },
        "disclosure": {
            "sensitive": table.sensitive,
            "minimum_base": MIN_BASE_SENSITIVE if table.sensitive else MIN_BASE,
            "minimum_cases": MIN_CASES_SENSITIVE if table.sensitive else None,
            "flagged": flagged,
        },
        "quality": {
            "high_non_response_percent": high_non_response,
            "base": {area: item.base for area, item in estimates.items() if item.base},
        },
    }


def deficit_payloads(raw: Path, districts: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Counts of dwellings by district. INE publishes them as district totals."""
    from scripts.redatam.catalog import DEFICIT_FIELDS

    path = raw / "district" / "district-housing-deficit.json.gz"
    raw_payload = read_gzip_json(path)
    rows = {
        row["values"][0]: [int(value) for value in row["values"][2:]]
        for row in raw_payload["tables"]["DEFICIT"]["data"]
    }
    source = source_for(path, "Déficit habitacional", ", ".join(DEFICIT_FIELDS))
    labels = {
        "DCUANV": ("housing-deficit-new-dwellings", "Housing deficit: new dwellings needed",
                   "Estimated number of new dwellings needed (quantitative deficit)."),
        "DCUALT": ("housing-deficit-to-improve", "Housing deficit: dwellings to improve or expand",
                   ("Occupied dwellings that need expansion, improvement, or both (qualitative "
                   "deficit).")),
    }
    payloads = {}
    for position, field in enumerate(DEFICIT_FIELDS):
        if field not in labels:
            continue
        indicator_id, label, description = labels[field]
        values = {code: rows[code][position] for code in districts}
        payloads[indicator_id] = {
            "build_indicator": {
                "indicator_id": indicator_id, "label": label, "description": description,
                "theme": "housing", "group": "Housing deficit", "geography": "paraguay-district",
                "unit": "dwellings", "decimals": 0, "year": YEAR, "basis": "census",
                "source": source, "values": values, "missing": {},
                "breaks": quantile_breaks(values.values(), decimals=0),
                "notes": [("Universe: Occupied private dwellings, without those that did not report "
                          "their materials."),
                          "Counts, not rates: large districts have more dwellings."],
                "reference": None,
            },
            "disclosure": {"sensitive": False, "minimum_base": None, "minimum_cases": None,
                           "flagged": {}},
            "quality": {"high_non_response_percent": {}, "base": {}},
        }
    return payloads


def source_for(path: Path, title: str, variables: str) -> dict[str, str]:
    return {
        "name": "INE, Censo Nacional de Población y Viviendas 2022 (REDATAM)",
        "table": f"REDATAM cen22: {title} ({variables})",
        "url": QUERY_URL,
        "publication_url": PORTAL_URL,
        # REDATAM gives no publication date, so this is the day of the query.
        "last_modified": read_gzip_json(path)["retrieved_at"][:10],
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def total_counts(counts: Iterable[Mapping[Key, int]]) -> Counter[Key]:
    total: Counter[Key] = Counter()
    for item in counts:
        total.update(item)
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    tidy = args.output / "tidy"
    raw = args.output / "raw"
    codebook = json.loads((tidy / "codebook.json").read_text(encoding="utf-8"))
    areas = read_areas(args.output)
    asuncion = {area["area_code"] for area in areas if area["district_code"] == "0000"}
    keep: dict[str, Callable[[str], bool]] = {
        "asuncion-neighborhood": asuncion.__contains__,
        "paraguay-neighborhood": lambda _: True,
        "paraguay-district": lambda _: True,
    }

    summary: list[dict[str, Any]] = []

    def save(geography: str, payload: dict[str, Any]) -> None:
        arguments = payload["build_indicator"]
        write_gzip_json(
            args.output / "indicators" / geography / f"{arguments['indicator_id']}.json.gz", payload
        )
        reasons = Counter(arguments["missing"].values())
        summary.append(
            {
                "geography": geography,
                "indicator_id": arguments["indicator_id"],
                "areas": len(arguments["values"]),
                "with_value": len(arguments["values"]) - len(arguments["missing"]),
                **{reason: reasons[reason] for reason in (
                    "uninhabited", "not_published", "not_applicable", NOT_INVESTIGATED)},
                "sensitive": payload["disclosure"]["sensitive"],
                "flagged_by_minimum_count": len(payload["disclosure"]["flagged"]),
                "high_non_response": len(payload["quality"]["high_non_response_percent"]),
                "national_value": (arguments["reference"] or {}).get("value", ""),
            }
        )

    by_table: dict[str, list[Definition]] = {}
    for definition in DEFINITIONS:
        by_table.setdefault(definition.table, []).append(definition)
    for table_id, definitions in by_table.items():
        columns = codebook[table_id]["columns"]
        first = next(iter(columns.values()))["categories"]
        statuses = {int(code): item["status"] for code, item in first.items()}
        source = source_for(
            raw / "national" / f"{table_id}.json.gz",
            codebook[table_id]["title"],
            ", ".join(item["redatam_variable"] for item in columns.values()),
        )
        levels = {
            level: (
                read_tidy(tidy / level / f"{table_id}.csv.gz"),
                read_reasons(tidy / level / f"{table_id}.areas.csv.gz"),
            )
            for level in ("barrio", "district")
        }
        # District totals include residents without an official barrio code.
        country = total_counts(levels["district"][0].values())
        city = levels["district"][0]["0000"]
        for definition in definitions:
            for geography, level in GEOGRAPHY_LEVELS.items():
                counts, reasons = levels[level]
                selected = {code: item for code, item in counts.items() if keep[geography](code)}
                is_city = geography == "asuncion-neighborhood"
                overall = estimate(definition, city if is_city else country, statuses).value
                reference = {
                    "label": "Asunción" if is_city else "Paraguay",
                    "value": rounded(overall or 0),
                    "note": "Computed from the same REDATAM table.",
                }
                save(
                    geography,
                    build_payload(
                        definition, geography, selected, reasons, statuses, source, reference
                    ),
                )
        print(table_id, flush=True)

    for payload in deficit_payloads(raw, sorted({area["district_code"] for area in areas})).values():
        save("paraguay-district", payload)
    write_csv(args.output / "indicators" / "coverage.csv", summary[0], summary)
    path = args.output / "indicators" / "proposed-geography.json"
    path.write_text(json.dumps(PROPOSED_GEOGRAPHY, indent=1, ensure_ascii=False) + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
