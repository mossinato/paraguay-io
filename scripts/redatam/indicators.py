"""Prepare the CNPV 2022 tabulations for the shared indicator format.

Writes one file per indicator and geography::

    indicators/<geography>/<indicator id>.json

Its ``build_indicator`` object holds the exact keyword arguments of
``scripts/indicator_format.build_indicator``. The minimum-count rule is already
applied there: a hidden area has no value and no counts. ``disclosure`` lists the
hidden areas, and ``quality`` the areas where many people did not answer. Nothing
is written under ``public/``; ``scripts/redatam/publish.py`` does that. Standard
library only::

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
# INE releases counts of any size, so this rule is ours. It is documented in
# docs/INDICATOR_FORMAT.md under "Small numbers".
MIN_BASE = 50
MIN_BASE_SENSITIVE = 100
MIN_CASES_SENSITIVE = 5
SMALL_COUNT = "small_count"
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
    did not answer are left out of the base. ``who`` and ``whole`` name the
    numerator and the universe for readers.
    """

    id: str
    label: str
    who: str
    whole: str
    table: str
    part: Condition
    base: Condition | None = None
    group: str | None = None
    unit: str = "percent"
    decimals: int = 1
    mean: bool = False
    # Cases that count as "did not answer" whatever their other answers are.
    unknown: Condition | None = None

    @property
    def description(self) -> str:
        return f"{self.who}." if self.mean else f"{self.who}, as a share of {self.whole}."


def share(
    indicator_id: str, label: str, who: str, whole: str, table: str, codes: Collection[int],
    group: str | None = None, base: Condition | None = None,
) -> Definition:
    return Definition(indicator_id, label, who, whole, table, {0: codes}, base, group)


AGES = "Detailed age groups"
CHILDREN = "Households with children"
SIZE = "Household size"
LEVEL = "Education level"
LABOR = "Employment status"
WORK = "Occupation and industry"
LANGUAGES = "Languages spoken"
NBI = "Unmet basic needs (NBI)"
DEATHS = "households-with-death-2021"

# Second column of the migration tables. People who did not say where they live may
# be residents, so they count as non-answers instead of disappearing.
USUAL_RESIDENTS = {1: (1,)}
RESIDENCE_UNKNOWN = {1: (9,)}
ADULTS = {1: AGE_15_PLUS}
ADULTS_25 = {1: AGE_25_PLUS}
WORKERS = {1: (WORK_AGE,)}

RESIDENTS = "all residents"
RESIDENTS_15 = "residents aged 15 and over"
RESIDENTS_25 = "residents aged 25 and over"
EMPLOYED = "employed residents aged 15 and over"
HOUSEHOLDS = "all households, including those in collective dwellings"
PRIVATE = "households in occupied private dwellings"
SPEAKERS = "residents aged 3 and over counted with the national census form"


def age_share(first: int, last: int | None, codes: Collection[int]) -> Definition:
    ages = f"{first} to {last}" if last else f"{first} and over"
    # Two digits keep the ages in order in the picker, which sorts by id.
    suffix = f"{last:02d}" if last else "plus"
    return share(f"share-aged-{first:02d}-{suffix}", f"Residents aged {ages}",
                 f"Residents aged {ages}", RESIDENTS, "age-sex", codes, AGES)


def migration(
    indicator_id: str, label: str, who: str, whole: str, table: str, codes: Collection[int]
) -> Definition:
    return Definition(indicator_id, label, who, whole, table, {0: codes}, USUAL_RESIDENTS,
                      unknown=RESIDENCE_UNKNOWN)


def language(name: str, code: int) -> Definition:
    slug = name.lower().replace("í", "i")
    return share(f"speaks-{slug}", f"Speaks {name}", f"Residents who speak {name}", SPEAKERS,
                 f"speaks-{slug}", (code,), LANGUAGES)


DEFINITIONS: tuple[Definition, ...] = (
    age_share(0, 4, (1,)),
    age_share(5, 9, (2,)),
    age_share(10, 14, (3,)),
    age_share(15, 19, (4,)),
    age_share(20, 29, (5, 6)),
    age_share(30, 44, (7, 8, 9)),
    age_share(45, 64, range(10, 14)),
    age_share(65, 79, range(14, 17)),
    age_share(80, None, (17,)),
    share("households-with-children", "Households with someone under 18",
          "Households with at least one member under 18", HOUSEHOLDS, "households-by-children",
          (1, 2, 3, 4), CHILDREN),
    share("households-with-3-plus-children", "Households with 3 or more under 18",
          "Households with at least three members under 18", HOUSEHOLDS,
          "households-by-children", (3, 4), CHILDREN),
    share("grandchildren-of-head", "Under 18, grandchildren of the household head",
          "Residents under 18 who are grandchildren of the household head",
          "residents under 18", "relationship-under-18", (5,), CHILDREN),
    Definition("mean-children-ever-born", "Children ever born per woman",
               "Average number of children ever born alive to women aged 12 and over",
               "women aged 12 and over", "children-ever-born", {}, None, CHILDREN,
               "children_per_woman", 2, True),
    share("households-6-plus-members", "Households with 6 or more members",
          "Households with at least six members", HOUSEHOLDS, "household-size", range(6, 11),
          SIZE),
    share("tertiary-education-25-plus", "Tertiary education, ages 25 and over",
          "Residents whose highest level is university or other tertiary education",
          RESIDENTS_25, "education-level", (7,), LEVEL, ADULTS_25),
    share("up-to-primary-25-plus", "Primary education or less, ages 25 and over",
          "Residents with no schooling, initial, or primary education (including the third cycle)",
          RESIDENTS_25, "education-level", (1, 3, 4, 5), LEVEL, ADULTS_25),
    Definition("mean-years-of-study", "Years of study, ages 15 and over",
               "Average completed years of study of residents aged 15 and over", RESIDENTS_15,
               "years-of-study", {}, ADULTS, LEVEL, "years", 1, True),
    share("illiteracy-15-plus", "Cannot read and write, ages 15 and over",
          "Residents who cannot read and write", RESIDENTS_15, "literacy", (6,), LEVEL, ADULTS),
    share("labor-force-participation", "Labor force participation, ages 15 and over",
          "Residents who work or look for work", RESIDENTS_15, "activity-condition", (1, 2),
          LABOR, WORKERS),
    Definition("unemployment-rate", "Unemployment rate, ages 15 and over",
               "Unemployed residents", "the labor force aged 15 and over", "activity-condition",
               {0: (2,)}, {0: (1, 2), 1: (WORK_AGE,)}, LABOR),
    share("self-employed", "Self-employed workers", "Residents who work on their own account",
          EMPLOYED, "employment-category", (1,), LABOR, WORKERS),
    share("public-employees", "Public employees", "Residents who work for the public sector",
          EMPLOYED, "employment-category", (3,), LABOR, WORKERS),
    share("professionals-and-managers", "Managers and professionals",
          "Managers, and science and intellectual professionals", EMPLOYED, "occupation",
          (1, 2), WORK, WORKERS),
    share("elementary-occupations", "Elementary occupations",
          "Workers in elementary occupations", EMPLOYED, "occupation", (9,), WORK, WORKERS),
    share("works-in-agriculture", "Work in agriculture",
          "Workers in agriculture, livestock, forestry, or fishing", EMPLOYED, "industry", (1,),
          WORK, WORKERS),
    share("works-in-commerce", "Work in commerce",
          "Workers in wholesale or retail trade and vehicle repair", EMPLOYED, "industry", (7,),
          WORK, WORKERS),
    migration("born-abroad", "Born abroad", "Usual residents born in another country",
              "usual residents", "birthplace", (3,)),
    migration("born-in-other-district", "Born in another district",
              "Usual residents born in another district of Paraguay", "usual residents",
              "birthplace", (2,)),
    migration("moved-since-2017", "Lived elsewhere in 2017",
              "Usual residents who lived in another district or country in 2017",
              "usual residents aged 5 and over", "residence-2017", (2, 3)),
    language("Guaraní", 1),
    language("Spanish", 2),
    language("Portuguese", 4),
    language("English", 6),
    share("indigenous-residents", "Indigenous residents",
          "Residents who belong to an indigenous people", RESIDENTS, "indigenous-belonging",
          (1,)),
    share("nbi-any", "At least one unmet basic need",
          "Households with at least one of INE's four unmet basic needs", PRIVATE, "nbi-any",
          (1,), NBI),
    share("nbi-dwelling-quality", "Unmet need: dwelling quality",
          "Households with an unmet need in dwelling quality", PRIVATE, "nbi-dwelling-quality",
          (1,), NBI),
    share("nbi-sanitation", "Unmet need: sanitary infrastructure",
          "Households with an unmet need in sanitary infrastructure", PRIVATE, "nbi-sanitation",
          (1,), NBI),
    share("nbi-education", "Unmet need: access to education",
          "Households with an unmet need in access to education", PRIVATE, "nbi-education",
          (1,), NBI),
    share("nbi-subsistence", "Unmet need: subsistence capacity",
          "Households with an unmet need in subsistence capacity", PRIVATE, "nbi-subsistence",
          (1,), NBI),
    share(DEATHS, "Households with a death in 2021",
          "Households that reported a member's death between January and December 2021",
          PRIVATE, "household-deaths", (1,)),
)

# What a reader has to know about one table. ``Table.notes`` is for data work.
MOVED_NOTE = (
    "Usual residents are people counted in the district where they usually live. Visitors are "
    "left out. INE's printed tables also count residents who were in another district on census "
    "day, so their figures differ."
)
LANGUAGE_NOTE = "The indigenous census form did not ask which languages a person speaks."
NBI_NOTE = "INE's published table is up to 0.05 percentage points higher for Asunción."
READER_NOTES: dict[str, str] = {
    "children-ever-born": (
        "The average rises with the age of the women, so read it together with the age groups."
    ),
    "birthplace": MOVED_NOTE,
    "residence-2017": MOVED_NOTE,
    "speaks-guarani": LANGUAGE_NOTE,
    "speaks-spanish": LANGUAGE_NOTE,
    "speaks-portuguese": LANGUAGE_NOTE,
    "speaks-english": LANGUAGE_NOTE,
    "nbi-any": NBI_NOTE,
    "nbi-dwelling-quality": NBI_NOTE,
}
# Indicators left out of a geography.
NOT_MAPPED: dict[str, Collection[str]] = {
    # The rule would hide two thirds of the country's neighborhoods.
    "paraguay-neighborhood": (DEATHS,),
    # ``scripts/export_district_indicators.py`` publishes these measures from INE's workbooks.
    "paraguay-district": (
        "born-abroad", "born-in-other-district", "illiteracy-15-plus",
        "labor-force-participation", "mean-years-of-study", "nbi-any", "nbi-dwelling-quality",
        "nbi-education", "nbi-sanitation", "nbi-subsistence", "tertiary-education-25-plus",
        "up-to-primary-25-plus",
    ),
}
DEFICIT_IDS = ("housing-deficit-new-dwellings", "housing-deficit-to-improve")
AREA_NOUNS = {"barrio": "neighborhoods", "district": "districts"}


def accepts(condition: Condition | None, key: Key) -> bool:
    return all(key[position] in codes for position, codes in (condition or {}).items())


@dataclass(frozen=True)
class Estimate:
    value: float | None
    base: int
    cases: int
    not_reported: int

    @property
    def non_response(self) -> float:
        asked = self.base + self.not_reported
        return self.not_reported / asked if asked else 0.0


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
        if definition.unknown and accepts(definition.unknown, key):
            not_reported += count
            continue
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
    """Why a value could point to a few people, or None."""
    if item.value is None:
        return None
    if item.base < (MIN_BASE_SENSITIVE if sensitive else MIN_BASE):
        return "small_base"
    if sensitive and 0 < item.cases < MIN_CASES_SENSITIVE:
        return "few_cases"
    return None


def cover_hidden(
    hidden: Collection[str],
    sizes: Mapping[str, int],
    parents: Mapping[str, str],
    enough: Callable[[list[int]], bool],
) -> set[str]:
    """More areas to hide, so that no district total gives a hidden count away.

    A district total minus the visible neighborhoods is the sum of the hidden
    ones. ``enough`` says whether the hidden ``sizes`` of one district are safe
    together. Until they are, the next smallest area is hidden too, and areas with
    zero come last. Hidden zeros need no cover: they point to nobody.
    """
    families: dict[str, list[str]] = {}
    for area, parent in parents.items():
        if area in sizes:
            families.setdefault(parent, []).append(area)
    extra: set[str] = set()
    for members in families.values():
        taken = [sizes[area] for area in members if area in hidden]
        rest = sorted(
            (area for area in members if area not in hidden),
            key=lambda area: (not sizes[area], sizes[area], area),
        )
        while any(taken) and rest and not enough(taken):
            taken.append(sizes[rest[0]])
            extra.add(rest.pop(0))
    return extra


def enough_answers(sizes: list[int]) -> bool:
    return len(sizes) >= 2 and sum(sizes) >= MIN_BASE


def enough_cases(sizes: list[int]) -> bool:
    """Hidden cases are safe when their sum fits more than one split.

    Without a zero among them, every hidden area could be read as one case, or
    every one as the most the rule hides.
    """
    if len(sizes) < 2:
        return False
    return 0 in sizes or len(sizes) < sum(sizes) != len(sizes) * (MIN_CASES_SENSITIVE - 1)


def small_populations(totals: Mapping[str, int], parents: Mapping[str, str]) -> set[str]:
    """Areas hidden in every indicator of one unit, whatever share of them answered.

    Without this, one file could show the size of an area another file hides.
    """
    hidden = {area for area, total in totals.items() if 0 < total < MIN_BASE}
    return hidden | cover_hidden(hidden, totals, parents, enough_answers)


def hidden_areas(
    estimates: Mapping[str, Estimate], sensitive: bool, parents: Mapping[str, str],
    always: Collection[str] = (),
) -> dict[str, str]:
    """Areas without a published value, and why: the rule itself, or cover for another area."""
    hidden = {
        area: reason for area, item in estimates.items()
        if (reason := disclosure_reason(item, sensitive))
    }
    bases = {area: item.base for area, item in estimates.items() if item.value is not None}
    hidden |= {area: "cover" for area in always if area in bases and area not in hidden}
    small = {area for area in hidden if bases[area] < MIN_BASE or hidden[area] == "cover"}
    for area in cover_hidden(small, bases, parents, enough_answers):
        hidden.setdefault(area, "cover")
    if sensitive:
        cases = {area: estimates[area].cases for area in bases}
        hidden |= dict.fromkeys(cover_hidden(hidden, cases, parents, enough_cases), "cover")
    return hidden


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


def capitalized(text: str) -> str:
    return text[0].upper() + text[1:]


def unanswered_note(definition: Definition, overall: Estimate, entity: str, exact: bool) -> str:
    """How many cases are left out. With hidden areas the exact number stays out, because
    the total base minus the visible bases would give the hidden ones."""
    share = overall.non_response
    percent = f"{share:.1%}" if share >= 0.001 else f"{max(share, 0.0001):.2%}"
    if share < 0.0001:
        percent = f"under {percent}"
    who = (
        f"{overall.not_reported:,} {entity} ({percent})" if exact
        else f"{capitalized(percent)} of {entity}"
    )
    where = " or did not say where they usually live," if definition.unknown else ""
    return f"{who} did not answer{where} and are left out."


def count_details(
    definition: Definition, estimates: Mapping[str, Estimate], hidden: Collection[str],
    *, answers_missing: bool, show_cases: bool = True,
) -> list[dict[str, Any]]:
    """Counts behind the value. A hidden area has none, or its value could be recomputed."""
    unit = "households" if TABLES_BY_ID[definition.table].entity == "HOGAR" else "people"
    shown = {
        area: None if item.value is None or area in hidden else item
        for area, item in estimates.items()
    }

    def detail(name: str, label: str, value: Callable[[Estimate], float], unit: str = unit,
               decimals: int = 0) -> dict[str, Any]:
        return {
            "id": name, "label": label, "unit": unit, "decimals": decimals,
            "values": {area: None if item is None else value(item) for area, item in shown.items()},
        }

    details = []
    if show_cases and not definition.mean:
        details.append(detail("cases", definition.who, lambda item: item.cases))
    pronoun = "that" if unit == "households" else "who"
    answered = f" {pronoun} answered" if answers_missing else ""
    details.append(
        detail("base", capitalized(definition.whole) + answered, lambda item: item.base)
    )
    if answers_missing:
        # One decimal: an exact share would give the size of the universe back.
        details.append(detail("not-answered", "Did not answer",
                              lambda item: rounded(item.non_response * 100, 1), "percent", 1))
    return details


def build_payload(
    definition: Definition,
    geography: str,
    counts: Mapping[str, Mapping[Key, int]],
    reasons: Mapping[str, str],
    statuses: Mapping[int, str],
    source: Mapping[str, str],
    reference_label: str,
    overall: Estimate,
    retrieved: str,
    parents: Mapping[str, str] | None = None,
    always: Collection[str] = (),
) -> dict[str, Any]:
    """Arguments of ``build_indicator``, with the minimum-count rule applied.

    ``parents`` gives the district of each area when district totals are public.
    """
    table = TABLES_BY_ID[definition.table]
    estimates = {area: estimate(definition, item, statuses) for area, item in counts.items()}
    values: dict[str, float | int | None] = {}
    missing: dict[str, str] = {}
    hidden = hidden_areas(estimates, table.sensitive, parents or {}, always)
    # A district rate next to hidden neighborhoods must not give their exact sum.
    coarse = geography == "paraguay-district" and table.sensitive and definition.id != DEATHS
    high_non_response: dict[str, float] = {}
    for area, item in estimates.items():
        if item.value is None or area in hidden:
            reason = SMALL_COUNT if area in hidden else reasons.get(area, "not_applicable")
            values[area] = None
            missing[area] = FORMAT_REASONS.get(reason, reason)
            continue
        values[area] = rounded(item.value, definition.decimals if coarse else 4)
        # Rounded first, so that the count agrees with the share the popup shows.
        percent = rounded(item.non_response * 100, 1)
        if percent > HIGH_NON_RESPONSE * 100:
            high_non_response[area] = percent

    entity = "households" if table.entity == "HOGAR" else "people"
    nouns = AREA_NOUNS[GEOGRAPHY_LEVELS[geography]]
    shown = len(values) - len(missing)
    answers_missing = overall.not_reported > 0
    limit = f"{HIGH_NON_RESPONSE:.0%}"
    notes = [f"Universe: {definition.whole}."]
    warning = None
    if answers_missing:
        notes.append(unanswered_note(definition, overall, entity, exact=not hidden))
    if overall.non_response > HIGH_NON_RESPONSE:
        warning = (
            f"{overall.non_response:.0%} of {definition.whole} did not answer. Compare with care."
        )
    if high_non_response:
        notes.append(
            f"More than {limit} did not answer in {len(high_non_response):,} of {shown:,} {nouns}. "
            "The popup shows the share."
        )
    if table.id in READER_NOTES:
        notes.append(READER_NOTES[table.id])
    if hidden:
        notes.append(
            f"Hidden where fewer than {MIN_BASE_SENSITIVE if table.sensitive else MIN_BASE} "
            f"{entity} answered"
            + (f" or where there are 1 to {MIN_CASES_SENSITIVE - 1} cases." if table.sensitive
               else ".")
        )
    if "cover" in hidden.values():
        notes.append(
            "A few larger neighborhoods are also hidden where the district total would "
            "give a hidden number away."
        )
    if coarse:
        notes.append("Rates are rounded and the number of cases is not shown.")
    notes.append(query_note(retrieved))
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
            "breaks": quantile_breaks(values.values(), decimals=definition.decimals),
            "notes": notes,
            "reference": {
                "label": reference_label,
                # The exact total and the visible counts would give the sum of the hidden ones.
                "value": rounded(overall.value or 0, definition.decimals if hidden else 4),
                "note": f"The {reference_label} figure is computed from the same table.",
            },
            "details": count_details(
                definition, estimates, hidden, answers_missing=answers_missing,
                show_cases=not coarse,
            ),
            # Shown openly in the legend and in the popup of each area above the limit.
            "reliability": {
                "detail": "not-answered",
                "limit": HIGH_NON_RESPONSE * 100,
                "label": f"More than {limit} did not answer",
            } if high_non_response else None,
            "warning": warning,
        },
        "disclosure": {
            "sensitive": table.sensitive,
            "minimum_base": MIN_BASE_SENSITIVE if table.sensitive else MIN_BASE,
            "minimum_cases": MIN_CASES_SENSITIVE if table.sensitive else None,
            "hidden": hidden,
        },
        "quality": {
            "non_response_percent": rounded(overall.non_response * 100, 1),
            "high_non_response_percent": high_non_response,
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
    source = source_for(path, ", ".join(DEFICIT_FIELDS))
    labels = {
        "DCUANV": (DEFICIT_IDS[0], "Housing deficit: new dwellings needed",
                   "Estimated number of new dwellings needed (quantitative deficit)."),
        "DCUALT": (DEFICIT_IDS[1], "Housing deficit: dwellings to improve or expand",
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
                "notes": [
                    ("Universe: occupied private dwellings, without those that did not report "
                     "their materials."),
                    "Counts, not rates: large districts have more dwellings.",
                    query_note(raw_payload["retrieved_at"][:10]),
                ],
                "reference": None,
            },
            "disclosure": {"sensitive": False, "minimum_base": None, "minimum_cases": None,
                           "hidden": {}},
            "quality": {"non_response_percent": 0, "high_non_response_percent": {}},
        }
    return payloads


def query_note(day: str) -> str:
    return f"Counted with INE's public REDATAM service on {day}."


def source_for(path: Path, variables: str) -> dict[str, str]:
    return {
        "name": "INE, Censo Nacional de Población y Viviendas 2022",
        "table": f"REDATAM database cen22, {variables}",
        "url": QUERY_URL,
        "publication_url": PORTAL_URL,
        # REDATAM gives no publication date. The notes state the day of the query.
        "last_modified": "",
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
    parents = {area["area_code"]: area["district_code"] for area in areas}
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
                "hidden_by_minimum_count": len(payload["disclosure"]["hidden"]),
                "high_non_response": len(payload["quality"]["high_non_response_percent"]),
                "national_value": (arguments["reference"] or {}).get("value", ""),
            }
        )

    small = {
        entity: small_populations(
            {
                area: counts.total()
                for area, counts in read_tidy(tidy / "barrio" / f"{table}.csv.gz").items()
            },
            parents,
        )
        for entity, table in (("PERSONA", "age-sex"), ("HOGAR", "households-by-children"))
    }

    by_table: dict[str, list[Definition]] = {}
    for definition in DEFINITIONS:
        by_table.setdefault(definition.table, []).append(definition)
    for table_id, definitions in by_table.items():
        columns = codebook[table_id]["columns"]
        first = next(iter(columns.values()))["categories"]
        statuses = {int(code): item["status"] for code, item in first.items()}
        raw_path = raw / "national" / f"{table_id}.json.gz"
        retrieved = read_gzip_json(raw_path)["retrieved_at"][:10]
        source = source_for(
            raw_path,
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
                if definition.id in NOT_MAPPED.get(geography, ()):
                    continue
                counts, reasons = levels[level]
                selected = {code: item for code, item in counts.items() if keep[geography](code)}
                is_city = geography == "asuncion-neighborhood"
                save(
                    geography,
                    build_payload(
                        definition, geography, selected, reasons, statuses, source,
                        "Asunción" if is_city else "Paraguay",
                        estimate(definition, city if is_city else country, statuses),
                        retrieved,
                        parents if level == "barrio" else None,
                        small[TABLES_BY_ID[table_id].entity] if level == "barrio" else (),
                    ),
                )
        print(table_id, flush=True)

    for payload in deficit_payloads(raw, sorted({area["district_code"] for area in areas})).values():
        save("paraguay-district", payload)
    write_csv(args.output / "indicators" / "coverage.csv", summary[0], summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
