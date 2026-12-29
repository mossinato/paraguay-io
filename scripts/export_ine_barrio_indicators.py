#!/usr/bin/env python3
"""Export household, housing, and service indicators from INE's barrio layer.

INE's geoportal offers a layer with 2022 census counts for every barrio and
localidad of the country: ``barloc_absoluto_16_12_25``. This script turns those
counts into rates and publishes them in the shared indicator format
(``docs/INDICATOR_FORMAT.md``), for Asunción or, with ``--region paraguay``, for
every neighborhood and locality of the country. The national run also publishes
district rates, but only where ``export_district_indicators.py`` has none.

The layer prints codes, so the join uses codes only. Its code has no area digit:
``CLAVE_BAR`` 00001064 (department, district, area, barrio) is 0000064 there.
Some rows lost the leading zeros of their district and barrio codes; the export
pads them.

Rates over fewer than 50 people, households, or dwellings are hidden with the
reason ``small_count``, together with the counts that would reveal them. Where a
district total would give a hidden area away, larger areas are hidden too.

Three INE sources check the figures:

- the sibling district layer, which must equal the sum of the barrios
- the published dwelling and household tables, Cuadros 2.2 to 2.5
- the published age groups, Cuadro A3

The national run replaces the last two with the district tables that
``export_district_indicators.py`` published, so run that script first.

Files come from the Download links of the public portal and are cached under
``data/interim/ine-barrio-layer/`` (gitignored). Writes under
``public/data/<region>/indicators/``:

- ``values/neighborhood/<id>.json`` and, for the country, ``values/district/<id>.json``
- ``index.json``
- ``reports/ine-barrio-layer.json`` (license, join, and every check)

Dependencies (install once)::

    uv pip install openpyxl requests

Reproduce::

    python scripts/export_ine_barrio_indicators.py
    python scripts/export_ine_barrio_indicators.py --region paraguay
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import struct
import sys
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from indicator_format import (  # noqa: E402
    MIN_RATE_BASE,
    area_codes,
    build_indicator,
    indicators_dir,
    publish_indicators,
    quantile_breaks,
    rounded,
    small_count_areas,
    write_json,
)

DEFAULT_DOWNLOAD_DIR = ROOT / "data" / "interim" / "ine-barrio-layer"
CENSUS_YEAR = 2022
CENSUS_NAME = "INE, Censo Nacional de Población y Viviendas 2022"
GEONODE = "https://geonode.ine.gov.py"
CENSUS_DOCUMENTS = "https://www.ine.gov.py/censo2022/documentos"


class SourceLayerError(ValueError):
    """Raised when an INE file does not have the reviewed layout or totals."""


@dataclass(frozen=True)
class Layer:
    """A dataset of the INE geoportal, downloaded with its public link."""

    dataset_id: int
    name: str
    title: str

    @property
    def url(self) -> str:
        return f"{GEONODE}/datasets/geonode:{self.name}/dataset_download"

    @property
    def page_url(self) -> str:
        return f"{GEONODE}/catalogue/#/dataset/{self.dataset_id}"

    @property
    def metadata_url(self) -> str:
        return f"{GEONODE}/api/v2/datasets/{self.dataset_id}"


BARRIOS = Layer(
    825, "barloc_absoluto_16_12_25", "Barrios/Localidades con indicadores Censo 2022"
)
DISTRICTS = Layer(
    878, "distritos_con_indicadores_censo_2022_2", "Distritos con indicadores Censo 2022"
)
FILES: dict[str, str] = {
    "barrios.zip": BARRIOS.url,
    "barrios.json": BARRIOS.metadata_url,
    "districts.zip": DISTRICTS.url,
    "districts.json": DISTRICTS.metadata_url,
    "dictionary.xlsx": (
        "https://portalgeoestad.ine.gov.py/geoportal/Diccionario_de_Variables.xlsx"
    ),
    "dwellings.xlsx": (
        f"{CENSUS_DOCUMENTS}/Resultados%20finales_Caracterizacion%20de%20viviendas"
        "%20y%20hogar_2022.xlsx"
    ),
    "population.xlsx": (
        f"{CENSUS_DOCUMENTS}/Resultados%20finales_Estructura%20de%20la%20poblacion"
        "%20por%20edad%20y%20sexo_2022.xlsx"
    ),
}

# The catalog marks both layers public domain and leaves "other constraints"
# empty. The export stops if INE changes either.
LICENSE_ID = "public_domain"
LICENSE = {"name": "Public domain, as marked in the INE geoportal", "url": BARRIOS.page_url}
USE_NOTE = (
    "INE's catalog marks this layer as public domain, credited to Instituto Nacional de "
    "Estadística, and lists no other constraint. The note 'exclusively for statistical "
    "purposes' is on INE's dwelling and economic-unit point layers, not on this one."
)

PERSONS = ("pob1",)
HOUSEHOLDS = ("hog11", "hog12")
DWELLINGS = ("viv2",)
# How the popup names each denominator.
BASES: dict[tuple[str, ...], tuple[str, str, str]] = {
    PERSONS: ("residents", "Residents", "people"),
    HOUSEHOLDS: ("households", "Private households", "households"),
    DWELLINGS: ("dwellings", "Occupied private dwellings", "dwellings"),
}

AGES = ("pob4", "pob5", "pob6")
HOUSEHOLD_TYPES = ("hog6", "hog7", "hog8", "hog9", "hog10")


def columns(prefix: str, first: int, last: int) -> tuple[str, ...]:
    return tuple(f"{prefix}{number}" for number in range(first, last + 1))


WALLS = columns("viv", 15, 24)
FLOORS = columns("viv", 25, 33)
ROOFS = columns("viv", 34, 43)
FUELS = columns("viv", 61, 65)
TENURE = columns("viv", 66, 73)
# One answer per dwelling. What is missing up to the total was not reported.
SINGLE_ANSWERS: dict[str, tuple[str, ...]] = {
    "walls": WALLS,
    "floors": FLOORS,
    "roofs": ROOFS,
    "cooking fuel": FUELS,
    "lot tenure": TENURE,
}


@dataclass(frozen=True)
class Share:
    """One published rate: ``column`` over ``base``."""

    id: str
    label: str
    description: str
    theme: str
    group: str
    column: str
    base: tuple[str, ...]
    # Label of the count shown in the popup.
    count_label: str
    notes: tuple[str, ...] = ()
    # (detail id, label, columns to add up)
    companions: tuple[tuple[str, str, tuple[str, ...]], ...] = ()
    # Categories of the same question, to show how many dwellings gave no answer.
    answers: tuple[str, ...] = ()
    unreported_label: str = "Not reported"
    # Divide by the dwellings that answered. Only for questions where the
    # dwellings outside ``answers`` are known to be non-answers.
    answered_only: bool = False
    # Row of a published Asunción table, as (sheet, label).
    published: tuple[str, str] | None = None
    # Notes that hold only for Asunción or only for the country, by region id.
    region_notes: tuple[tuple[str, str], ...] = ()

    @property
    def denominator(self) -> tuple[str, ...]:
        return self.answers if self.answered_only else self.base


def age_share(
    suffix: str, label: str, column: str, row: str, notes: tuple[str, ...] = ()
) -> Share:
    return Share(
        f"population-aged-{suffix}",
        f"Residents aged {label}",
        f"Residents aged {label}, as a share of all residents.",
        "population",
        "Age groups",
        column,
        PERSONS,
        f"Residents aged {label}",
        notes=notes,
        published=("CA3", row),
    )


def household_share(
    id_: str, label: str, meaning: str, column: str, group: str = "Household type"
) -> Share:
    return Share(
        id_,
        label,
        f"{meaning}, as a share of private households.",
        "households",
        group,
        column,
        HOUSEHOLDS,
        "Count",
    )


NO_ANSWER_NOTE = (
    "Homes that did not answer are left out of the rate. The popup shows their share of all "
    "occupied private dwellings."
)
YES_NO_NOTE = (
    "The layer counts only homes that have it. Homes that did not answer cannot be told "
    "apart from homes without it."
)


def material_share(id_: str, label: str, what: str, column: str) -> Share:
    group, answers = {
        "walls": ("Wall material", WALLS),
        "floors": ("Floor material", FLOORS),
        "roof": ("Roof material", ROOFS),
    }[id_.rsplit("-", 1)[-1]]
    return Share(
        f"dwellings-with-{id_}",
        label,
        f"Occupied private dwellings {what}, as a share of those that reported the material.",
        "housing",
        group,
        column,
        DWELLINGS,
        "Count",
        notes=(NO_ANSWER_NOTE,),
        answers=answers,
        answered_only=True,
    )


def fuel_share(fuel: str, column: str) -> Share:
    return Share(
        f"dwellings-cooking-with-{fuel}",
        f"Homes that cook mainly with {fuel}",
        f"Occupied private dwellings whose main cooking fuel is {fuel}, as a share of all "
        "occupied private dwellings.",
        "housing",
        "Cooking fuel",
        column,
        DWELLINGS,
        "Count",
        notes=(
            "Homes that do not cook or did not answer stay in the denominator.",
        ),
        region_notes=(
            ("asuncion", "Charcoal and firewood are mapped under Income and poverty."),
            ("paraguay", "The popup also shows charcoal and firewood."),
        ),
        companions=(("solid-fuel", "Charcoal or firewood", ("viv61", "viv63")),),
        answers=FUELS,
        unreported_label="Does not cook or not reported",
    )


def tenure_share(suffix: str, label: str, what: str, column: str) -> Share:
    return Share(
        f"dwellings-on-{suffix}",
        label,
        f"Occupied private dwellings on a lot that is {what}, as a share of those that "
        "reported the lot's tenure.",
        "housing",
        "Lot tenure",
        column,
        DWELLINGS,
        "Count",
        notes=("The census asks about the lot, not the building.", NO_ANSWER_NOTE),
        answers=TENURE,
        answered_only=True,
    )


def dwelling_share(
    suffix: str,
    label: str,
    what: str,
    group: str,
    column: str,
    *,
    published: tuple[str, str] | None = None,
    notes: tuple[str, ...] = (),
    companions: tuple[tuple[str, str, tuple[str, ...]], ...] = (),
) -> Share:
    return Share(
        f"dwellings-with-{suffix}",
        label,
        f"Occupied private dwellings with {what}, as a share of all occupied private "
        "dwellings.",
        "housing",
        group,
        column,
        DWELLINGS,
        "Count",
        notes=(*notes, YES_NO_NOTE),
        companions=companions,
        published=published,
    )


# Each category of materials, fuel, and tenure is published when at least 3% of
# Asunción's dwellings are in it.
SHARES: tuple[Share, ...] = (
    age_share("0-14", "0 to 14", "pob4", "0 - 14 años"),
    age_share("15-64", "15 to 64", "pob5", "15 - 64 años"),
    age_share("65-plus", "65 and over", "pob6", "65 años y más"),
    household_share(
        "one-person-households",
        "One-person households",
        "Households of one person living alone",
        "hog6",
    ),
    household_share(
        "nuclear-complete-households",
        "Couples, with or without children",
        "Households of a couple, with or without their children, and nobody else (nuclear "
        "complete)",
        "hog7",
    ),
    household_share(
        "nuclear-incomplete-households",
        "Single-parent households",
        "Households of one parent and unmarried children, and nobody else (nuclear "
        "incomplete)",
        "hog8",
    ),
    household_share(
        "extended-households",
        "Extended-family households",
        "Households with a family and other relatives, such as grandparents or nephews",
        "hog9",
    ),
    household_share(
        "composite-households",
        "Households with non-relatives",
        "Households with a family and people not related to the head (composite)",
        "hog10",
    ),
    Share(
        "households-headed-by-women",
        "Households headed by women",
        "Households whose head is a woman, as a share of private households. The head is "
        "the person aged 14 or over whom the household names.",
        "households",
        "Household head",
        "hog12",
        HOUSEHOLDS,
        "Headed by women",
        companions=(("men", "Headed by men", ("hog11",)),),
        published=("Asunción 2.3", "Mujeres"),
    ),
    material_share("brick-walls", "Homes with brick walls", "with brick outer walls", "viv15"),
    material_share("wood-walls", "Homes with wood walls", "with wood outer walls", "viv16"),
    material_share(
        "cement-block-walls",
        "Homes with cement block walls",
        "with cement block outer walls",
        "viv19",
    ),
    material_share("dirt-floors", "Homes with dirt floors", "with a dirt floor", "viv25"),
    material_share("brick-floors", "Homes with brick floors", "with a brick floor", "viv26"),
    material_share(
        "tile-floors",
        "Homes with tile floors",
        "with a floor of common, mosaic, or ceramic tile",
        "viv27",
    ),
    material_share("cement-floors", "Homes with cement floors", "with a cement floor", "viv28"),
    material_share(
        "porcelain-stone-floors",
        "Homes with porcelain, marble, or granite floors",
        "with a porcelain tile, marble, or granite floor",
        "viv29",
    ),
    material_share(
        "clay-tile-roof", "Homes with clay tile roofs", "with a clay tile roof", "viv34"
    ),
    material_share(
        "fiber-cement-roof",
        "Homes with fiber cement roofs",
        "with a roof of fiber cement or similar sheets (eternit)",
        "viv36",
    ),
    material_share(
        "zinc-roof", "Homes with zinc sheet roofs", "with a zinc sheet roof", "viv37"
    ),
    material_share(
        "concrete-roof",
        "Homes with concrete slab roofs",
        "with a roof of reinforced concrete, slab, or vault",
        "viv39",
    ),
    fuel_share("gas", "viv62"),
    fuel_share("electricity", "viv64"),
    tenure_share("owned-lot", "Homes on an owned lot", "owned outright", "viv66"),
    tenure_share("rented-lot", "Homes on a rented lot", "rented", "viv70"),
    tenure_share(
        "public-land",
        "Homes on state or municipal land",
        "state or municipal land",
        "viv69",
    ),
    dwelling_share(
        "piped-water",
        "Homes with piped water",
        "piped water from a public, community, or private network",
        "Services",
        "viv5",
        published=("Asunción 2.2", "Agua corriente (a)"),
    ),
    dwelling_share(
        "sewer",
        "Homes connected to a sewer",
        "a bathroom that drains to the public sewer",
        "Services",
        "viv6",
        companions=(("sewer-or-cesspit", "Sewer or cesspit", ("viv8",)),),
    ),
    dwelling_share(
        "garbage-collection",
        "Homes with garbage collection",
        "public or private garbage (trash) collection",
        "Services",
        "viv7",
        published=("Asunción 2.2", "Recolección de basuras (c)"),
    ),
    dwelling_share(
        "electricity",
        "Homes with electricity",
        "electric power",
        "Services",
        "viv4",
        published=("Asunción 2.2", "Energía eléctrica"),
    ),
    dwelling_share(
        "internet",
        "Homes with internet",
        "an internet connection",
        "Technology",
        "viv48",
        published=("Asunción 2.4", "Conexión a Internet"),
    ),
    dwelling_share(
        "computer",
        "Homes with a computer",
        "a desktop or laptop computer",
        "Technology",
        "viv46",
        published=("Asunción 2.4", "Computadora o notebook"),
    ),
    dwelling_share(
        "tablet",
        "Homes with a tablet",
        "a tablet or similar device",
        "Technology",
        "viv47",
        published=("Asunción 2.4", "Tablet o similares"),
    ),
    dwelling_share(
        "smartphone",
        "Homes with a smartphone",
        "a touchscreen mobile phone",
        "Technology",
        "viv44",
        published=("Asunción 2.4", "Teléfono celular con pantalla táctil"),
    ),
    dwelling_share(
        "flat-screen-tv",
        "Homes with a flat-screen TV",
        "a flat-screen television",
        "Technology",
        "viv45",
        published=("Asunción 2.4", "Televisor con pantalla plana"),
    ),
    dwelling_share(
        "washing-machine",
        "Homes with a washing machine",
        "an automatic washing machine",
        "Appliances",
        "viv49",
        published=("Asunción 2.5", "Lavarropa automática"),
    ),
    dwelling_share(
        "clothes-dryer",
        "Homes with a clothes dryer",
        "a clothes dryer",
        "Appliances",
        "viv50",
        published=("Asunción 2.5", "Secarropa"),
    ),
    dwelling_share(
        "electric-shower",
        "Homes with an electric shower",
        "an electric shower",
        "Appliances",
        "viv51",
        published=("Asunción 2.5", "Ducha eléctrica"),
    ),
    dwelling_share(
        "water-heater",
        "Homes with a water heater",
        "a tank water heater (termocalefón)",
        "Appliances",
        "viv52",
        published=("Asunción 2.5", "Termocalefón"),
    ),
    dwelling_share(
        "microwave",
        "Homes with a microwave",
        "a microwave oven",
        "Appliances",
        "viv58",
        published=("Asunción 2.5", "Microondas"),
    ),
    dwelling_share(
        "air-conditioner",
        "Homes with an air conditioner",
        "an air conditioner",
        "Appliances",
        "viv59",
        published=("Asunción 2.5", "Acondicionador de aire"),
    ),
    dwelling_share(
        "any-car-or-truck",
        "Homes with a car, pickup, or truck",
        "at least one car, pickup, or truck",
        "Vehicles",
        "viv57",
        published=("Asunción 2.5", "Automóvil, camión o camioneta"),
        companions=(("truck", "With a truck", ("viv55",)),),
    ),
    dwelling_share(
        "car",
        "Homes with a car",
        "a car (automóvil)",
        "Vehicles",
        "viv54",
        notes=("Pickups and trucks are counted separately.",),
    ),
    dwelling_share(
        "pickup",
        "Homes with a pickup",
        "a pickup (camioneta)",
        "Vehicles",
        "viv56",
        notes=("Cars and trucks are counted separately.",),
    ),
    dwelling_share(
        "motorcycle",
        "Homes with a motorcycle",
        "a motorcycle",
        "Vehicles",
        "viv53",
        published=("Asunción 2.5", "Motocicleta"),
    ),
)

# District indicators that ``export_district_indicators.py`` publishes from INE's
# printed tables, with the detail that holds the same count. They check the national
# run. INE prints no district table for the other shares, so those get district values.
DISTRICT_TABLES: dict[str, tuple[str, str]] = {
    "population-aged-0-14": ("age-0-14-share", "people"),
    "population-aged-15-64": ("age-15-64-share", "people"),
    "population-aged-65-plus": ("age-65-plus-share", "people"),
    "households-headed-by-women": ("female-headed-households", "women"),
    **{
        f"dwellings-with-{suffix}": (f"dwellings-{table}", "count")
        for suffix, table in (
            ("piped-water", "piped-water"),
            ("garbage-collection", "waste-collection"),
            ("electricity", "electricity"),
            ("internet", "internet"),
            ("computer", "computer"),
            ("tablet", "tablet"),
            ("smartphone", "smartphone"),
            ("flat-screen-tv", "flat-screen-tv"),
            ("washing-machine", "washing-machine"),
            ("clothes-dryer", "dryer"),
            ("electric-shower", "electric-shower"),
            ("water-heater", "water-heater"),
            ("microwave", "microwave"),
            ("air-conditioner", "air-conditioner"),
            ("any-car-or-truck", "car"),
            ("motorcycle", "motorcycle"),
        )
    },
}
# The district picker already has these groups.
DISTRICT_GROUPS = {"Services": "Basic services", "Vehicles": "Vehicles and appliances"}

# Published totals of the denominators, checked like the rates.
PUBLISHED_TOTALS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (PERSONS, "CA3", "Asunción"),
    (HOUSEHOLDS, "Asunción 2.3", "Total"),
    (("hog11",), "Asunción 2.3", "Hombres"),
    (DWELLINGS, "Asunción 2.2", "Total de viviendas"),
    (("viv8",), "Asunción 2.2", "Desagüe sanitario (b)"),
)
TABLE_TITLES: dict[str, str] = {
    "CA3": "Asunción. Población total por área urbana-rural, según grupos de edad",
    "Asunción 2.2": "Asunción. Viviendas particulares ocupadas, según servicios básicos",
    "Asunción 2.3": "Asunción. Jefatura de hogar según sexo",
    "Asunción 2.4": "Asunción. Viviendas particulares ocupadas según acceso a TIC",
    "Asunción 2.5": (
        "Asunción. Viviendas particulares ocupadas según tenencia de bienes de confort"
    ),
}
TABLE_NAMES = {"CA3": "Cuadro A3"}

LEFT_OUT: tuple[tuple[str, str], ...] = (
    ("VIV1, VIV3", "Counts of all and collective dwellings. Not a rate."),
    ("VIV8", "Shown as a detail. Close to the published 'No improved sanitation' rate."),
    ("VIV9 to VIV14", "Dwelling type. Not requested."),
    (
        "VIV17, VIV18, VIV20 to VIV24, VIV30 to VIV33, VIV35, VIV38, VIV40 to VIV43, "
        "VIV65, VIV67, VIV68, VIV71 to VIV73",
        "Fewer than 3% of Asunción's dwellings. The national map uses the same list.",
    ),
    ("VIV55", "Shown as a detail."),
    ("VIV60", "Dwellings with none of 'these goods'. INE does not list which goods."),
    ("VIV61, VIV63", "Shown as a detail. Already published as charcoal or firewood."),
    (
        "HOG1 to HOG5",
        "Bedrooms. Not requested; HOG1 also leaves out households without a dwelling.",
    ),
    ("POB2, POB3, POB7, POB10", "Sex and median age are already published."),
    ("POB8, POB9", "Ratios of the three published age groups."),
)

# INE's dictionary text for every column in use, to catch a renumbered layer.
DICTIONARY: dict[str, str] = {
    "viv2": "Viviendas particulares ocupadas",
    "viv4": "Viviendas particulares con energía eléctrica",
    "viv5": "Viviendas particulares con agua corriente (a)",
    "viv6": "Viviendas particulares con desagüe cloacal",
    "viv7": "Viviendas particulares con recolección de basura",
    "viv8": "Viviendas particulares con desagüe sanitario (b)",
    "viv15": "Viviendas particulares con paredes de ladrillo",
    "viv16": "Viviendas particulares con paredes de madera",
    "viv19": "Viviendas particulares con paredes de bloque de cemento",
    "viv24": "Viviendas particulares con otro tipo de pared",
    "viv25": "Viviendas particulares con piso de tierra",
    "viv26": "Viviendas particulares con piso de ladrillo",
    "viv27": "Viviendas particulares con piso de baldosa común, mosaico, cerámica",
    "viv28": "Viviendas particulares con piso de cemento (lecherada)",
    "viv29": "Viviendas particulares con piso de porcelanato, mármol, granito",
    "viv33": "Viviendas particulares con otro tipo de piso",
    "viv34": "Viviendas particulares con techo de teja",
    "viv36": "Viviendas particulares con techo de fibrocemento o similar (eternit)",
    "viv37": "Viviendas particulares con techo de chapa de zinc",
    "viv39": "Viviendas particulares con techo de hormigón armado, loza o bovedilla",
    "viv43": "Viviendas particulares con otro tipo de techo",
    "viv44": "Viviendas particulares con teléfono celular con pantalla táctil",
    "viv45": "Viviendas particulares con televisor con pantalla plana",
    "viv46": "Viviendas particulares con computadora, notebook",
    "viv47": "Viviendas particulares con tablet o similares",
    "viv48": "Viviendas particulares con conexión a Internet",
    "viv49": "Viviendas particulares con lavarropa automática",
    "viv50": "Viviendas particulares con secarropa",
    "viv51": "Viviendas particulares con ducha eléctrica",
    "viv52": "Viviendas particulares con termocalefón",
    "viv53": "Viviendas particulares con motocicleta",
    "viv54": "Viviendas particulares con automóvil",
    "viv55": "Viviendas particulares con camión",
    "viv56": "Viviendas particulares con camioneta",
    "viv57": "Viviendas particulares con auto/camión o camioneta en el hogar",
    "viv58": "Viviendas particulares con microondas",
    "viv59": "Viviendas particulares con acondicionador de aire",
    "viv61": "Viviendas particulares que usan leña para cocinar",
    "viv62": "Viviendas particulares que usan gas para cocinar",
    "viv63": "Viviendas particulares que usan carbón para cocinar",
    "viv64": "Viviendas particulares que usan electricidad para cocinar",
    "viv65": "Viviendas particulares que usan otro combustible para cocinar",
    "viv66": "Viviendas particulares con lote o terreno propio",
    "viv69": "Viviendas particulares con lote o terreno fiscal o municipal",
    "viv70": "Viviendas particulares con lote o terreno alquilado",
    "viv73": "Viviendas particulares con lote o terreno Otro (*)",
    "hog6": "Tipo de hogar Unipersonal",
    "hog7": "Tipo de hogar Nuclear completo",
    "hog8": "Tipo de hogar Nuclear incompleto",
    "hog9": "Tipo de hogar Extendido",
    "hog10": "Tipo de hogar Compuesto",
    "hog11": "Hogares encabezados por hombres",
    "hog12": "Hogares encabezados por mujeres",
    "pob1": "Población total",
    "pob4": "Población de 0 a 14 años de edad",
    "pob5": "Población de 15 a 64 años de edad",
    "pob6": "Población de 65 años y más de edad",
}

COUNT_COLUMNS: tuple[str, ...] = tuple(
    dict.fromkeys(
        [
            *PERSONS,
            *HOUSEHOLDS,
            *DWELLINGS,
            *AGES,
            *HOUSEHOLD_TYPES,
            *(column for answers in SINGLE_ANSWERS.values() for column in answers),
            *(share.column for share in SHARES),
            *(
                column
                for share in SHARES
                for _, _, extra in share.companions
                for column in extra
            ),
        ]
    )
)


@dataclass(frozen=True)
class Region:
    """What one published region takes from the national layer.

    The last three fields record known differences between INE's own files, so a
    national run can accept the reviewed ones and still stop on a new one.
    """

    region_id: str
    geography: str
    label: str
    # Department codes to keep, or None for the whole country.
    departments: frozenset[str] | None
    # Compare with the printed Asunción tables.
    check_asuncion_tables: bool = False
    # Publish the shares that have no printed district table for these areas too.
    district_geography: str | None = None
    # Flag areas where more than this percentage of homes did not answer.
    unreported_limit: int | None = None
    layer_codes_without_boundary: frozenset[str] = frozenset()
    districts_with_other_totals: frozenset[str] = frozenset()
    # Single empty cells, as (seven-digit code, column).
    empty_cells: frozenset[tuple[str, str]] = frozenset()

    def includes(self, department: str) -> bool:
        return self.departments is None or department in self.departments


# Reviewed differences between INE's files of December 2026. Eight
# districts differ because REDATAM code DDSS000 has residents but no barrio, or
# because of the empty cell. The 23 rows with no value at all need no entry.
NATIONAL_DIFFERENCES: dict[str, Any] = {
    "layer_codes_without_boundary": frozenset({"0701350"}),
    "districts_with_other_totals": frozenset(
        {"0112", "0407", "0506", "0511", "0701", "0717", "1109", "1602"}
    ),
    "empty_cells": frozenset({("0701009", "viv64")}),
}

REGIONS: dict[str, Region] = {
    "asuncion": Region(
        region_id="asuncion",
        geography="asuncion-neighborhood",
        label="Asunción",
        departments=frozenset({"00"}),
        check_asuncion_tables=True,
    ),
    "paraguay": Region(
        region_id="paraguay",
        geography="paraguay-neighborhood",
        label="Paraguay",
        departments=None,
        district_geography="paraguay-district",
        # Same limit as the REDATAM indicators of these areas.
        unreported_limit=20,
        **NATIONAL_DIFFERENCES,
    ),
}

Counts = dict[str, int]


@dataclass
class Report:
    """Checks collected while the layer is read."""

    checks: list[dict[str, Any]] = field(default_factory=list)

    def equal(self, name: str, computed: Any, published: Any) -> None:
        ok = computed == published
        self.checks.append(
            {"check": name, "computed": computed, "published": published, "ok": ok}
        )
        if not ok:
            raise SourceLayerError(f"{name}: computed {computed}, published {published}.")


def clean(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


# Layer files


def dbf_bytes(archive: bytes) -> bytes:
    """The attribute table of a zipped shapefile. The portal nests the zip."""
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        names = bundle.namelist()
        tables = [name for name in names if name.lower().endswith(".dbf")]
        inner = [name for name in names if name.lower().endswith(".zip")]
        if len(tables) == 1:
            return bundle.read(tables[0])
        if not tables and len(inner) == 1:
            return dbf_bytes(bundle.read(inner[0]))
    raise SourceLayerError(f"Expected one attribute table in the download, found {names}.")


def read_dbf(data: bytes, encoding: str = "utf-8") -> list[dict[str, str]]:
    """Rows of a dBASE table as text, keyed by field name."""
    count, header_size, row_size = struct.unpack("<IHH", data[4:12])
    if len(data) < header_size + count * row_size:
        raise SourceLayerError("The attribute table is truncated.")
    fields: list[tuple[str, int]] = []
    position = 32
    while data[position] != 0x0D:
        name = data[position : position + 11].split(b"\0")[0].decode(encoding)
        fields.append((name, data[position + 16]))
        position += 32
    rows: list[dict[str, str]] = []
    for index in range(count):
        offset = header_size + index * row_size
        if data[offset : offset + 1] == b"*":
            continue
        offset += 1
        row: dict[str, str] = {}
        for name, width in fields:
            text = data[offset : offset + width].decode(encoding, errors="replace")
            row[name] = text.replace("\0", " ").strip()
            offset += width
        rows.append(row)
    return rows


def records_sha256(data: bytes) -> str:
    """Hash of the rows alone. The header holds the date of each download."""
    header_size = struct.unpack("<H", data[8:10])[0]
    return hashlib.sha256(data[header_size:]).hexdigest()


def count_of(text: str) -> int | None:
    """A whole count, or None where the layer has no value.

    The layer writes a missing number as asterisks, a blank, or a lone comma.
    """
    if not text.strip("*, "):
        return None
    try:
        value = float(text)
    except ValueError as error:
        raise SourceLayerError(f"Expected a count, found {text!r}.") from error
    if value < 0 or not value.is_integer():
        raise SourceLayerError(f"Expected a whole count, found {text!r}.")
    return int(value)


def layer_code(clave_bar: str) -> str:
    """``CLAVE_BAR`` without its fifth digit, the urban or rural area."""
    return clave_bar[:4] + clave_bar[5:]


def district_code(row: Mapping[str, str]) -> str:
    return row["cod_dep"].zfill(2) + row["cod_dis"].zfill(2)


def barrio_code(row: Mapping[str, str]) -> str:
    """Seven digits from the padded parts, confirmed by the layer's own code."""
    code = district_code(row) + row["cod_bar_lo"].zfill(3)
    # The column name has an accent: cÓdigo.
    printed = [text for name, text in row.items() if name.lower().endswith("digo")]
    if len(code) != 7 or not code.isdigit() or [text.zfill(7) for text in printed] != [code]:
        raise SourceLayerError(f"Unexpected barrio code {code!r}, printed as {printed}.")
    return code


def read_barrios(rows: Iterable[Mapping[str, str]], region: Region) -> dict[str, Counts | None]:
    """Counts by seven-digit layer code. None marks a row that INE left empty.

    A single empty cell must be reviewed first. Its column is then left out.
    """
    result: dict[str, Counts | None] = {}
    for row in rows:
        if not region.includes(row["cod_dep"].zfill(2)):
            continue
        code = barrio_code(row)
        if code in result:
            raise SourceLayerError(f"Barrio code {code} is repeated.")
        values = {column: count_of(row[column]) for column in COUNT_COLUMNS}
        if values["pob1"] is None:
            result[code] = None
            continue
        empty = {(code, column) for column, value in values.items() if value is None}
        if not empty <= region.empty_cells:
            raise SourceLayerError(f"No value in {sorted(empty - region.empty_cells)}.")
        result[code] = {
            column: value for column, value in values.items() if value is not None
        }
    return result


def district_column(column: str) -> str:
    """The district layer starts its household columns with one extra total."""
    return f"hog{int(column[3:]) + 1}" if column.startswith("hog") else column


def read_districts(rows: Iterable[Mapping[str, str]], region: Region) -> dict[str, Counts]:
    """The same counts by district code, under the barrio layer's column names."""
    result: dict[str, Counts] = {}
    for row in rows:
        if not region.includes(row["cod_dep"].zfill(2)):
            continue
        code = district_code(row)
        values = {column: count_of(row[district_column(column)]) for column in COUNT_COLUMNS}
        if code in result or None in values.values():
            raise SourceLayerError(f"District {code} is repeated or has an empty count.")
        result[code] = {column: value or 0 for column, value in values.items()}
    return result


# Join and checks


def add_up(counts: Mapping[str, int], names: Iterable[str]) -> int:
    return sum(counts[name] for name in names)


def has_counts(counts: Mapping[str, int], names: Iterable[str]) -> bool:
    return all(name in counts for name in names)


def join_barrios(
    barrios: Mapping[str, Counts | None], codes: Sequence[str], region: Region
) -> tuple[dict[str, Counts | None], dict[str, Any]]:
    """Key the counts by the official boundary code and report what did not match."""
    by_layer_code = {layer_code(code): code for code in codes}
    if len(by_layer_code) != len(codes):
        raise SourceLayerError("Two boundaries share a code once the area digit is dropped.")
    without_row = sorted(set(by_layer_code) - set(barrios))
    if without_row:
        raise SourceLayerError(f"Boundaries without a row in the layer: {without_row}.")
    without_boundary = sorted(set(barrios) - set(by_layer_code))
    if set(without_boundary) != region.layer_codes_without_boundary:
        raise SourceLayerError(f"Layer rows without a boundary: {without_boundary}.")
    joined = {code: barrios[key] for key, code in by_layer_code.items()}
    return joined, {
        "rows": len(barrios),
        "matched": len(joined),
        "layer_codes_without_boundary": without_boundary,
        "boundaries_without_row": without_row,
        "rows_without_values": sorted(code for code, row in joined.items() if row is None),
    }


def check_parts(barrios: Mapping[str, Counts | None], report: Report) -> None:
    """Confirm each denominator inside every barrio, not only in the total."""
    filled = {code: counts for code, counts in barrios.items() if counts is not None}
    for name, parts, base in (
        ("age groups add up to residents", AGES, PERSONS),
        ("household types add up to households by head", HOUSEHOLD_TYPES, HOUSEHOLDS),
    ):
        exact = sum(add_up(row, parts) == add_up(row, base) for row in filled.values())
        report.equal(f"Barrios where {name}", exact, len(filled))
    for name, parts in SINGLE_ANSWERS.items():
        complete = [row for row in filled.values() if has_counts(row, parts)]
        within = sum(add_up(row, parts) <= add_up(row, DWELLINGS) for row in complete)
        report.equal(f"Barrios where the {name} answers fit in dwellings", within, len(complete))
    for share in SHARES:
        if any(row.get(share.column, 0) > add_up(row, share.base) for row in filled.values()):
            raise SourceLayerError(f"{share.id}: a count exceeds its denominator.")


def check_districts(
    barrios: Mapping[str, Counts | None],
    districts: Mapping[str, Counts],
    region: Region,
    report: Report,
) -> dict[str, list[str]]:
    """Compare the sum of the barrios with INE's own district figures."""
    totals: dict[str, Counts] = defaultdict(lambda: dict.fromkeys(COUNT_COLUMNS, 0))
    for code, counts in barrios.items():
        total = totals[code[:4]]
        for column, value in (counts or {}).items():
            total[column] += value
    report.equal("Districts with barrios in the layer", sorted(totals), sorted(districts))
    differences = {
        code: [column for column in COUNT_COLUMNS if totals[code][column] != counts[column]]
        for code, counts in sorted(districts.items())
    }
    differences = {code: names for code, names in differences.items() if names}
    report.equal(
        f"Districts where a sum of barrios differs from INE's district layer "
        f"({len(COUNT_COLUMNS)} counts each)",
        sorted(differences),
        sorted(region.districts_with_other_totals),
    )
    return differences


def check_dictionary(rows: Iterable[Sequence[Any]]) -> None:
    found = {clean(row[0]).lower(): clean(row[1]) for row in rows if row and row[0]}
    changed = {
        column: found.get(column)
        for column, text in DICTIONARY.items()
        if found.get(column) != text
    }
    if changed:
        raise SourceLayerError(f"INE's data dictionary changed for {changed}.")


def table_value(rows: Sequence[Sequence[Any]], sheet: str, label: str) -> int:
    """First number in the row whose second column is ``label``."""
    if not any(clean(row[1]).startswith(TABLE_TITLES[sheet]) for row in rows[:5]):
        raise SourceLayerError(f"{sheet}: title {TABLE_TITLES[sheet]!r} not found.")
    matches = [row[2] for row in rows if clean(row[1]) == label]
    if len(matches) != 1 or not isinstance(matches[0], (int, float)):
        raise SourceLayerError(f"{sheet}: expected one count for {label!r}, found {matches}.")
    return int(matches[0])


def check_tables(
    barrios: Mapping[str, Counts | None],
    tables: Mapping[str, Sequence[Sequence[Any]]],
    report: Report,
) -> None:
    published = [
        *PUBLISHED_TOTALS,
        *(((share.column,), *share.published) for share in SHARES if share.published),
    ]
    for names, sheet, label in published:
        computed = sum(add_up(row, names) for row in barrios.values() if row is not None)
        table = TABLE_NAMES.get(sheet) or sheet.replace("Asunción", "Cuadro")
        report.equal(
            f"{table}, {label}: sum of barrios and city",
            computed,
            table_value(tables[sheet], sheet, label),
        )


def check_district_tables(
    districts: Mapping[str, Counts], folder: Path, report: Report
) -> dict[str, dict[str, list[int]]]:
    """Compare the layer with the district tables INE printed.

    The country must match. INE places some localities in another district in each
    source, so single districts may differ. Returns those, as [layer, printed].
    """
    columns_by_id = {share.id: share.column for share in SHARES}
    differences: dict[str, dict[str, list[int]]] = {}
    for share_id, (table_id, detail_id) in DISTRICT_TABLES.items():
        path = folder / f"{table_id}.json"
        details = json.loads(path.read_text(encoding="utf-8"))["details"]
        [printed] = [item["values"] for item in details if item["id"] == detail_id]
        layer = {code: row[columns_by_id[share_id]] for code, row in districts.items()}
        report.equal(
            f"{table_id}: districts missing from either source",
            sorted(layer.keys() ^ printed.keys()),
            [],
        )
        report.equal(
            f"{table_id}: national count and INE's printed district tables",
            sum(layer.values()),
            sum(printed.values()),
        )
        found = {
            code: [layer[code], printed[code]] for code in layer if layer[code] != printed[code]
        }
        if found:
            differences[table_id] = found
    return differences


# Indicators


def percent(part: int, whole: int) -> float | int:
    return rounded(100 * part / whole)


def hidden_areas(
    areas: Mapping[str, Counts | None], parent_digits: int = 4
) -> dict[tuple[str, ...], set[str]]:
    """Areas to hide for each denominator, so that no district total gives one away.

    An area hidden for all its dwellings stays hidden for the dwellings that
    answered, whose files also show the number of dwellings.
    """
    parents = {code: code[:parent_digits] for code in areas}

    def small(base: tuple[str, ...], already_hidden: Iterable[str] = ()) -> set[str]:
        return small_count_areas(
            {
                code: add_up(row, base) if row and has_counts(row, base) else None
                for code, row in areas.items()
            },
            parents,
            already_hidden=set(already_hidden),
        )

    hidden = {base: small(base) for base in dict.fromkeys(share.base for share in SHARES)}
    for share in SHARES:
        if share.denominator not in hidden:
            hidden[share.denominator] = small(share.denominator, hidden[share.base])
    return hidden


def hidden_notes(
    share: Share,
    base_label: str,
    areas: Mapping[str, Counts | None],
    hidden: Iterable[str],
) -> list[str]:
    codes = set(hidden)
    if not codes:
        return []
    who = "homes answered" if share.answered_only else f"{base_label.lower()} were counted"
    notes = [f"Hidden where fewer than {MIN_RATE_BASE} {who}."]
    if any(add_up(areas[code] or {}, share.denominator) >= MIN_RATE_BASE for code in codes):
        notes.append(
            "A few larger neighborhoods are also hidden where the district total would give a "
            "hidden number away."
        )
    return notes


def build_indicators(
    areas: Mapping[str, Counts | None],
    districts: Mapping[str, Counts],
    region: Region,
    source: Mapping[str, str],
    *,
    layer: Layer = BARRIOS,
    shares: Sequence[Share] = SHARES,
) -> list[dict[str, Any]]:
    """Build every rate. ``areas`` is keyed by official boundary code."""
    by_district = layer is DISTRICTS
    geography = region.district_geography if by_district else region.geography
    if geography is None:
        raise ValueError(f"{region.region_id} has no district geography.")
    hidden = hidden_areas(areas, 2 if by_district else 4)

    def reason(code: str, share: Share) -> str | None:
        counts = areas[code]
        if counts is None:
            return "not_published"
        if counts["pob1"] == 0:
            return "uninhabited"
        needed = (share.column, *share.answers, *(n for c in share.companions for n in c[2]))
        if not has_counts(counts, needed):
            return "not_published"
        if add_up(counts, share.denominator) == 0:
            return "not_applicable"
        return "small_count" if code in hidden[share.denominator] else None

    def printed(column: str) -> str:
        return (district_column(column) if by_district else column).upper()

    def series(
        pick: Callable[[Counts], float | int], missing: Mapping[str, str]
    ) -> dict[str, float | int | None]:
        return {
            code: pick(counts) if counts is not None and code not in missing else None
            for code, counts in areas.items()
        }

    total = {
        column: sum(counts[column] for counts in districts.values())
        for column in COUNT_COLUMNS
    }
    indicators: list[dict[str, Any]] = []
    for share in shares:
        missing = {
            code: text for code in areas if (text := reason(code, share)) is not None
        }
        small = [code for code, text in missing.items() if text == "small_count"]

        def detail(
            id_: str,
            label: str,
            unit: str,
            pick: Callable[[Counts], float | int],
            gaps: Mapping[str, str] = missing,
        ) -> dict[str, Any]:
            return {
                "id": id_,
                "label": label,
                "unit": unit,
                "decimals": 1 if unit == "percent" else 0,
                "values": series(pick, gaps),
            }

        base_id, base_label, unit = BASES[share.base]
        details = [
            detail("count", share.count_label, unit, lambda row, s=share: row[s.column]),
            detail(base_id, base_label, unit, lambda row, s=share: add_up(row, s.base)),
        ]
        if share.answered_only:
            answered = detail(
                "answered", "Answered", unit, lambda row, s=share: add_up(row, s.answers)
            )
            details.insert(1, answered)
        for id_, label, names in share.companions:
            details.append(detail(id_, label, unit, lambda row, n=names: add_up(row, n)))
        notes = [
            *share.notes,
            *(text for region_id, text in share.region_notes if region_id == region.region_id),
            *hidden_notes(share, base_label, areas, small),
        ]
        reliability = None
        if share.answers:

            def unreported(row: Counts, s: Share = share) -> float | int:
                base = add_up(row, s.base)
                return percent(base - add_up(row, s.answers), base)

            details.append(
                detail("not-reported", share.unreported_label, "percent", unreported)
            )
            if share.answered_only and region.unreported_limit is not None:
                reliability = {
                    "detail": "not-reported",
                    "limit": region.unreported_limit,
                    "label": f"Not reported by over {region.unreported_limit}% of homes",
                }
        values = series(
            lambda row, s=share: percent(row[s.column], add_up(row, s.denominator)), missing
        )
        breaks = quantile_breaks(values.values(), separate_zeros=True)
        overall = percent(total[share.column], add_up(total, share.denominator))
        reference: dict[str, Any] = {
            "label": region.label,
            # The exact rate and the visible counts would give the sum of the hidden ones.
            "value": rounded(overall, 1) if small else overall,
        }
        if share.published is None or not region.check_asuncion_tables:
            reference["note"] = (
                f"The {region.label} figure comes from INE's district layer in the same "
                "geoportal."
                + (" INE prints no table with it." if share.published is None else "")
            )
        indicators.append(
            build_indicator(
                indicator_id=share.id,
                label=share.label,
                description=share.description,
                theme=share.theme,
                group=(
                    DISTRICT_GROUPS.get(share.group, share.group) if by_district else share.group
                ),
                geography=geography,
                unit="percent",
                decimals=1,
                year=CENSUS_YEAR,
                basis="census",
                source={
                    **source,
                    "table": (
                        f"geoportal layer {layer.title}, {printed(share.column)} / "
                        + (
                            f"{printed(share.answers[0])} to {printed(share.answers[-1])}"
                            if share.answered_only
                            else " + ".join(printed(name) for name in share.base)
                        )
                    ),
                },
                license_info={**LICENSE, "url": layer.page_url},
                values=values,
                missing=missing,
                # A class that starts at 100% would read "100% or more".
                breaks=[item for item in breaks if item < 100] or breaks,
                notes=notes,
                reference=reference,
                details=details,
                reliability=reliability,
            )
        )
    return indicators


def district_shares() -> list[Share]:
    """Shares without a printed district table, which nothing else publishes."""
    return [share for share in SHARES if share.id not in DISTRICT_TABLES]


# Files


def fetch_files(download_dir: Path, *, allow_network: bool) -> dict[str, Any]:
    """Download what is not cached yet and return the retrieval log."""
    download_dir.mkdir(parents=True, exist_ok=True)
    log_path = download_dir / "sources.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else {}
    for filename, url in FILES.items():
        path = download_dir / filename
        if path.is_file() and filename in log:
            continue
        if not allow_network:
            msg = f"{path} is not cached and --offline is set. Source: {url}"
            raise FileNotFoundError(msg)
        import requests

        print(f"Downloading {url}")
        # The portal builds the layer files on request, which takes minutes.
        response = requests.get(url, timeout=600)
        response.raise_for_status()
        expected = b"{" if filename.endswith(".json") else b"PK"
        if not response.content.startswith(expected):
            raise SourceLayerError(f"{url} did not return the expected file type.")
        path.write_bytes(response.content)
        log[filename] = {"url": url, "retrieved": date.today().isoformat()}
        log_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    return log


def read_metadata(path: Path, layer: Layer) -> dict[str, str]:
    """Check the license in the portal's catalog entry and return its dates."""
    payload = json.loads(path.read_text(encoding="utf-8"))["dataset"]
    if payload["alternate"] != f"geonode:{layer.name}":
        raise SourceLayerError(f"Dataset {layer.dataset_id} is now {payload['alternate']!r}.")
    license_id = (payload.get("license") or {}).get("identifier")
    constraints = clean(payload.get("constraints_other"))
    if license_id != LICENSE_ID or constraints:
        raise SourceLayerError(
            f"{layer.name}: review the license, now {license_id!r} with {constraints!r}."
        )
    return {
        "title": layer.title,
        "url": layer.url,
        "publication_url": layer.page_url,
        "license": license_id,
        "attribution": clean(payload["attribution"]),
        "published": payload["date"][:10],
        "last_modified": payload["last_updated"][:10],
    }


def read_workbook(path: Path, sheets: Iterable[str] | None = None) -> dict[str, list[list[Any]]]:
    import openpyxl

    book = openpyxl.load_workbook(path, data_only=True)
    return {
        name: [list(row) for row in book[name].iter_rows(max_col=4, values_only=True)]
        for name in (sheets or book.sheetnames[:1])
    }


def export_indicators(
    region: Region, *, download_dir: Path, allow_network: bool
) -> dict[str, Any]:
    log = fetch_files(download_dir, allow_network=allow_network)
    metadata = {
        "barrios": read_metadata(download_dir / "barrios.json", BARRIOS),
        "districts": read_metadata(download_dir / "districts.json", DISTRICTS),
    }
    (dictionary,) = read_workbook(download_dir / "dictionary.xlsx").values()
    check_dictionary(dictionary)

    tables = {
        name: dbf_bytes((download_dir / f"{name}.zip").read_bytes()) for name in metadata
    }
    report = Report()
    layer_rows = read_barrios(read_dbf(tables["barrios"]), region)
    districts = read_districts(read_dbf(tables["districts"]), region)
    check_parts(layer_rows, report)
    differences = check_districts(layer_rows, districts, region, report)
    if region.check_asuncion_tables:
        check_tables(
            layer_rows,
            read_workbook(download_dir / "population.xlsx", ["CA3"])
            | read_workbook(
                download_dir / "dwellings.xlsx",
                [name for name in TABLE_TITLES if name != "CA3"],
            ),
            report,
        )

    barrios, join = join_barrios(layer_rows, area_codes(region.geography), region)

    def source_of(name: str, layer: Layer) -> dict[str, str]:
        return {
            "name": CENSUS_NAME,
            "url": layer.url,
            "publication_url": layer.page_url,
            "last_modified": metadata[name]["last_modified"],
            "sha256": records_sha256(tables[name]),
        }

    indicators = build_indicators(
        barrios,
        districts,
        region,
        source_of("barrios", BARRIOS),
    )
    district_indicators: list[dict[str, Any]] = []
    printed_differences: dict[str, dict[str, list[int]]] = {}
    if region.district_geography is not None:
        printed_differences = check_district_tables(
            districts,
            indicators_dir(region.region_id) / "values" / "district",
            report,
        )
        report.equal(
            "Districts missing from the layer or its boundaries",
            sorted(districts.keys() ^ set(area_codes(region.district_geography))),
            [],
        )
        district_indicators = build_indicators(
            districts,
            districts,
            region,
            source_of("districts", DISTRICTS),
            layer=DISTRICTS,
            shares=district_shares(),
        )
    publish_indicators(region.region_id, [*indicators, *district_indicators])

    summary = {
        "geography": region.geography,
        "areas": len(barrios),
        "indicators": [indicator["id"] for indicator in indicators],
        "license": {**LICENSE, "use_note": USE_NOTE},
        "sources": [
            *(
                {
                    **metadata[name],
                    "retrieved": log[f"{name}.zip"]["retrieved"],
                    "attribute_records_sha256": records_sha256(tables[name]),
                }
                for name in metadata
            ),
            *(
                {
                    **log[filename],
                    "sha256": hashlib.sha256(
                        (download_dir / filename).read_bytes()
                    ).hexdigest(),
                }
                for filename in FILES
                if filename.endswith(".xlsx")
            ),
        ],
        "join": join,
        "minimum_base": MIN_RATE_BASE,
        "areas_without_data": {
            reason: sorted(
                {
                    code
                    for indicator in indicators
                    for code, text in indicator["missing"].items()
                    if text == reason
                }
            )
            for reason in sorted(
                {text for item in indicators for text in item["missing"].values()}
            )
        },
        "districts_with_other_totals": differences,
        **(
            {}
            if region.district_geography is None
            else {
                "hidden_areas": {
                    indicator["id"]: sum(
                        text == "small_count" for text in indicator["missing"].values()
                    )
                    for indicator in indicators
                },
                "district_indicators": [item["id"] for item in district_indicators],
                "districts_with_other_printed_counts": printed_differences,
            }
        ),
        "checks": report.checks,
        "variables_left_out": [
            {"variables": names, "reason": text} for names, text in LEFT_OUT
        ],
    }
    write_json(
        indicators_dir(region.region_id) / "reports" / "ine-barrio-layer.json", summary
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=sorted(REGIONS), default="asuncion")
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path(
            os.environ.get("PARAGUAY_INE_BARRIO_LAYER_DOWNLOAD_DIR", DEFAULT_DOWNLOAD_DIR)
        ),
        help="Cache for the INE files",
    )
    parser.add_argument("--offline", action="store_true", help="Use cached files only")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = export_indicators(
        REGIONS[args.region],
        download_dir=args.download_dir.expanduser().resolve(),
        allow_network=not args.offline,
    )
    print(f"Published {len(summary['indicators'])} indicators for {summary['areas']} areas")
    print(f"  Joined {summary['join']['matched']} of {summary['join']['rows']} rows")
    print(f"  Without data: {summary['areas_without_data'] or 'none'}")
    for check in summary["checks"]:
        print(f"  {check['check']}: {check['computed']} / {check['published']}")


if __name__ == "__main__":
    main()
