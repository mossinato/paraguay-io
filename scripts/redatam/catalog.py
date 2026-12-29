"""Catalog of the CNPV 2022 tables to extract, in the priority order of the roadmap.

Each table counts one entity (dwellings, households, persons, or deaths) by
barrio and by one or more variables. The universe text says who is counted. It
is checked against the data: every program also returns the variable by age or
by dwelling type, so the stated universe can be compared with the observed one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

ENTITIES = ("VIVIENDA", "HOGAR", "PERSONA", "DEFUN")
ENTITY_LABELS = {
    "VIVIENDA": "dwellings",
    "HOGAR": "households",
    "PERSONA": "persons",
    "DEFUN": "deaths",
}

ALL_PERSONS = "All persons enumerated in the barrio, all ages"
OCCUPIED_PRIVATE = "Occupied private dwellings with persons present"
PRIVATE_HOUSEHOLDS = "Households in occupied private dwellings"
HOUSEHOLDS_WITH_HOMELESS = "Households in occupied private dwellings, and persons with no dwelling"

NOT_REPORTED = "not_reported"
NOT_INVESTIGATED = "not_investigated"
VALID = "valid"

_NOT_REPORTED_LABEL = re.compile(r"\bno\s+(especificad|informad|inform[oó]|declar)|\bignorado\b", re.IGNORECASE)
_NOT_INVESTIGATED_LABEL = re.compile(r"\bno\s+investigad|\bnot asked\b", re.IGNORECASE)


def category_status(label: str) -> str:
    """Tell a real answer from a non-answer that REDATAM stores as a category."""
    if _NOT_INVESTIGATED_LABEL.search(label):
        return NOT_INVESTIGATED
    if _NOT_REPORTED_LABEL.search(label):
        return NOT_REPORTED
    return VALID


@dataclass(frozen=True)
class Table:
    id: str
    item: int
    theme: str
    title: str
    entity: str
    variables: tuple[str, ...]
    universe: str
    defines: tuple[str, ...] = ()
    # Labels of categories created by our own DEFINE commands: variable -> code -> label.
    labels: dict[str, dict[int, str]] = field(default_factory=dict)
    # Lowest age in the universe. Lets tidy count persons of that age by barrio.
    min_age: int | None = None
    # REDATAM only stores "speaks it" and "not reported"; everybody else in the
    # universe does not speak the language.
    implicit_no: str | None = None
    # Census that asked the question: 1 national, 2 indigenous, None both. Persons
    # counted by the other one are "not investigated", not a "no".
    census: int | None = None
    sensitive: bool = False
    # INE's geoportal barrio layer already publishes the theme nationally, so REDATAM
    # is only queried for Asunción, as a cross-check.
    in_geoportal: bool = False
    notes: tuple[str, ...] = ()


# INE publishes education for ages 5 and over and literacy for ages 15 and over, while
# the database starts at age 3. These bands let both be rebuilt.
EDUCATION_AGE = ("PERSONA.EDAGE",)
EDUCATION_AGE_DEFINES = (
    ("DEFINE PERSONA.EDAGE AS RECODE PERSONA.P04 "
    "(3:4=1) (5:14=2) (15:24=3) (25:64=4) (65:HIGHEST=5) RANGE 1:5"),
)
EDUCATION_AGE_LABELS = {
    "PERSONA.EDAGE": {
        1: "3 to 4 years",
        2: "5 to 14 years",
        3: "15 to 24 years",
        4: "25 to 64 years",
        5: "65 years and over",
    }
}

CHILD_DEFINES = (
    "DEFINE HOGAR.NCHILD AS COUNT PERSONA FILTER PERSONA.P04 < 18 TYPE INTEGER",
    "DEFINE HOGAR.NCHILDG AS RECODE HOGAR.NCHILD (4:HIGHEST=4) RANGE 0:4",
)
CHILD_LABELS = {
    "HOGAR.NCHILDG": {
        0: "No persons under 18",
        1: "1 person under 18",
        2: "2 persons under 18",
        3: "3 persons under 18",
        4: "4 or more persons under 18",
    }
}
SIZE_DEFINES = ("DEFINE HOGAR.SIZEG AS RECODE HOGAR.V20 (10:HIGHEST=10) RANGE 1:10",)
SIZE_LABELS = {
    "HOGAR.SIZEG": {
        1: "1 person",
        **{size: f"{size} persons" for size in range(2, 10)},
        10: "10 or more persons",
    }
}
DEATH_AGE_DEFINES = (
    ("DEFINE DEFUN.AGEG AS RECODE DEFUN.D183 "
    "(0:0=1) (1:14=2) (15:29=3) (30:59=4) (60:150=5) (999:999=9) RANGE 1:9"),
)
DEATH_AGE_LABELS = {
    "DEFUN.AGEG": {
        1: "Under 1 year",
        2: "1 to 14 years",
        3: "15 to 29 years",
        4: "30 to 59 years",
        5: "60 years and over",
        9: "No especificado",
    }
}

# The labor questions were asked from age 10. INE publishes them for ages 15 and over.
WORK_AGE_DEFINES = (
    "DEFINE PERSONA.WORKAGE AS RECODE PERSONA.P04 (10:14=1) (15:HIGHEST=2) RANGE 1:2",
)
WORK_AGE_LABELS = {"PERSONA.WORKAGE": {1: "10 to 14 years", 2: "15 years and over"}}
# Where a person usually lives: 1 the district of the census visit, 2 another
# district, 3 another country, 9 not reported. The migration questions say "here",
# which is the person's own district only for code 1.
USUAL_RESIDENCE = "PERSONA.P07"
WORK_NOTE = "INE publishes this for ages 15 and over: use age band 2 to match it."


def _dwelling(table_id: str, theme: str, title: str, variable: str, **extra: object) -> Table:
    return Table(
        id=table_id,
        item=8,
        theme=theme,
        title=title,
        entity="VIVIENDA",
        variables=(f"VIVIENDA.{variable}",),
        in_geoportal=True,
        universe=str(extra.pop("universe", OCCUPIED_PRIVATE)),
        **extra,  # type: ignore[arg-type]
    )


def _household(table_id: str, theme: str, title: str, variable: str, **extra: object) -> Table:
    return Table(
        id=table_id,
        item=8,
        theme=theme,
        title=title,
        entity="HOGAR",
        variables=(f"HOGAR.{variable}",),
        universe=str(extra.pop("universe", PRIVATE_HOUSEHOLDS)),
        **extra,  # type: ignore[arg-type]
    )


def _person(
    table_id: str, theme: str, title: str, variable: str, min_age: int | None, **extra: object
) -> Table:
    default = ALL_PERSONS if not min_age else f"Persons aged {min_age} and over"
    # A custom universe without an age is a subset that ages cannot rebuild.
    if min_age is None and "universe" not in extra:
        min_age = 0
    return Table(
        id=table_id,
        item=8,
        theme=theme,
        title=title,
        entity="PERSONA",
        variables=(f"PERSONA.{variable}",),
        universe=str(extra.pop("universe", default)),
        min_age=min_age,
        **extra,  # type: ignore[arg-type]
    )


def _migration(table_id: str, title: str, variable: str, min_age: int | None) -> Table:
    return Table(
        id=table_id,
        item=8,
        theme="migration",
        title=title,
        entity="PERSONA",
        variables=(f"PERSONA.{variable}", USUAL_RESIDENCE),
        universe=f"Persons aged {min_age} and over" if min_age else ALL_PERSONS,
        min_age=min_age or 0,
        notes=(("Counted where enumerated. Use usual residence 1 for residents. INE's published "
                "migration tables also count residents who were elsewhere on census day."),),
    )


def _labor(
    table_id: str,
    title: str,
    variable: str,
    universe: str = "Employed persons aged 10 and over",
    min_age: int | None = None,
) -> Table:
    return Table(
        id=table_id,
        item=8,
        theme="employment",
        title=title,
        entity="PERSONA",
        variables=(f"PERSONA.{variable}", "PERSONA.WORKAGE"),
        universe=universe,
        defines=WORK_AGE_DEFINES,
        labels=WORK_AGE_LABELS,
        min_age=min_age,
        notes=(WORK_NOTE,),
    )


def _language(table_id: str, language: str, variable: str, *, sensitive: bool = False) -> Table:
    return _person(
        table_id, "language-ethnicity", f"Persons who speak {language}", variable, 3,
        universe="Persons aged 3 and over counted by the national census",
        implicit_no=f"Does not speak {language}", census=1, sensitive=sensitive,
        notes=(("REDATAM lists only speakers and non-answers. Non-speakers are the rest of the "
               "universe."),),
    )


def _good(table_id: str, title: str, variable: str, theme: str = "housing", note: str = "") -> Table:
    notes = (note,) if note else ()
    return _household(table_id, theme, title, variable, in_geoportal=True, notes=notes)


NOT_IN_INDIGENOUS = "Not asked in the indigenous census; those households carry code 8."

TABLES: tuple[Table, ...] = (
    # Roadmap item 7
    Table(
        "age-sex", 7, "population", "Population by five-year age group and sex", "PERSONA",
        ("PERSONA.GEDAD80", "PERSONA.P03"), ALL_PERSONS, min_age=0,
    ),
    Table(
        "relationship-under-18", 7, "households",
        "Persons aged 0 to 17 by relationship to the household head and age group", "PERSONA",
        ("PERSONA.P02", "PERSONA.GEDAD0A17"), "Persons aged 0 to 17",
    ),
    Table(
        "households-by-children", 7, "households",
        "Households by number of persons under 18", "HOGAR",
        ("HOGAR.NCHILDG",), "All households, including those in collective dwellings",
        defines=CHILD_DEFINES, labels=CHILD_LABELS,
    ),
    Table(
        "children-ever-born", 7, "households", "Women by number of children ever born alive",
        "PERSONA", ("PERSONA.P32",), "Women aged 12 and over",
    ),
    Table(
        "household-type", 7, "households", "Households by type", "HOGAR", ("HOGAR.TIPHOGA",),
        HOUSEHOLDS_WITH_HOMELESS, in_geoportal=True,
    ),
    Table(
        "household-size", 7, "households", "Households by number of members", "HOGAR",
        ("HOGAR.SIZEG",), "All households, including those in collective dwellings",
        defines=SIZE_DEFINES, labels=SIZE_LABELS,
    ),
    Table(
        "household-head-sex", 7, "households", "Households by sex of the head", "HOGAR",
        ("HOGAR.JEFATURA",), HOUSEHOLDS_WITH_HOMELESS, in_geoportal=True,
    ),
    Table(
        "education-level", 7, "education", "Persons by highest education level and age band",
        "PERSONA", ("PERSONA.NIVEDU", *EDUCATION_AGE), "Persons aged 3 and over", min_age=3,
        defines=EDUCATION_AGE_DEFINES, labels=EDUCATION_AGE_LABELS,
    ),
    Table(
        "years-of-study", 7, "education", "Persons by completed years of study and age band",
        "PERSONA", ("PERSONA.ANOESTUD", *EDUCATION_AGE), "Persons aged 3 and over", min_age=3,
        defines=EDUCATION_AGE_DEFINES, labels=EDUCATION_AGE_LABELS,
    ),
    Table(
        "literacy", 7, "education", "Persons by ability to read and write and age band",
        "PERSONA", ("PERSONA.P17", *EDUCATION_AGE), "Persons aged 3 and over", min_age=3,
        defines=EDUCATION_AGE_DEFINES, labels=EDUCATION_AGE_LABELS,
    ),
    Table(
        "literacy-by-grade", 7, "education",
        "Persons by whether they completed the second grade, INE's literacy proxy", "PERSONA",
        ("PERSONA.ALFAGRA", *EDUCATION_AGE), "Persons aged 15 and over", min_age=15,
        defines=EDUCATION_AGE_DEFINES, labels=EDUCATION_AGE_LABELS,
    ),
    # Roadmap item 8: dwellings
    _dwelling("dwelling-type", "housing", "Dwellings by type", "V01", universe="All dwellings"),
    _dwelling("dwelling-occupancy", "housing", "Dwellings by occupancy", "V02",
              universe="All dwellings"),
    _dwelling("area", "population", "Dwellings by urban or rural area", "AREAUR",
              universe="All dwellings"),
    _dwelling("wall-material", "housing", "Occupied dwellings by wall material", "V03"),
    _dwelling("floor-material", "housing", "Occupied dwellings by floor material", "V04"),
    _dwelling("roof-material", "housing", "Occupied dwellings by roof material", "V05"),
    _dwelling("water-source", "housing", "Occupied dwellings by water source", "V08"),
    _dwelling("water-distribution", "housing", "Occupied dwellings by water distribution", "V09"),
    _household("sanitation", "housing", "Households by toilet drainage", "V16",
               in_geoportal=True),
    _dwelling("electricity", "housing", "Occupied dwellings by electricity source", "V07"),
    _dwelling("waste-disposal", "housing", "Occupied dwellings by waste disposal", "V06"),
    _household("cooking-fuel", "housing", "Households by main cooking fuel", "V15",
               in_geoportal=True),
    _dwelling("land-tenure", "housing", "Occupied dwellings by tenure of the lot", "V10"),
    # Roadmap item 8: durables
    _good("has-smartphone", "Households with a touch-screen mobile phone", "V1401"),
    _good("has-flat-tv", "Households with a flat-screen television", "V1402"),
    _good("has-washing-machine", "Households with an automatic washing machine", "V1403"),
    _good("has-spin-dryer", "Households with a dryer", "V1404", note=NOT_IN_INDIGENOUS),
    _good("has-electric-shower", "Households with an electric shower", "V1405"),
    _good("has-water-heater", "Households with a water heater", "V1406", note=NOT_IN_INDIGENOUS),
    _good("has-microwave", "Households with a microwave oven", "V1411"),
    _good("has-computer", "Households with a computer", "V1412"),
    _good("has-tablet", "Households with a tablet", "V1413", note=NOT_IN_INDIGENOUS),
    _good("has-air-conditioner", "Households with air conditioning", "V1415"),
    _good("has-internet", "Households with an internet connection", "V1414"),
    _good("has-car", "Households with a car", "V1408"),
    _good("has-motorcycle", "Households with a motorcycle", "V1407"),
    _good("has-truck", "Households with a truck", "V1409", note=NOT_IN_INDIGENOUS),
    _good("has-pickup", "Households with a pickup or SUV", "V1410", note=NOT_IN_INDIGENOUS),
    # Roadmap item 8: employment
    _labor("activity-condition", "Persons by labor force status and age band", "CONACT",
           "Persons aged 10 and over", min_age=10),
    _labor("employment-category", "Employed persons by employment category and age band", "P31"),
    _labor("occupation", "Employed persons by occupation group and age band", "RECOCUP"),
    _labor("industry", "Employed persons by industry and age band", "RECRAMA"),
    _labor("economic-sector", "Employed persons by economic sector and age band", "SECTORECON"),
    # Roadmap item 8: migration
    _migration("birthplace", "Persons by place of birth and usual residence", "P11", None),
    _person("birth-department", "migration", "Persons by department of birth", "DPTONAC", None),
    _person("birth-country", "migration", "Persons by country of birth", "PAISNACGR", None),
    _person("arrival-period", "migration", "Foreign-born persons by arrival period", "P14P", None,
            universe="Persons born abroad or with no reported birthplace",
            notes=("Three of four cases have no reported year. Do not map it.",)),
    _migration("residence-2017", "Persons by place of residence in 2017 and usual residence",
               "P20", 5),
    _person("residence-department-2017", "migration",
            "Persons by department of residence in 2017", "DPTOANT", 5),
    # Roadmap item 8: language and indigenous belonging
    _language("speaks-guarani", "Guaraní", "P1601A"),
    _language("speaks-spanish", "Spanish", "P1602A"),
    _language("speaks-portuguese", "Portuguese", "P1604A"),
    _language("speaks-german", "German", "P1605A"),
    _language("speaks-english", "English", "P1606A"),
    _language("speaks-indigenous-language", "another indigenous language", "P1608", sensitive=True),
    _person("first-language", "language-ethnicity",
            "Persons in the indigenous census by first language", "P18A", 3, census=2,
            universe="Persons aged 3 and over counted by the indigenous census", sensitive=True),
    _person("indigenous-belonging", "language-ethnicity", "Persons by indigenous belonging",
            "PERINDI", None, sensitive=True),
    # Roadmap item 8: unmet basic needs and deaths
    _household("nbi-any", "income-poverty", "Households with at least one unmet basic need",
               "NBI1"),
    _household("nbi-dwelling-quality", "income-poverty",
               "Households with an unmet need in dwelling quality", "NBICAL"),
    _household("nbi-sanitation", "income-poverty",
               "Households with an unmet need in sanitary infrastructure", "NBINS"),
    _household("nbi-education", "income-poverty",
               "Households with an unmet need in access to education", "NBIAC"),
    _household("nbi-subsistence", "income-poverty",
               "Households with an unmet need in subsistence capacity", "NBICS"),
    _household("household-deaths", "population", "Households with a death in 2021", "V17A",
               sensitive=True),
    Table(
        "deaths-by-sex", 8, "population", "Deaths reported by households in 2021, by sex",
        "DEFUN", ("DEFUN.D184",), "Deaths from January to December 2021 reported by households",
        sensitive=True,
    ),
    Table(
        "deaths-by-age", 8, "population", "Deaths reported by households in 2021, by age",
        "DEFUN", ("DEFUN.AGEG",), "Deaths from January to December 2021 reported by households",
        defines=DEATH_AGE_DEFINES, labels=DEATH_AGE_LABELS, sensitive=True,
    ),
)

TABLES_BY_ID = {table.id: table for table in TABLES}

DEFICIT_FIELDS: dict[str, tuple[str, str]] = {
    "DCUANV": ("quantitative-new-dwellings", "Quantitative deficit: new dwellings needed"),
    "DCUALT": ("qualitative-total", "Qualitative deficit: dwellings to improve or expand"),
    "DCUALA": ("qualitative-expansion", "Qualitative deficit: expansion"),
    "DCUALM": ("qualitative-improvement", "Qualitative deficit: improvement"),
    "DCUALAM": (
        "qualitative-expansion-improvement",
        "Qualitative deficit: expansion and improvement",
    ),
}

GOODS = {
    "V1401": "smartphone", "V1402": "tv", "V1403": "washing_machine", "V1404": "dryer",
    "V1405": "electric_shower", "V1406": "water_heater", "V1407": "motorcycle",
    "V1411": "microwave", "V1412": "computer", "V1413": "tablet", "V1414": "internet",
    "V1415": "air_conditioner",
}


ASUNCION_SELECTION = 'SELECTION "/usr/redatam/db/cen22/sels/00 Asuncion-sel.json"'
# Each band is coded with its lowest age, so "aged n and over" is a sum of bands.
AGE_BAND_STARTS = (0, 3, 5, 10, 15)
AGE_BAND_DEFINE = (
    "DEFINE PERSONA.AGEBAND AS RECODE PERSONA.P04 "
    "(0:2=0) (3:4=3) (5:9=5) (10:14=10) (15:HIGHEST=15) RANGE 0:15"
)
UNIVERSE_DIMENSIONS = {
    "PERSONA": ("VIVIENDA.TIPO", "PERSONA.P04"),
    "HOGAR": ("VIVIENDA.TIPO", "VIVIENDA.V01", "VIVIENDA.V02"),
    "VIVIENDA": ("VIVIENDA.TIPO", "VIVIENDA.V01", "VIVIENDA.V02"),
    "DEFUN": ("VIVIENDA.TIPO", "VIVIENDA.V01"),
}


def frequency(name: str, dimensions: tuple[str, ...] | list[str]) -> str:
    return (
        f"TABLE {name} AS FREQUENCY OF {' BY '.join(dimensions)} "
        f'OUTFILE "{name.lower()}.json" overwrite'
    )


def table_program(table: Table, selection: str = "") -> str:
    """Counts by barrio, the same counts without barrio, and the universe check."""
    first = table.variables[0]
    universe = [item for item in UNIVERSE_DIMENSIONS[table.entity] if item != first]
    return "\n".join(
        [
            "RUNDEF Job",
            selection,
            *table.defines,
            frequency("BYBARRIO", ["BARRIO.REDCODEN", *table.variables]),
            frequency("OVERALL", list(table.variables)),
            frequency("UNIVERSE", [*universe, first]),
        ]
    )


def base_programs(selection: str = "") -> dict[str, str]:
    """Entity totals by barrio and census type, ages by barrio, and barrio names."""
    totals = ["RUNDEF Job", selection]
    for entity in ENTITIES:
        totals.append(f"DEFINE {entity}.ALLROWS AS 1 RANGE 1:1 TYPE INTEGER")
    for entity in ENTITIES:
        totals.append(
            frequency(
                f"N{entity}", ["BARRIO.REDCODEN", "VIVIENDA.TIPO", f"{entity}.ALLROWS"]
            )
        )
    return {
        "base-totals": "\n".join(totals),
        "base-ages": "\n".join(
            [
                "RUNDEF Job",
                selection,
                AGE_BAND_DEFINE,
                frequency("AGES", ["BARRIO.REDCODEN", "VIVIENDA.TIPO", "PERSONA.AGEBAND"]),
            ]
        ),
        "base-names": f'RUNDEF Job\n{selection}\nTABLE NAMES AS AREALIST OF BARRIO, BARRIO.NBAR, BARRIO.REDCODEN OUTFILE "names.json" overwrite',
    }


def district_programs() -> dict[str, str]:
    """Housing deficit, and the extra district tables that published figures need."""
    fields = ", ".join(f"DISTRITO.{name}" for name in ("NDIST", *DEFICIT_FIELDS))
    goods = ["RUNDEF Job"]
    for variable in GOODS:
        goods.append(
            f"DEFINE VIVIENDA.N{variable} AS COUNT HOGAR "
            f"FILTER HOGAR.{variable} = 1 TYPE INTEGER"
        )
        goods.append(
            f"DEFINE VIVIENDA.H{variable} AS RECODE VIVIENDA.N{variable} (1:HIGHEST=1) RANGE 0:1"
        )
    goods.append("DEFINE VIVIENDA.NVEH AS COUNT HOGAR FILTER HOGAR.V1408 = 1 OR "
                 "HOGAR.V1409 = 1 OR HOGAR.V1410 = 1 TYPE INTEGER")
    goods.append("DEFINE VIVIENDA.HVEH AS RECODE VIVIENDA.NVEH (1:HIGHEST=1) RANGE 0:1")
    goods.append("DEFINE VIVIENDA.NDRAIN AS COUNT HOGAR FILTER HOGAR.V16 = 1 OR "
                 "HOGAR.V16 = 2 TYPE INTEGER")
    goods.append("DEFINE VIVIENDA.HDRAIN AS RECODE VIVIENDA.NDRAIN (1:HIGHEST=1) RANGE 0:1")
    for variable in (*GOODS, "VEH", "DRAIN"):
        goods.append(frequency(f"D{variable}", ["DISTRITO.REDCODEN", f"VIVIENDA.H{variable}"]))
    goods.append(
        frequency("DTYPE", ["DISTRITO.REDCODEN", "VIVIENDA.V02", "VIVIENDA.V01"])
    )
    return {
        "district-housing-deficit": (
            f'RUNDEF Job TABLE DEFICIT AS AREALIST OF DISTRITO, {fields} '
            'OUTFILE "deficit.json" overwrite'
        ),
        "control-dwelling-goods": "\n".join(goods),
        "control-usual-residence": "\n".join(
            [
                "RUNDEF Job",
                frequency("BIRTHPLACE", ["PERSONA.DISTRES", "PERSONA.P11"]),
                frequency("RESIDENCE2017", ["PERSONA.DISTRES", "PERSONA.DPTOANT"]),
                frequency("COUNTRY", ["PERSONA.DPTORES", "PERSONA.PAISNACGR"]),
            ]
        ),
    }
