"""Shared indicator format: registries, validation, and publication.

Every export script that publishes a mappable indicator builds plain
dictionaries in the format described in ``docs/INDICATOR_FORMAT.md`` and hands
them to ``publish_indicators``. That call validates each indicator, writes one
JSON file per indicator, and rebuilds the region ``index.json`` from the files
on disk, so exports that own different indicators do not overwrite each other.

Rebuild an index without re-running an export (for example after a merge
conflict in ``index.json``)::

    python scripts/indicator_format.py
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DATA_DIR = ROOT / "public" / "data"
CROSSWALK_DIR = ROOT / "scripts" / "crosswalks"

FORMAT_VERSION = 1

INE_LICENSE = {
    "name": "INE Licencia de Uso de la Información Pública",
    "url": "https://www.ine.gov.py/microdatos/license.php",
}

GEOGRAPHY_LEVELS = ("neighborhood", "segment", "district", "department")

# Order here is the order of the groups in the picker.
THEMES: tuple[dict[str, str], ...] = (
    {"id": "population", "label": "Population and age", "palette": "blue"},
    {"id": "households", "label": "Households and children", "palette": "teal"},
    {"id": "socioeconomic-level", "label": "Socioeconomic level", "palette": "teal"},
    {"id": "income-poverty", "label": "Income and poverty", "palette": "purple"},
    {"id": "education", "label": "Education", "palette": "green"},
    {"id": "disability", "label": "Disability", "palette": "orange"},
    {"id": "housing", "label": "Housing and services", "palette": "brown"},
    {"id": "employment", "label": "Employment", "palette": "teal"},
    {"id": "migration", "label": "Migration", "palette": "blue"},
    {"id": "language-ethnicity", "label": "Language and ethnicity", "palette": "green"},
    {"id": "economy", "label": "Businesses and economy", "palette": "brown"},
    {"id": "mobility", "label": "Daily trips", "palette": "purple"},
)

# Groups listed first inside a theme. The others follow in alphabetical order.
LEADING_GROUPS: dict[str, tuple[str, ...]] = {
    "income-poverty": ("Monetary poverty", "Multidimensional poverty (IPM)"),
    "education": ("School attendance",),
}

# Unit id -> suffix printed directly after a formatted value.
UNITS: dict[str, str] = {
    "percent": "%",
    "people": " people",
    "households": " households",
    "dwellings": " dwellings",
    "years": " years",
    "men_per_100_women": " men per 100 women",
    "people_per_household": " people per household",
    "people_per_dwelling": " people per dwelling",
    "children_per_woman": " children per woman",
    "per_thousand": " per 1,000 residents",
    "guaranies": " PYG",
    "index": "",
    "businesses": "",
    "workers": " workers",
    "billion_guaranies": " billion PYG",
    "trips": " trips",
    "sampled_trips": "",
    "hectares": " ha",
    "dwellings_per_hectare": " dwellings per ha",
    # An ordered class. The UI prints the class label instead of the number.
    "level": "",
}

BASES: dict[str, str] = {
    "census": "Census count, or a rate or median computed from census counts",
    "model_estimate": "Statistical model estimate, such as small-area estimation",
    "survey_estimate": "Direct estimate from a sample survey",
    "projection": "Population projection",
    "classification": "Ordered classes assigned by the source from several measures",
    "point_count": "Count of the approximate locations the source publishes",
}

MISSING_REASONS: dict[str, str] = {
    "uninhabited": "No resident population",
    "not_published": "Not published by the source",
    "suppressed": "Withheld by the source for confidentiality",
    "not_investigated": "Question not asked in this area",
    "small_count": "Hidden to protect small numbers",
    "outside_sample": "Not covered by the survey sample",
    "not_applicable": "Not defined for this area",
    "unmatched": "Source row could not be matched to this area",
    "not_listed": "Not a separate district in this source",
    "small_sample": "Too few survey cases to publish",
}

# Rates and means over fewer people, households, or dwellings are hidden.
MIN_RATE_BASE = 50

# ``code_note`` is optional. Set it when the code is not an official one; the
# popup prints the code and this note.
# ``area_names`` is an optional file under ``scripts/crosswalks/`` whose labels
# replace the boundary names in the UI. The index publishes them by code.
GEOGRAPHIES: dict[str, dict[str, Any]] = {
    "asuncion-neighborhood": {
        "id": "asuncion-neighborhood",
        "region_id": "asuncion",
        "level": "neighborhood",
        "label": "Asunción neighborhoods",
        "boundary_url": "/data/asuncion/neighborhoods.geojson",
        "code_properties": ["clave_bar"],
        "name_property": "name",
        "parent_name_property": None,
        "area_count": 68,
        "area_names": "asuncion_neighborhoods.json",
    },
    "asuncion-segment": {
        "id": "asuncion-segment",
        "region_id": "asuncion",
        "level": "segment",
        "label": "Asunción census segments",
        "boundary_url": "/data/asuncion/census-segments.geojson",
        "code_properties": ["segment_id"],
        "code_note": "Paraguay-io id, not an INE code",
        "name_property": "name",
        "parent_name_property": "neighborhood",
        "area_count": 1480,
        "area_names": None,
    },
    "paraguay-district": {
        "id": "paraguay-district",
        "region_id": "paraguay",
        "level": "district",
        "label": "Districts of Paraguay",
        "boundary_url": "/data/paraguay/population_districts.geojson",
        "code_properties": ["department_code", "district_code"],
        "name_property": "district_name",
        "parent_name_property": "department_name",
        "area_count": 263,
        "area_names": None,
    },
    "paraguay-department": {
        "id": "paraguay-department",
        "region_id": "paraguay",
        "level": "department",
        "label": "Departments of Paraguay",
        "boundary_url": "/data/paraguay/population_departments.geojson",
        "code_properties": ["department_code"],
        "name_property": "department_name",
        "parent_name_property": None,
        "area_count": 18,
        "area_names": None,
    },
}

# Text for areas the boundary file draws as points. The index adds their codes, and
# leaves the note out once every area is a polygon.
POINT_NOTES: dict[str, dict[str, str]] = {
    "paraguay-district": {
        "legend": (
            "Circles are newer districts. Their position is approximate, and their area is "
            "colored as the district they were split from."
        ),
        "popup": (
            "The circle's position is approximate. On this map, the district's area is "
            "colored as the district it was split from."
        ),
    },
}

REQUIRED_FIELDS = (
    "format_version",
    "id",
    "label",
    "description",
    "theme",
    "group",
    "geography",
    "geography_level",
    "unit",
    "unit_suffix",
    "decimals",
    "year",
    "basis",
    "source",
    "license",
    "notes",
    "classification",
    "reference",
    "values",
    "missing",
)
OPTIONAL_FIELDS = (
    "intervals",
    "interval_label",
    "details",
    "reliability",
    "warning",
    "key_notes",
    "area_notes",
)
SOURCE_FIELDS = ("name", "table", "url", "publication_url", "last_modified", "sha256")
# Dropped from index.json; the picker loads them with the indicator file.
VALUE_FIELDS = ("values", "missing", "intervals", "details", "area_notes")

ID_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
MAX_CLASSES = 7


class IndicatorFormatError(ValueError):
    """Raised when an indicator breaks the published format."""


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def boundary_path(geography_id: str) -> Path:
    url = GEOGRAPHIES[geography_id]["boundary_url"]
    return ROOT / "public" / url.lstrip("/")


def area_codes(geography_id: str) -> list[str]:
    """Official codes of every published area, in boundary-file order."""
    geography = GEOGRAPHIES[geography_id]
    payload = json.loads(boundary_path(geography_id).read_text(encoding="utf-8"))
    codes = [
        "".join(str(feature["properties"][key]) for key in geography["code_properties"])
        for feature in payload["features"]
    ]
    if len(set(codes)) != geography["area_count"] or len(codes) != len(set(codes)):
        msg = (
            f"{geography['boundary_url']} has {len(set(codes))} distinct codes in "
            f"{len(codes)} features; expected {geography['area_count']}."
        )
        raise IndicatorFormatError(msg)
    return codes


def point_area_codes(geography_id: str) -> list[str]:
    """Areas the boundary file draws as a point, because it has no polygon for them."""
    payload = json.loads(boundary_path(geography_id).read_text(encoding="utf-8"))
    return [
        code
        for code, feature in zip(area_codes(geography_id), payload["features"], strict=True)
        if feature["geometry"]["type"] == "Point"
    ]


def rounded(value: float, places: int = 4) -> float | int:
    """Round for publication and drop a meaningless ``.0``."""
    result = round(float(value), places)
    return int(result) if result.is_integer() else result


def small_count_areas(
    bases: Mapping[str, int | None],
    parents: Mapping[str, str],
    *,
    minimum: int = MIN_RATE_BASE,
) -> set[str]:
    """Areas whose rate must be hidden, with the reason ``small_count``.

    ``bases`` holds each denominator. An area under ``minimum`` is hidden. If the
    hidden areas of one parent (such as a district) could be worked out from the
    parent total minus the visible areas, the next smallest areas are hidden too,
    until at least two areas with ``minimum`` cases between them are hidden.
    Empty areas have nothing to hide and do not count as cover.
    """
    families: dict[str, list[tuple[int, str]]] = {}
    for code, base in bases.items():
        if base:
            families.setdefault(parents[code], []).append((base, code))
    hidden: set[str] = set()
    for members in families.values():
        members.sort()
        taken = sum(base < minimum for base, _ in members)
        if not taken:
            continue
        while taken < len(members) and (
            taken < 2 or sum(base for base, _ in members[:taken]) < minimum
        ):
            taken += 1
        hidden.update(code for _, code in members[:taken])
    return hidden


def quantile_breaks(
    values: Iterable[float | None], *, classes: int = 5, decimals: int = 1
) -> list[float | int]:
    """Lower bounds of classes 2..n, with about the same number of areas in each.

    Bounds are rounded so the legend stays readable. Repeated bounds collapse,
    so skewed data can produce fewer classes.
    """
    ordered = sorted(value for value in values if value is not None)
    if not ordered:
        raise IndicatorFormatError("Cannot classify an indicator with no values.")
    breaks: list[float | int] = []
    for step in range(1, classes):
        position = step / classes * (len(ordered) - 1)
        low = math.floor(position)
        high = min(low + 1, len(ordered) - 1)
        quantile = ordered[low] + (ordered[high] - ordered[low]) * (position - low)
        candidate = rounded(quantile, decimals)
        if ordered[0] < candidate <= ordered[-1] and (not breaks or candidate > breaks[-1]):
            breaks.append(candidate)
    if not breaks:
        breaks.append(rounded(ordered[-1], decimals) or 1)
    return breaks


def count_breaks(values: Iterable[int], *, classes: int = 5) -> list[float | int]:
    """Whole-number breaks for counts. Areas with zero get a class of their own.

    Quantiles of small counts repeat, so this walks up the counts instead and
    closes a class once it holds its share of the areas that are left. No class
    is empty.
    """
    counts = Counter(values)
    breaks: list[float | int] = [1] if counts.pop(0, 0) else []
    open_classes = classes - len(breaks)
    left = counts.total()
    held = 0
    for count, areas in sorted(counts.items()):
        if open_classes > 1 and held and held >= left / open_classes:
            breaks.append(count)
            left -= held
            held = 0
            open_classes -= 1
        held += areas
    return breaks or [1]


def count_labels(breaks: Iterable[float | int]) -> list[str]:
    """Legend text for whole counts, such as ``None``, ``1``, ``2 to 4``, ``5 or more``."""
    bounds = [int(item) for item in breaks]
    labels = ["None" if bounds[0] == 1 else f"Under {bounds[0]:,}"]
    for low, following in itertools.pairwise(bounds):
        high = following - 1
        labels.append(f"{low:,}" if low == high else f"{low:,} to {high:,}")
    return [*labels, f"{bounds[-1]:,} or more"]


def build_indicator(
    *,
    indicator_id: str,
    label: str,
    description: str,
    theme: str,
    geography: str,
    unit: str,
    decimals: int,
    year: int,
    basis: str,
    source: Mapping[str, str],
    values: Mapping[str, float | int | None],
    missing: Mapping[str, str],
    breaks: list[float | int],
    class_labels: Iterable[str] | None = None,
    group: str | None = None,
    notes: Iterable[str] = (),
    reference: Mapping[str, Any] | None = None,
    intervals: Mapping[str, list[float | int]] | None = None,
    interval_label: str | None = None,
    details: Iterable[Mapping[str, Any]] = (),
    reliability: Mapping[str, Any] | None = None,
    warning: str | None = None,
    key_notes: Iterable[str] = (),
    area_notes: Mapping[str, str] | None = None,
    license_info: Mapping[str, str] = INE_LICENSE,
) -> dict[str, Any]:
    """Assemble one indicator in field order and validate it."""
    if unit not in UNITS:
        raise IndicatorFormatError(f"{indicator_id}: unknown unit {unit!r}.")
    if geography not in GEOGRAPHIES:
        raise IndicatorFormatError(f"{indicator_id}: unknown geography {geography!r}.")
    indicator: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "id": indicator_id,
        "label": label,
        "description": description,
        "theme": theme,
        "group": group,
        "geography": geography,
        "geography_level": GEOGRAPHIES[geography]["level"],
        "unit": unit,
        "unit_suffix": UNITS[unit],
        "decimals": decimals,
        "year": year,
        "basis": basis,
        "source": dict(source),
        "license": dict(license_info),
        "notes": list(notes),
        "classification": {"breaks": list(breaks)},
        "reference": dict(reference) if reference else None,
        "values": {code: values[code] for code in sorted(values)},
        "missing": {code: missing[code] for code in sorted(missing)},
    }
    if class_labels is not None:
        indicator["classification"]["labels"] = list(class_labels)
    if intervals:
        indicator["interval_label"] = interval_label
        indicator["intervals"] = {code: intervals[code] for code in sorted(intervals)}
    detail_list = [
        {
            "id": detail["id"],
            "label": detail["label"],
            "unit": detail["unit"],
            "unit_suffix": UNITS[detail["unit"]],
            "decimals": detail["decimals"],
            "values": {code: detail["values"][code] for code in sorted(detail["values"])},
        }
        for detail in details
    ]
    if detail_list:
        indicator["details"] = detail_list
    if reliability:
        indicator["reliability"] = dict(reliability)
    if warning is not None:
        indicator["warning"] = warning
    key_note_list = list(key_notes)
    if key_note_list:
        indicator["key_notes"] = key_note_list
    if area_notes:
        indicator["area_notes"] = {code: area_notes[code] for code in sorted(area_notes)}
    validate_indicator(indicator)
    return indicator


def _reliability_problems(indicator: Mapping[str, Any]) -> list[str]:
    rule = indicator["reliability"]
    required = {"detail", "limit", "label"}
    if not required <= set(rule) <= required | {"flag_when", "applies_to"}:
        return ["reliability needs detail, limit, and label; accepts only flag_when and applies_to"]
    problems: list[str] = []
    if rule.get("flag_when", "above") not in ("above", "below"):
        problems.append("reliability flag_when must be above or below")
    if not _is_number(rule["limit"]):
        problems.append("reliability limit must be a number")
    if not str(rule["label"]).strip():
        problems.append("reliability label is empty")
    measures = {detail["id"]: detail["values"] for detail in indicator.get("details", [])}
    if rule["detail"] not in measures:
        return [*problems, f"reliability names unknown detail {rule['detail']!r}"]
    target = rule.get("applies_to")
    if target is not None and target not in measures:
        return [*problems, f"reliability applies to unknown detail {target!r}"]
    # An area without the measure would look reliable, so a gap is an error.
    measure = measures[rule["detail"]]
    problems.extend(
        f"{code} has a value but no reliability measure"
        for code, value in (indicator["values"] if target is None else measures[target]).items()
        if value is not None and measure.get(code) is None
    )
    return problems


def validate_indicator(
    indicator: Mapping[str, Any], *, codes: Iterable[str] | None = None
) -> None:
    """Raise ``IndicatorFormatError`` listing every problem in ``indicator``."""
    problems: list[str] = []
    name = indicator.get("id", "<no id>")

    for field in REQUIRED_FIELDS:
        if field not in indicator:
            problems.append(f"missing field {field!r}")
    for field in indicator:
        if field not in REQUIRED_FIELDS and field not in OPTIONAL_FIELDS:
            problems.append(f"unknown field {field!r}")
    if problems:
        raise IndicatorFormatError(f"{name}: " + "; ".join(problems))

    if indicator["format_version"] != FORMAT_VERSION:
        problems.append(f"format_version must be {FORMAT_VERSION}")
    if not ID_PATTERN.match(str(indicator["id"])):
        problems.append("id must be lowercase words joined by hyphens")
    for field in ("label", "description"):
        if not str(indicator[field]).strip():
            problems.append(f"{field} is empty")
    if indicator["theme"] not in {theme["id"] for theme in THEMES}:
        problems.append(f"unknown theme {indicator['theme']!r}")
    geography = GEOGRAPHIES.get(indicator["geography"])
    if geography is None:
        problems.append(f"unknown geography {indicator['geography']!r}")
    elif indicator["geography_level"] != geography["level"]:
        problems.append("geography_level does not match the geography")
    if UNITS.get(indicator["unit"]) != indicator["unit_suffix"]:
        problems.append("unit and unit_suffix do not match the registry")
    if indicator["basis"] not in BASES:
        problems.append(f"unknown basis {indicator['basis']!r}")
    if not isinstance(indicator["year"], int):
        problems.append("year must be an integer")
    for field in SOURCE_FIELDS:
        if field not in indicator["source"]:
            problems.append(f"source is missing {field!r}")
    for field in ("url", "publication_url"):
        if not str(indicator["source"].get(field, "")).startswith("https://"):
            problems.append(f"source {field} must be an https URL")
    if not str(indicator["license"].get("url", "")).startswith("https://"):
        problems.append("license url must be an https URL")

    breaks = indicator["classification"].get("breaks", [])
    if not breaks or not all(_is_number(item) for item in breaks):
        problems.append("classification needs at least one numeric break")
    elif any(later <= earlier for earlier, later in itertools.pairwise(breaks)):
        problems.append("classification breaks must increase")
    if len(breaks) + 1 > MAX_CLASSES:
        problems.append(f"at most {MAX_CLASSES} classes are supported")
    labels = indicator["classification"].get("labels")
    if labels is None:
        if indicator["unit"] == "level":
            problems.append("the unit 'level' needs classification labels")
    elif len(labels) != len(breaks) + 1 or not all(str(label).strip() for label in labels):
        problems.append("classification needs one label for each class")

    values = indicator["values"]
    missing = indicator["missing"]
    expected = (
        set(codes)
        if codes is not None
        else (set(area_codes(indicator["geography"])) if geography else set(values))
    )
    if set(values) != expected:
        absent = sorted(expected - set(values))
        extra = sorted(set(values) - expected)
        problems.append(f"values must list every area: absent {absent}, unknown {extra}")
    for code, value in values.items():
        if value is None:
            if missing.get(code) not in MISSING_REASONS:
                problems.append(f"{code} is null without a known missing reason")
        elif not _is_number(value):
            problems.append(f"{code} is not a finite number")
        elif code in missing:
            problems.append(f"{code} has both a value and a missing reason")
    for code in missing:
        if code not in values:
            problems.append(f"missing lists unknown area {code}")

    intervals = indicator.get("intervals", {})
    if intervals and not indicator.get("interval_label"):
        problems.append("intervals need an interval_label")
    if indicator["basis"] == "model_estimate" and not intervals:
        problems.append("a model estimate must publish its intervals")
    for code, bounds in intervals.items():
        value = values.get(code)
        if len(bounds) != 2 or not all(_is_number(bound) for bound in bounds):
            problems.append(f"{code} interval must be two numbers")
        elif value is None or not bounds[0] <= value <= bounds[1]:
            problems.append(f"{code} value is outside its interval")
    for detail in indicator.get("details", []):
        if UNITS.get(detail["unit"]) != detail["unit_suffix"]:
            problems.append(f"detail {detail['id']} unit does not match the registry")
        if set(detail["values"]) != set(values):
            problems.append(f"detail {detail['id']} must list every area")
        for code, reason in missing.items():
            if reason == "small_count" and detail["values"].get(code) is not None:
                problems.append(f"detail {detail['id']} reveals the hidden area {code}")
        for code, value in detail["values"].items():
            if value is not None and not _is_number(value):
                problems.append(f"detail {detail['id']} {code} is not a finite number")
    if "reliability" in indicator:
        problems.extend(_reliability_problems(indicator))
    if "warning" in indicator and not str(indicator["warning"]).strip():
        problems.append("warning is empty")
    if not all(str(note).strip() for note in indicator.get("key_notes", [])):
        problems.append("a key note is empty")
    for code, note in indicator.get("area_notes", {}).items():
        if code not in indicator["values"]:
            problems.append(f"area_notes has unknown area {code}")
        if not str(note).strip():
            problems.append(f"the note of area {code} is empty")

    if problems:
        raise IndicatorFormatError(f"{name}: " + "; ".join(problems))


def indicators_dir(region_id: str) -> Path:
    return PUBLIC_DATA_DIR / region_id / "indicators"


def values_path(indicator: Mapping[str, Any], base_dir: Path) -> Path:
    return base_dir / "values" / indicator["geography_level"] / f"{indicator['id']}.json"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=1, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def _theme_rank(theme_id: str) -> int:
    return [theme["id"] for theme in THEMES].index(theme_id)


def _group_rank(theme_id: str, group: str | None) -> tuple[int, str]:
    if group is None:
        return -1, ""
    leading = LEADING_GROUPS.get(theme_id, ())
    return (leading.index(group) if group in leading else len(leading)), group


def _positions(coordinates: Any) -> Iterator[tuple[float, float]]:
    if isinstance(coordinates[0], (int, float)):
        yield coordinates[0], coordinates[1]
        return
    for part in coordinates:
        yield from _positions(part)


def boundary_bounds(geography_id: str) -> list[float]:
    """West, south, east, north of the boundary file, rounded outward."""
    payload = json.loads(boundary_path(geography_id).read_text(encoding="utf-8"))
    positions = [
        position
        for feature in payload["features"]
        for position in _positions(feature["geometry"]["coordinates"])
    ]
    west, south = (min(position[axis] for position in positions) for axis in (0, 1))
    east, north = (max(position[axis] for position in positions) for axis in (0, 1))
    return [
        math.floor(west * 1000) / 1000,
        math.floor(south * 1000) / 1000,
        math.ceil(east * 1000) / 1000,
        math.ceil(north * 1000) / 1000,
    ]


def _published_geography(geography: Mapping[str, Any]) -> dict[str, Any]:
    published = {**geography, "bounds": boundary_bounds(geography["id"])}
    if geography["area_names"]:
        path = CROSSWALK_DIR / geography["area_names"]
        payload = json.loads(path.read_text(encoding="utf-8"))
        published["area_names"] = {
            item["code"]: item["label"] for item in payload["neighborhoods"]
        }
    if note := POINT_NOTES.get(geography["id"]):
        codes = point_area_codes(geography["id"])
        if codes:
            published["point_areas"] = {**note, "codes": codes}
    return published


def build_index(region_id: str, *, base_dir: Path | None = None) -> dict[str, Any]:
    """Build ``index.json`` from the indicator files on disk.

    The result depends only on those files and this module, so rebuilding it is
    always a safe way to resolve a merge conflict.
    """
    base = base_dir or indicators_dir(region_id)
    entries: list[dict[str, Any]] = []
    for path in sorted((base / "values").glob("*/*.json")):
        indicator = json.loads(path.read_text(encoding="utf-8"))
        validate_indicator(indicator)
        if values_path(indicator, base) != path:
            raise IndicatorFormatError(f"{path} does not match its id or level.")
        if GEOGRAPHIES[indicator["geography"]]["region_id"] != region_id:
            raise IndicatorFormatError(f"{path} belongs to another region.")
        entry = {key: value for key, value in indicator.items() if key not in VALUE_FIELDS}
        entry["path"] = path.relative_to(base).as_posix()
        entries.append(entry)
    entries.sort(
        key=lambda entry: (
            GEOGRAPHY_LEVELS.index(entry["geography_level"]),
            _theme_rank(entry["theme"]),
            _group_rank(entry["theme"], entry["group"]),
            entry["id"],
        )
    )
    used_geographies = {entry["geography"] for entry in entries}
    return {
        "format_version": FORMAT_VERSION,
        "region_id": region_id,
        "themes": [dict(theme) for theme in THEMES],
        "bases": dict(BASES),
        "missing_reasons": dict(MISSING_REASONS),
        "geographies": [
            _published_geography(geography)
            for geography_id, geography in GEOGRAPHIES.items()
            if geography_id in used_geographies
        ],
        "indicators": entries,
    }


def publish_indicators(
    region_id: str,
    indicators: Iterable[Mapping[str, Any]],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Write indicator files, then rebuild the region index."""
    base = base_dir or indicators_dir(region_id)
    for indicator in indicators:
        validate_indicator(indicator)
        write_json(values_path(indicator, base), indicator)
    index = build_index(region_id, base_dir=base)
    write_json(base / "index.json", index)
    return index


def main() -> None:
    for region_id in sorted({item["region_id"] for item in GEOGRAPHIES.values()}):
        base = indicators_dir(region_id)
        if not (base / "values").is_dir():
            continue
        index = build_index(region_id)
        write_json(base / "index.json", index)
        print(f"{region_id}: indexed {len(index['indicators'])} indicators")


if __name__ == "__main__":
    main()
