"""Published district codes must be INE's official ones, never a row position."""

from __future__ import annotations

import json
import sys
from itertools import pairwise
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from district_codes import DistrictCodeError, DistrictCodes  # noqa: E402

DISTRICTS_PATH = ROOT / "public" / "data" / "paraguay" / "population_districts.geojson"

# Written out here, not read from the crosswalk, so an edit there cannot hide a
# regression. Source: INE, Códigos de distritos INE 2022, and Cuadro A1.
CHACO_DISTRICTS = {
    "1502": ("Benjamín Aceval", 22_008),
    "1503": ("Puerto Pinasco", 9_241),
    "1504": ("Villa Hayes", 47_967),
    "1505": ("Nanawa", 6_005),
    "1506": ("José Falcón", 3_693),
    "1507": ("Tte. 1° Manuel Irala Fernández", 20_145),
    "1508": ("Teniente Esteban Martínez", 2_743),
    "1509": ("General José María Bruguez", 2_491),
    "1510": ("Campo Aceval", 5_848),
    "1511": ("Nueva Asunción", 3_172),
    "1602": ("Mariscal José Félix Estigarribia", 13_174),
    "1604": ("Filadelfia", 20_595),
    "1605": ("Loma Plata", 20_545),
    "1606": ("Boquerón", 16_764),
    "1701": ("Fuerte Olimpo", 4_586),
    "1702": ("Puerto Casado", 5_439),
    "1704": ("Bahía Negra", 2_768),
    "1705": ("Carmelo Peralta", 4_402),
}

# Longitude and latitude of each district's main town, from the "Ciudades
# Paraguay_2022" layer of INE's Cartografía Digital 2022.
CHACO_TOWNS = {
    "1502": (-57.5568, -24.9985),
    "1503": (-57.8408, -22.6457),
    "1504": (-57.5308, -25.0893),
    "1505": (-57.7017, -25.2961),
    "1506": (-57.7131, -25.2184),
    "1507": (-59.5849, -22.8143),
    "1508": (-59.8003, -24.0834),
    "1509": (-58.8208, -24.7529),
    "1510": (-59.7663, -23.2006),
    "1511": (-57.6419, -25.2513),
    "1602": (-60.5989, -22.0238),
    "1604": (-60.0321, -22.3545),
    "1605": (-59.8318, -22.3815),
    "1606": (-60.1199, -22.6458),
    "1701": (-57.8733, -21.0452),
    "1702": (-57.9456, -22.2847),
    "1704": (-58.1677, -20.2350),
    "1705": (-57.9142, -21.6724),
}


def _published() -> dict[str, dict]:
    payload = json.loads(DISTRICTS_PATH.read_text(encoding="utf-8"))
    features = [feature["properties"] for feature in payload["features"]]
    published = {item["department_code"] + item["district_code"]: item for item in features}
    assert len(published) == len(features)
    return published


def test_published_codes_are_the_official_list() -> None:
    codes = DistrictCodes.load()
    published = _published()
    codes.require_all(published)
    for code, properties in published.items():
        assert codes.resolve(code[:2], properties["district_name"]) == code


def test_chaco_districts_keep_their_official_codes_and_population() -> None:
    published = _published()
    chaco = {
        code: (item["district_name"], item["population_total"])
        for code, item in published.items()
        if code[:2] in {"15", "16", "17"}
    }
    assert chaco == CHACO_DISTRICTS


def _contains(geometry: dict, point: tuple[float, float]) -> bool:
    """Even-odd rule over every ring, so holes count as outside."""
    assert geometry["type"] == "Polygon"
    x, y = point
    inside = False
    for ring in geometry["coordinates"]:
        for (x1, y1), (x2, y2) in pairwise(ring):
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                inside = not inside
    return inside


def test_chaco_codes_sit_on_the_polygon_that_holds_their_town() -> None:
    payload = json.loads(DISTRICTS_PATH.read_text(encoding="utf-8"))
    polygons = {
        item["properties"]["department_code"] + item["properties"]["district_code"]: item["geometry"]
        for item in payload["features"]
        if item["properties"]["department_code"] in {"15", "16", "17"}
    }
    found = {
        code: [key for key, polygon in polygons.items() if _contains(polygon, town)]
        for code, town in CHACO_TOWNS.items()
    }
    assert found == {code: [code] for code in CHACO_TOWNS}


def test_same_name_resolves_inside_its_department() -> None:
    codes = DistrictCodes.load()
    assert codes.resolve("07", "Bella Vista") == "0702"
    assert codes.resolve("13", "Bella Vista") == "1302"
    with pytest.raises(DistrictCodeError, match="not listed"):
        codes.resolve("08", "Filadelfia")


def test_unknown_spelling_fails_instead_of_guessing() -> None:
    with pytest.raises(DistrictCodeError, match="Filadelfa"):
        DistrictCodes.load().resolve("16", "Filadelfa")


def test_incomplete_or_wrong_code_lists_fail() -> None:
    codes = DistrictCodes.load()
    official = list(codes.labels)
    with pytest.raises(DistrictCodeError, match="absent"):
        codes.require_all(official[:-1])
    with pytest.raises(DistrictCodeError, match="unknown"):
        codes.require_all([*official, "1501"])
    with pytest.raises(DistrictCodeError, match="repeated"):
        codes.require_all([*official, "1502"])
