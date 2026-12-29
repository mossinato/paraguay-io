"""Published district codes must be INE's official ones, never a row position."""

from __future__ import annotations

import json
import sys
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
