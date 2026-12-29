"""Official INE 2022 district codes and the reviewed names that lead to them.

INE tables print district names without codes. The codes are not consecutive:
Presidente Hayes starts at 02 and Boquerón goes 02, 04, 05, 06, so the position
of a row must never stand in for a code. ``DistrictCodes`` looks a printed name
up inside its department and raises when the exact spelling was not reviewed.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

CROSSWALK_PATH = Path(__file__).resolve().parent / "crosswalks" / "paraguay_districts.json"
DISTRICT_COUNT = 263


class DistrictCodeError(ValueError):
    """Raised when a district name or code cannot be resolved with certainty."""


def clean_name(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


class DistrictCodes:
    """Exact lookup from (department code, printed name) to the four-digit code."""

    def __init__(self, districts: Iterable[Mapping[str, Any]]) -> None:
        self.labels: dict[str, str] = {}
        self._codes: dict[tuple[str, str], str] = {}
        for item in districts:
            code = item["code"]
            if len(code) != 4 or not code.isdigit() or code in self.labels:
                raise DistrictCodeError(f"Invalid or repeated district code {code!r}.")
            self.labels[code] = item["label"]
            for name in item["table_names"]:
                key = (code[:2], clean_name(name))
                if self._codes.setdefault(key, code) != code:
                    raise DistrictCodeError(f"{name!r} has two codes in department {code[:2]}.")

    @classmethod
    def load(cls, path: Path = CROSSWALK_PATH) -> DistrictCodes:
        payload = json.loads(path.read_text(encoding="utf-8"))
        codes = cls(payload["districts"])
        if len(codes.labels) != DISTRICT_COUNT:
            raise DistrictCodeError(
                f"{path.name} lists {len(codes.labels)} districts; expected {DISTRICT_COUNT}."
            )
        return codes

    def resolve(self, department_code: str, name: str) -> str:
        code = self._codes.get((department_code, clean_name(name)))
        if code is None:
            raise DistrictCodeError(
                f"District {name!r} in department {department_code} is not listed in "
                f"{CROSSWALK_PATH.name}. Check it against INE's official code list and add "
                "the exact spelling to the right district."
            )
        return code

    def require_all(self, codes: Iterable[str]) -> None:
        """Raise unless ``codes`` holds every official district exactly once."""
        listed = list(codes)
        repeated = sorted({code for code in listed if listed.count(code) > 1})
        absent = sorted(set(self.labels) - set(listed))
        unknown = sorted(set(listed) - set(self.labels))
        if repeated or absent or unknown:
            raise DistrictCodeError(
                f"District codes do not match INE's list: repeated {repeated}, "
                f"absent {absent}, unknown {unknown}."
            )
