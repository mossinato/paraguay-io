#!/usr/bin/env python3
"""Districts missing from the 2011 economic census, and where their area was counted.

The census prints 238 districts. The map draws today's 263. A figure of 2010
must never be placed on a later district as if it had been measured there, so
``scripts/crosswalks/later_districts.json`` lists each later district and the
2010 districts whose figures still include its area.

This script recomputes the evidence for that file from two INE cartographies,
2012 and 2022. It fails when a listed share is off by more than one point, and
when a district changed hands without being listed. Districts that INE had
already added by 2012 are not in this check: their origin was read from the
district maps of INE's Atlas Censal 2002, or from the creation law when that
law names the districts the new one was taken from, as the file states.

Both country archives are large (150 MB and 110 MB) and are cached under
``data/interim/ine-districts/`` (gitignored). Needs ``unrar`` on ``PATH``::

    uv pip install geopandas pyogrio requests
    python scripts/later_districts.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from district_codes import DistrictCodes  # noqa: E402
from ine_downloads import fetch  # noqa: E402

if TYPE_CHECKING:
    import geopandas as gpd

CROSSWALK_PATH = SCRIPTS_DIR / "crosswalks" / "later_districts.json"
DEFAULT_FOLDER = ROOT / "data" / "interim" / "ine-districts"
METRIC_CRS = "EPSG:32721"
# A smaller share is a drawing difference between the two maps, not a transfer.
REDRAWN_SHARE = 10
SHARE_TOLERANCE = 1

ARCHIVES = {
    2012: (
        "microdatos/register/CARTOGRAFIA-DIGITAL-2012-ZIP/GEOJSON/PAIS.ZIP",
        "PAIS/Distritos_Paraguay.geojson",
    ),
    2022: (
        "microdatos/register/CARTOGRAFIA CENSAL 2022/CARTOGRAFIA CENSAL_GeoJSON/"
        "territorio.rar",
        "TOTAL PAIS/Distritos Paraguay_2022.geojson",
    ),
}


@dataclass(frozen=True)
class LaterDistricts:
    #: Later district -> 2010 districts whose figures include its area.
    origins: dict[str, tuple[str, ...]]
    #: District INE redrawn -> {earlier district: percent of today's area}.
    redrawn: dict[str, dict[str, float]]

    @classmethod
    def load(cls, path: Path = CROSSWALK_PATH) -> LaterDistricts:
        payload = json.loads(path.read_text(encoding="utf-8"))
        origins = {item["code"]: tuple(item["origins"]) for item in payload["later"]}
        for code, parents in origins.items():
            if not parents or any(parent in origins for parent in parents):
                raise ValueError(f"{code} must come from districts of 2010: {parents}.")
        return cls(
            origins=origins,
            redrawn={item["code"]: item["shares_2012"] for item in payload["redrawn"]},
        )

    def heirs(self) -> dict[str, list[str]]:
        """2010 district -> later districts whose area its figures include."""
        result: dict[str, list[str]] = {}
        for code in sorted(self.origins):
            for parent in self.origins[code]:
                result.setdefault(parent, []).append(code)
        return result


def join_words(words: list[str]) -> str:
    return " and ".join(filter(None, [", ".join(words[:-1]), words[-1]]))


def census_area_notes(later: LaterDistricts, labels: Mapping[str, str]) -> dict[str, str]:
    """One sentence for every district whose 2010 area is not today's area."""
    notes: dict[str, list[str]] = {}
    for code, parents in later.origins.items():
        names = join_words([labels[parent] for parent in parents])
        notes.setdefault(code, []).append(
            f"Its area was counted in {names}."
        )
    for parent, heirs in later.heirs().items():
        names = join_words([labels[heir] for heir in heirs])
        notes.setdefault(parent, []).append(
            f"The 2010 figure covers a larger area, with land now in {names}."
        )
    for code, shares in later.redrawn.items():
        parts = join_words(
            [f"{share:.0f}% was in {labels[donor]}" for donor, share in shares.items()]
        )
        notes.setdefault(code, []).append(
            f"INE has redrawn this district: of today's area, {parts}."
        )
    return {code: " ".join(sentences) for code, sentences in notes.items()}


def load_polygons(year: int, *, folder: Path, allow_network: bool) -> gpd.GeoDataFrame:
    """District polygons of one cartography, indexed by official code, in metres."""
    import geopandas as gpd

    archive_path, member = ARCHIVES[year]
    target = folder / Path(member).name
    if not target.is_file():
        archive = fetch(
            archive_path, folder=folder, signature=b"Rar!", allow_network=allow_network
        )
        subprocess.run(
            ["unrar", "e", "-o+", "-inul", str(archive.path), member, str(folder)],
            check=True,
        )
    frame = gpd.read_file(target)[["CLAVE", "geometry"]].rename(columns={"CLAVE": "code"})
    frame = frame.to_crs(METRIC_CRS).dissolve("code")
    frame["geometry"] = frame.buffer(0)
    return frame


def shares_of_2012(old: gpd.GeoDataFrame, new: gpd.GeoDataFrame) -> dict[str, dict[str, float]]:
    """Percent of each 2022 district's area by the 2012 district it lay in."""
    import geopandas as gpd

    pieces = gpd.overlay(
        new.reset_index().rename(columns={"code": "new"}),
        old.reset_index().rename(columns={"code": "old"}),
        how="intersection",
        keep_geom_type=True,
    )
    pieces["share"] = 100 * pieces.area / pieces["new"].map(new.area)
    result: dict[str, dict[str, float]] = {code: {} for code in new.index}
    ordered = pieces.sort_values("share", ascending=False)
    for code, donor, share in zip(
        ordered["new"], ordered["old"], ordered["share"], strict=True
    ):
        result[code][donor] = round(share, 1)
    return result


def check_crosswalk(
    payload: Mapping[str, Any], shares: Mapping[str, Mapping[str, float]], in_2012: set[str]
) -> list[str]:
    """Problems found when the file is compared with the two maps."""
    problems: list[str] = []
    listed = {item["code"]: item for item in (*payload["later"], *payload["redrawn"])}
    for code, found in shares.items():
        moved = {
            donor: share
            for donor, share in found.items()
            if donor != code and share >= REDRAWN_SHARE
        }
        item = listed.get(code)
        expected = (item or {}).get("shares_2012", {})
        if code in in_2012 and item is not None and item.get("evidence") in {
            "atlas-2002",
            "creation-law",
        }:
            continue
        if set(moved) != set(expected):
            problems.append(f"{code}: the maps show {moved}, the file lists {expected}")
            continue
        problems.extend(
            f"{code}: {donor} is {share}%, the file says {expected[donor]}%"
            for donor, share in moved.items()
            if abs(share - expected[donor]) > SHARE_TOLERANCE
        )
    return problems


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-dir", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--offline", action="store_true", help="Use cached files only")
    args = parser.parse_args(argv)
    old, new = (
        load_polygons(year, folder=args.download_dir, allow_network=not args.offline)
        for year in ARCHIVES
    )
    payload = json.loads(CROSSWALK_PATH.read_text(encoding="utf-8"))
    problems = check_crosswalk(payload, shares_of_2012(old, new), set(old.index))
    if problems:
        raise SystemExit("\n".join(problems))
    later = LaterDistricts.load()
    for code, note in sorted(census_area_notes(later, DistrictCodes.load().labels).items()):
        print(code, note)


if __name__ == "__main__":
    main()
